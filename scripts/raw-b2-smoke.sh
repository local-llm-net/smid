#!/usr/bin/env bash
# Raw end-to-end smoke: vast.ai spot instance round-trips an object
# against a Backblaze B2 bucket, without touching any smid code.
#
# Exit gate: the OK marker appears in B2; the vast.ai instance is gone.
# Budget: ~$0.10–$0.30 wall-clock spend (5-min cap; bid ≤ $0.30/hr).
#
# Required env (loaded from .env.local if present):
#   VASTAI_API_KEY        — vast.ai account API key
#   B2_KEY_ID             — B2 application key id (used as AWS_ACCESS_KEY_ID)
#   B2_APPLICATION_KEY    — B2 application key (used as AWS_SECRET_ACCESS_KEY)
#   B2_BUCKET             — bucket name, e.g. smid-test
#   B2_REGION             — bucket region, e.g. us-west-000
#
# Local dependencies: bash, curl, jq, aws-cli v2 (for the operator-side poll).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

if [[ -f "$REPO_ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env.local"
  set +a
fi

for v in VASTAI_API_KEY B2_KEY_ID B2_APPLICATION_KEY B2_BUCKET B2_REGION; do
  if [[ -z "${!v:-}" ]]; then
    echo "missing required env: $v" >&2
    exit 2
  fi
done

BID_CEILING_DPH="${BID_CEILING_DPH:-0.30}"          # max $/hr we'll pay
WALL_CLOCK_S="${WALL_CLOCK_S:-600}"                 # 10 min total wait
POLL_INTERVAL_S="${POLL_INTERVAL_S:-10}"
RUN_ID="raw-$(date +%s)-$RANDOM"
B2_ENDPOINT="https://s3.${B2_REGION}.backblazeb2.com"
OK_KEY="_smoke/${RUN_ID}.OK"
PAYLOAD_KEY="_smoke/${RUN_ID}.txt"

VAST_BASE="https://console.vast.ai/api/v0"

INSTANCE_ID=""

cleanup() {
  local rc=$?
  if [[ -n "$INSTANCE_ID" ]]; then
    # Always pull request_logs first if the run didn't succeed; they're
    # the only window into what the container actually did.
    if [[ "$rc" -ne 0 ]]; then
      echo ">>> fetching request_logs for ${INSTANCE_ID}"
      curl -fsS -X POST \
        -H "Content-Type: application/json" \
        -d '{"tail": "100"}' \
        "${VAST_BASE}/instances/request_logs/${INSTANCE_ID}/?api_key=${VASTAI_API_KEY}" \
        2>&1 | jq -r '.result_url // .url // empty' \
        | (read -r u && [[ -n "$u" ]] && echo ">>> log url: $u" && curl -fsS "$u" 2>&1 | tail -60 || echo ">>> (no log url returned)")
    fi
    echo ">>> destroying vast.ai instance $INSTANCE_ID"
    curl -fsS -X DELETE \
      -H "Content-Type: application/json" \
      -d '{}' \
      "${VAST_BASE}/instances/${INSTANCE_ID}/?api_key=${VASTAI_API_KEY}" \
      >/dev/null || echo "warn: destroy_instance failed (already gone?)"
  fi
  exit $rc
}
trap cleanup EXIT INT TERM

echo ">>> RUN_ID=${RUN_ID}  endpoint=${B2_ENDPOINT}  bucket=${B2_BUCKET}"
echo ">>> bid_ceiling=\$${BID_CEILING_DPH}/hr  wall_clock=${WALL_CLOCK_S}s"

# 1. Search cheapest spot offer with at least one GPU, under the bid ceiling.
echo ">>> searching offers (type=bid, dph_total<${BID_CEILING_DPH}, gpu_count>=1)"
SEARCH_BODY=$(jq -n --argjson cap "$BID_CEILING_DPH" '{
  "rentable":   {"eq": true},
  "rented":     {"eq": false},
  "external":   {"eq": false},
  "verified":   {"eq": true},
  "dph_total":  {"lt": $cap},
  "num_gpus":   {"gte": 1},
  "reliability":{"gt": 0.95},
  "type":       "bid",
  "order":      [["dph_total", "asc"]],
  "limit":      5
}')

OFFERS_JSON=$(curl -fsS -X POST \
  -H "Content-Type: application/json" \
  -d "$SEARCH_BODY" \
  "${VAST_BASE}/bundles/?api_key=${VASTAI_API_KEY}")

OFFER_COUNT=$(echo "$OFFERS_JSON" | jq '.offers | length')
if [[ "$OFFER_COUNT" -eq 0 ]]; then
  echo "no offers matched. Try raising BID_CEILING_DPH." >&2
  exit 3
fi

OFFER_ID=$(echo "$OFFERS_JSON" | jq -r '.offers[0].id')
OFFER_DPH=$(echo "$OFFERS_JSON" | jq -r '.offers[0].dph_total')
OFFER_GPU=$(echo "$OFFERS_JSON" | jq -r '.offers[0].gpu_name')
echo ">>> selected offer ${OFFER_ID}  ${OFFER_GPU}  \$${OFFER_DPH}/hr"

# 2. Build the onstart script for the container.
ONSTART=$(cat <<EOF
#!/bin/bash
exec > >(tee -a /var/log/smid-smoke.log) 2>&1
set -euo pipefail
echo "[\$(date -u +%FT%TZ)] smid raw-smoke starting on \$(hostname)"

export AWS_ACCESS_KEY_ID="${B2_KEY_ID}"
export AWS_SECRET_ACCESS_KEY="${B2_APPLICATION_KEY}"
export AWS_DEFAULT_REGION="${B2_REGION}"

# Install awscli via pip (the python:3.11-slim image already has python+pip;
# this is faster and more predictable than apt). awscli v1 is fine for s3.
pip install --quiet --no-cache-dir awscli

# Heartbeat: prove the onstart actually executed past the install step,
# even if the put/get fails. The operator script polls for this too.
echo "[\$(date -u +%FT%TZ)] awscli installed; writing RUNNING marker"
echo "running" | aws --endpoint-url "${B2_ENDPOINT}" s3 cp - "s3://${B2_BUCKET}/_smoke/${RUN_ID}.RUNNING"

PAYLOAD=/tmp/smoke-payload.txt
echo "smid-raw-smoke ${RUN_ID} \$(date -u +%FT%TZ) \$(hostname)" > "\$PAYLOAD"

aws --endpoint-url "${B2_ENDPOINT}" s3 cp "\$PAYLOAD" "s3://${B2_BUCKET}/${PAYLOAD_KEY}"
aws --endpoint-url "${B2_ENDPOINT}" s3 cp "s3://${B2_BUCKET}/${PAYLOAD_KEY}" /tmp/got.txt
if ! cmp -s "\$PAYLOAD" /tmp/got.txt; then
  echo "[\$(date -u +%FT%TZ)] round-trip mismatch"
  echo "round-trip mismatch" | aws --endpoint-url "${B2_ENDPOINT}" s3 cp - "s3://${B2_BUCKET}/_smoke/${RUN_ID}.FAIL"
  exit 1
fi
aws --endpoint-url "${B2_ENDPOINT}" s3 rm "s3://${B2_BUCKET}/${PAYLOAD_KEY}"

echo "[\$(date -u +%FT%TZ)] writing OK marker"
echo "smoke-ok ${RUN_ID} \$(date -u +%FT%TZ)" | \\
  aws --endpoint-url "${B2_ENDPOINT}" s3 cp - "s3://${B2_BUCKET}/${OK_KEY}"

echo "[\$(date -u +%FT%TZ)] done"
EOF
)

# 3. Provision the instance.
echo ">>> provisioning offer ${OFFER_ID}"
CREATE_BODY=$(jq -n \
  --arg image "python:3.11-slim" \
  --arg onstart "$ONSTART" \
  --argjson disk 16 \
  --argjson price "$BID_CEILING_DPH" \
  --arg label "smid-raw-smoke-${RUN_ID}" \
  '{
    "client_id": "me",
    "image": $image,
    "env": {},
    "price": $price,
    "disk": $disk,
    "label": $label,
    "onstart": $onstart,
    "runtype": "ssh",
    "extra": null,
    "image_login": null,
    "python_utf8": false,
    "lang_utf8": false,
    "use_jupyter_lab": false,
    "jupyter_dir": "",
    "force": false,
    "cancel_unavail": true,
    "template_hash_id": null,
    "user": null
  }')

CREATE_RESP=$(curl -fsS -X PUT \
  -H "Content-Type: application/json" \
  -d "$CREATE_BODY" \
  "${VAST_BASE}/asks/${OFFER_ID}/?api_key=${VASTAI_API_KEY}")

INSTANCE_ID=$(echo "$CREATE_RESP" | jq -r '.new_contract // .id // empty')
if [[ -z "$INSTANCE_ID" || "$INSTANCE_ID" == "null" ]]; then
  echo "create_instance: unexpected response: $CREATE_RESP" >&2
  exit 4
fi
echo ">>> instance ${INSTANCE_ID} provisioned"

# 4. Poll B2 for the OK marker.
echo ">>> polling B2 for ${OK_KEY} (wall=${WALL_CLOCK_S}s, every ${POLL_INTERVAL_S}s)"
export AWS_ACCESS_KEY_ID="$B2_KEY_ID"
export AWS_SECRET_ACCESS_KEY="$B2_APPLICATION_KEY"
export AWS_DEFAULT_REGION="$B2_REGION"

DEADLINE=$(( $(date +%s) + WALL_CLOCK_S ))
SAW_RUNNING=0
while (( $(date +%s) < DEADLINE )); do
  if aws --endpoint-url "$B2_ENDPOINT" s3api head-object \
        --bucket "$B2_BUCKET" --key "$OK_KEY" >/dev/null 2>&1; then
    echo ">>> OK marker found"
    aws --endpoint-url "$B2_ENDPOINT" s3 cp "s3://${B2_BUCKET}/${OK_KEY}" -
    # leave the marker in the bucket so the operator can inspect; trap will destroy the instance
    exit 0
  fi
  if aws --endpoint-url "$B2_ENDPOINT" s3api head-object \
        --bucket "$B2_BUCKET" --key "_smoke/${RUN_ID}.FAIL" >/dev/null 2>&1; then
    echo "FAIL marker present — inspect bucket _smoke/${RUN_ID}.FAIL" >&2
    aws --endpoint-url "$B2_ENDPOINT" s3 cp "s3://${B2_BUCKET}/_smoke/${RUN_ID}.FAIL" - >&2 || true
    exit 5
  fi
  if [[ "$SAW_RUNNING" -eq 0 ]] && aws --endpoint-url "$B2_ENDPOINT" s3api head-object \
        --bucket "$B2_BUCKET" --key "_smoke/${RUN_ID}.RUNNING" >/dev/null 2>&1; then
    echo ">>> onstart RUNNING marker observed (container booted, awscli installed)"
    SAW_RUNNING=1
  fi
  sleep "$POLL_INTERVAL_S"
done

echo "wall-clock cap reached without OK marker" >&2
exit 6
