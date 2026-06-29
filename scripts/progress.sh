#!/usr/bin/env bash
# smid progress log helper — append-only dev-loop + GPU-run journal.
#
# Subcommands:
#   log    --kind iteration --slug <slug> [--agent <n>] [--run-id <id>]
#           [--file <path:line>]...          write one entry (body via stdin or $EDITOR)
#   show   [--last N] [--kind run|iter]     print entries newest-first
#   rollup                                  regenerate progress/CURRENT.md
#   sync                                    list remote run reports not yet local
#
# See progress/README.md for the protocol. Append-only: never edit an existing
# entry; this script always creates a new, uniquely-named file atomically.
# NB: no `pipefail` — `head -1` / `grep -m1` close pipes early (SIGPIPE) and
# would otherwise abort the script under `set -e`.
set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PROGRESS_DIR="${SMID_PROGRESS_DIR:-$REPO_ROOT/progress}"

shortid() { od -An -N2 -tx1 /dev/urandom 2>/dev/null | tr -d ' \n' || printf '%x%04x' "$$" "$RANDOM"; }
now_ts()  { date -u +%Y-%m-%dT%H%M; }
now_iso() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# Print full paths under $PROGRESS_DIR/$1, newest-first (filename ts prefix).
entries() { find "$PROGRESS_DIR/$1" -maxdepth 1 -type f -name '*.md' 2>/dev/null | sort -r; }
count_entries() { local n; n="$(entries "$1" | wc -l)"; echo "${n// /}"; }

atomic_move_into() {  # <dir> <name> — writes stdin to <dir>/<name> via temp + rename
  local dir="$1" name="$2" tmp
  mkdir -p "$dir"
  tmp="$dir/.${name}.$$.$(shortid).tmp"
  cat > "$tmp"
  mv -f "$tmp" "$dir/$name"
}

cmd_log() {
  local kind=iteration slug="" agent="${USER:-agent}" run_id="" git_sha=""
  local -a files=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --kind)   kind="$2"; shift 2;;
      --slug)   slug="$2"; shift 2;;
      --agent)  agent="$2"; shift 2;;
      --run-id) run_id="$2"; shift 2;;
      --git-sha) git_sha="$2"; shift 2;;
      --file)   files+=("$2"); shift 2;;
      *) echo "progress log: unknown arg: $1" >&2; exit 2;;
    esac
  done
  [ -n "$slug" ] || { echo "progress log: --slug is required" >&2; exit 2; }
  case "$kind" in
    iteration|iter) kind=iteration; subdir=iterations;;
    run)            subdir=runs;;
    *) echo "progress log: --kind must be iteration|run" >&2; exit 2;;
  esac

  local body
  if [ -t 0 ]; then
    local tmp_body; tmp_body="$(mktemp)"
    printf '\n## Change\n\n## Why\n\n## Verify\n\n## Next\n\n' > "$tmp_body"
    "${EDITOR:-vi}" "$tmp_body" </dev/tty >/dev/tty 2>&1 || true
    body="$(cat "$tmp_body")"
    rm -f "$tmp_body"
  else
    body="$(cat)"
  fi

  local files_line=""
  if [ "${#files[@]}" -gt 0 ]; then
    local joined; joined="$(IFS=, ; echo "${files[*]}")"
    files_line="files: [$joined]"
  fi

  local name
  name="$(now_ts)-${slug}-$(shortid).md"

  {
    printf '# %s\n' "$slug"
    printf 'kind: %s   agent: %s   ts: %s\n' "$kind" "$agent" "$(now_iso)"
    [ -n "$run_id" ]   && printf 'run_id: %s\n' "$run_id"
    [ -n "$git_sha" ]  && printf 'git_sha: %s\n' "$git_sha"
    [ -n "$files_line" ] && printf '%s\n' "$files_line"
    printf '\n%s\n' "$body"
  } | atomic_move_into "$PROGRESS_DIR/$subdir" "$name"

  echo "logged → $PROGRESS_DIR/$subdir/$name"
}

cmd_show() {
  local kind="" last=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --last) last="$2"; shift 2;;
      --kind) kind="$2"; shift 2;;
      *) echo "progress show: unknown arg: $1" >&2; exit 2;;
    esac
  done
  local dirs
  case "$kind" in
    run|runs)       dirs="runs";;
    iter|iteration) dirs="iterations";;
    "")             dirs="runs iterations";;
    *) echo "progress show: --kind must be run|iter" >&2; exit 2;;
  esac
  local max="${last:-999999}" n=0
  for d in $dirs; do
    while IFS= read -r f; do
      [ -z "$f" ] && continue
      n=$((n+1))
      [ "$n" -gt "$max" ] && continue
      echo "=== ${d}/$(basename "$f") ==="
      cat "$f"
      echo
    done < <(entries "$d")
  done
}

print_runs() {
  local found=0 title spend rid
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    found=1
    title=$(grep -m1 '^# ' "$f" | sed 's/^# //')
    spend=$(grep -m1 '^- spend_usd:' "$f" | sed 's/^- spend_usd: //')
    rid=$(grep -m1 '^- run_id:' "$f" | sed -E 's/^- run_id: `?//; s/`?$//')
    # `spend` may be a free-text pointer to a log (e.g. "see /tmp/l4.log")
    # for runs whose cost wasn't recorded; fall back to "?" rather than
    # tripping `printf`'s `%.2f` on a non-numeric value. The append-only
    # rule says don't EDIT those entries; the rollup just has to survive
    # them.
    case "$spend" in
      ''|*[!0-9.]*) spend="0" ;;
    esac
    printf -- '- %s — $%.2f — %s\n' "$title" "${spend:-0}" "${rid:-?}"
  done < <(entries runs)
  # NB: use `if`, not `[ ] && echo` — the latter returns 1 when found!=0, which
  # would be the function's last command and abort the caller under `set -e`.
  if [ "$found" = 0 ]; then echo "_(none yet)_"; fi
}

print_iterations() {
  local found=0 title
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    found=1
    title=$(grep -m1 '^# ' "$f" | sed 's/^# //')
    printf -- '- %s\n' "$title"
  done < <(entries iterations)
  if [ "$found" = 0 ]; then echo "_(none yet)_"; fi
}

print_next() {
  local f; f=$(entries iterations | head -1)
  if [ -z "$f" ]; then echo "_(no iterations yet)_"; return; fi
  local body; body=$(awk '/^## Next[[:space:]]*$/ {in_next=1; next} /^## / && in_next {exit} in_next {print}' "$f")
  if [ -z "$(printf '%s' "$body" | tr -d '[:space:]')" ]; then
    echo "_(latest iteration has no ## Next)_"
  else
    printf '%s\n' "$body"
  fi
}

sum_spend() {
  local total=0 s
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    s=$(grep -m1 '^- spend_usd:' "$f" | sed 's/^- spend_usd: //')
    [ -n "$s" ] && total=$(awk -v t="$total" -v x="$s" 'BEGIN{printf "%.4f", t+x}')
  done < <(entries runs)
  printf '%s' "${total:-0}"
}

cmd_rollup() {
  local out="$PROGRESS_DIR/CURRENT.md"
  mkdir -p "$PROGRESS_DIR"
  local tmp; tmp="$PROGRESS_DIR/.CURRENT.md.$$.$(shortid).tmp"
  local nruns niter spend; nruns=$(count_entries runs); niter=$(count_entries iterations); spend=$(sum_spend)
  {
    echo "# Progress — smid dev loop"
    echo
    echo "_Regenerated by \`scripts/progress.sh rollup\`. Do not edit by hand — append"
    echo "entries under \`runs/\` or \`iterations/\` and re-run rollup. See"
    echo "[\`README.md\`](README.md)._"
    echo
    echo "- Generated: $(now_iso)"
    echo "- Runs logged: $nruns"
    echo "- Iterations logged: $niter"
    echo "- Total spend: \$$(awk -v x="$spend" 'BEGIN{printf "%.2f", x}')"
    echo
    echo "## Recent runs"
    echo
    print_runs
    echo
    echo "## Recent iterations"
    echo
    print_iterations
    echo
    echo "## Next"
    echo
    print_next
  } > "$tmp"
  mv -f "$tmp" "$out"
  echo "rolled up → $out"
}

cmd_sync() {
  command -v smid >/dev/null 2>&1 || { echo "smid binary not on PATH; cannot sync" >&2; exit 1; }
  echo "# Remote run reports not yet local:"
  local remote
  remote=$(smid storage list --prefix runs/ 2>/dev/null | grep -oE 'runs/[^/ ]+/report\.md' | sort -u || true)
  if [ -z "$remote" ]; then
    echo "  (none found — either no runs yet, or 'smid storage list' failed/needs creds)"
    return
  fi
  local missing=0 present=0 rid
  while IFS= read -r key; do
    [ -z "$key" ] && continue
    rid=$(printf '%s' "$key" | sed -E 's#^runs/##; s#/report\.md$##')
    if ls "$PROGRESS_DIR/runs/"*-"$rid.md" >/dev/null 2>&1; then
      present=$((present+1))
    else
      echo "  $key"
      echo "    → smid storage presign --key $key --ttl 3600 | curl -sS \$(url) > $PROGRESS_DIR/runs/$(now_ts)-$rid.md"
      missing=$((missing+1))
    fi
  done <<< "$remote"
  echo "# $present present locally, $missing missing."
}

usage() {
  cat >&2 <<'EOF'
smid progress log helper.

  progress.sh log --kind iteration --slug <slug> [--agent <n>] [--run-id <id>] [--file <p:l>]...
  progress.sh show [--last N] [--kind run|iter]
  progress.sh rollup
  progress.sh sync

Append-only: this always creates a new, uniquely-named file. Body for `log`
comes from stdin (pipe it) or $EDITOR (interactive). See progress/README.md.
EOF
}

main() {
  [ $# -ge 1 ] || { usage; exit 2; }
  local sub="$1"; shift
  case "$sub" in
    log)    cmd_log "$@";;
    show)   cmd_show "$@";;
    rollup) cmd_rollup "$@";;
    sync)   cmd_sync "$@";;
    -h|--help|help) usage;;
    *) echo "unknown subcommand: $sub" >&2; usage; exit 2;;
  esac
}

main "$@"