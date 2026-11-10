//! Progress-log entries — an append-only dev-loop + GPU-run journal kept in
//! sync with the orchestrator's run-completion path.
//!
//! Two complementary writes fire when a run finishes:
//!
//! 1. **Object-store mirror** ([`mirror_report`]) — the orchestrator writes a
//!    full per-run report to `runs/{run_id}/report.md` (the documented slot in
//!    [`smid_storage::paths::run_report_key`]). Always on, best-effort, and the
//!    canonical cross-machine record. Filling this slot is what makes the log
//!    "in sync with GPU runs": every finished run produces exactly one report.
//! 2. **Local journal** ([`write_local_progress`]) — the CLI (the local process
//!    driving the campaign) appends a timestamped summary entry to
//!    `progress/runs/` when a `progress/` directory is present. Opt-in: create
//!    the dir or set `SMID_PROGRESS_DIR`.
//!
//! Concurrency: every writer creates a uniquely-named file
//! (`<ts>-<run_id>.md`, and `run_id` is unique per run) and writes it
//! atomically (temp file + rename in the same directory). No file is ever
//! edited in place, so concurrent orchestrator runs driven by separate
//! subagents never collide. The local rollup (`progress/CURRENT.md`) is
//! regenerated, not appended. See `progress/README.md` for the subagent
//! protocol.

use anyhow::Result;
use chrono::{DateTime, Utc};
use std::path::{Path, PathBuf};

use smid_storage::backend::ObjectStore;
use smid_storage::paths::run_report_key;
use smid_storage::telemetry::{RunOutcome, TelemetryRecord};

use crate::job::{JobOutcome, JobReport};
use crate::layer::TestLayer;

/// Render the full per-run report as markdown, straight from the
/// [`TelemetryRecord`]. Written to `runs/{run_id}/report.md` in the object
/// store by [`mirror_report`].
pub fn render_run_entry(record: &TelemetryRecord) -> String {
    let layer = record.layer.clone();
    let outcome = outcome_str(&record.outcome);
    let tags = record.tags.join(", ");
    let started = fmt_ts(&record.started_at);
    let finished = record
        .finished_at
        .map(|f| fmt_ts(&f))
        .unwrap_or_else(|| "in progress".to_string());
    let alive_s = record.alive_s();

    let mut s = String::new();
    s.push_str(&format!(
        "# {} · {} · {}\n",
        layer, record.campaign, outcome
    ));
    s.push('\n');
    s.push_str(&format!("- run_id: `{}`\n", record.run_id));
    s.push_str(&format!("- instance_id: `{}`\n", record.instance_id));
    if let Some(offer_id) = record.provider_offer_id.as_deref() {
        s.push_str(&format!("- provider_offer_id: `{offer_id}`\n"));
    }
    s.push_str(&format!("- git_sha: `{}`\n", record.smid_git_sha));
    s.push_str(&format!("- model: {}\n", record.model));
    s.push_str(&format!("- gpu: {}\n", record.gpu_sku));
    s.push_str(&format!("- workload: {}\n", record.workload));
    s.push_str(&format!("- layer: {}\n", layer));
    if !tags.is_empty() {
        s.push_str(&format!("- tags: {}\n", tags));
    }

    s.push('\n');
    s.push_str("## Timing\n");
    s.push_str(&format!("- started: {started}\n"));
    s.push_str(&format!("- finished: {finished}\n"));
    s.push_str(&format!("- alive_s: {alive_s:.1}\n"));
    s.push_str(&format!(
        "- provision_wait_s: {:.1} | image_pull_s: {:.1} | hf_download_s: {:.1}\n",
        record.provision_wait_s, record.image_pull_s, record.hf_download_s,
    ));
    s.push_str(&format!(
        "- compile_s: {:.1} | warmup_s: {:.1} | bench_s: {:.1} | idle_s: {:.1}\n",
        record.compile_s, record.warmup_s, record.bench_s, record.idle_s,
    ));

    s.push('\n');
    s.push_str("## Headline\n");
    s.push_str(&format!(
        "- throughput_tok_s: {:.1}\n",
        record.throughput_tok_s
    ));
    s.push_str(&format!("- ttft_p50_ms: {:.2}\n", record.ttft_p50_ms));
    s.push_str(&format!("- mmlu: {:.2}\n", record.mmlu));
    s.push_str(&format!(
        "- mmlu_drop_from_exact: {:.4}\n",
        record.mmlu_drop_from_exact
    ));
    s.push_str(&format!(
        "- speedup_vs_baseline: {:.3}\n",
        record.speedup_vs_baseline
    ));
    s.push_str(&format!(
        "- gpu_busy p50/p99: {:.2}/{:.2} | memory_controller_active p50/p99: {:.2}/{:.2}\n",
        record.gpu_util_p50, record.gpu_util_p99, record.hbm_util_p50, record.hbm_util_p99,
    ));

    s.push('\n');
    s.push_str("## Cost\n");
    s.push_str(&format!("- total_cost_usd: {:.4}\n", record.total_cost_usd));
    s.push_str(&format!(
        "- cost_per_successful_test_usd: {:.4}\n",
        record.cost_per_successful_test_usd
    ));
    s.push_str(&format!("- preempted: {}\n", record.preempted));

    s.push('\n');
    s.push_str("## Outcome\n");
    s.push_str(outcome);
    s.push('\n');

    if let Some(reason) = record.failure_reason.as_deref() {
        if !reason.is_empty() {
            s.push('\n');
            s.push_str("## Failure reason\n");
            s.push_str(reason);
            s.push('\n');
        }
    }
    if matches!(record.outcome, RunOutcome::Failed | RunOutcome::Preempted) {
        s.push('\n');
        s.push_str(&format!(
            "## Reproducer\n- `runs/{}/reproducer.json` (if captured by the failure path)\n",
            record.run_id,
        ));
    }

    s.push('\n');
    s.push_str(&format!(
        "## Telemetry\n- `runs/{}/telemetry.json`\n",
        record.run_id
    ));
    s
}

/// Mirror the full per-run report to the object store at
/// `runs/{run_id}/report.md` — the documented per-run report slot.
///
/// `onstart_log` is the onstart log the orchestrator fetched **immediately
/// on Success** (before `terminate_instance`), while it was still in object store —
/// the standalone marker/log keys are removed object store-side within ~minutes, so
/// fetching at mirror time (post-terminate) would find it absent. Embedded
/// as the durable home for the per-case `engine target=Cuda kernels_loaded=1`
/// dispatch evidence: `report.md` is host-uploaded and persists. Pass `None`
/// when the log wasn't captured (e.g. a failure path that already carries
/// the summary in `failure_reason`) — a note is appended instead.
pub async fn mirror_report<S>(
    storage: &S,
    record: &TelemetryRecord,
    onstart_log: Option<&[u8]>,
) -> Result<()>
where
    S: ObjectStore + Clone + 'static,
{
    let mut md = render_run_entry(record);
    match onstart_log {
        Some(bytes) if !bytes.is_empty() => {
            md.push_str("\n## Onstart log\n");
            md.push_str(&tail_or_full(bytes, ONSTART_LOG_CAP));
            md.push('\n');
        }
        _ => {
            md.push_str("\n## Onstart log\n_onstart.log not captured for this run_\n");
        }
    }
    let key = run_report_key(&record.run_id);
    storage.put(&key, md.into_bytes()).await?;
    Ok(())
}

/// Largest onstart.log payload embedded verbatim in `report.md`. Beyond
/// this, the tail is kept so the final per-case summary + dispatch markers
/// (which come last in the log) always survive. Component-tests runs are
/// short (tens of seconds, ~12 cases) and well under this cap.
const ONSTART_LOG_CAP: usize = 48 * 1024;

/// Return the payload as a fenced string, full if under `cap`, else the last
/// `cap` bytes prefixed with a truncation note. The tail — not the head —
/// is kept because the per-case `passed=N failed=M` summary and the
/// "fired" tracing markers come at the end of the log.
fn tail_or_full(bytes: &[u8], cap: usize) -> String {
    let body = if bytes.len() <= cap {
        String::from_utf8_lossy(bytes).into_owned()
    } else {
        let start = bytes.len() - cap;
        format!(
            "_(truncated; showing last {} of {} bytes)_\n\n```log\n{}```",
            cap,
            bytes.len(),
            String::from_utf8_lossy(&bytes[start..])
        )
    };
    // Wrap the un-truncated case in a log fence too, for clean rendering.
    if bytes.len() <= cap {
        format!("```log\n{body}```")
    } else {
        body
    }
}

/// Render a compact per-run summary for the local journal, from the
/// [`JobReport`] the orchestrator returns. The full detail lives in the
/// object-store `runs/{run_id}/report.md`, which this entry links to.
pub fn render_run_summary(report: &JobReport, position: usize, total: usize) -> String {
    let layer = layer_str(report.layer);
    let outcome = job_outcome_str(&report.outcome);
    let tags = report.tags.join(", ");
    let started = fmt_ts(&report.started_at);
    let finished = fmt_ts(&report.finished_at);
    let instance = report.instance_id.as_deref().unwrap_or("<none>");

    let mut s = String::new();
    s.push_str(&format!(
        "# {} · {} · {}\n",
        layer, report.campaign, outcome
    ));
    s.push('\n');
    s.push_str(&format!("- run_id: `{}`\n", report.run_id));
    s.push_str(&format!("- instance_id: `{}`\n", instance));
    if let Some(offer_id) = report.provider_offer_id.as_deref() {
        s.push_str(&format!("- provider_offer_id: `{offer_id}`\n"));
    }
    s.push_str(&format!("- pos: {}/{}\n", position, total));
    s.push_str(&format!("- model: {}\n", report.model));
    s.push_str(&format!("- gpu: {}\n", report.gpu_sku));
    s.push_str(&format!("- workload: {}\n", report.workload));
    s.push_str(&format!("- layer: {}\n", layer));
    if !tags.is_empty() {
        s.push_str(&format!("- tags: {}\n", tags));
    }
    s.push_str(&format!("- spend_usd: {:.4}\n", report.spend_usd));
    s.push_str(&format!("- started: {started}\n"));
    s.push_str(&format!("- finished: {finished}\n"));
    s.push_str(&format!("- report: `runs/{}/report.md`\n", report.run_id));

    s.push('\n');
    s.push_str("## Outcome\n");
    s.push_str(outcome);
    s.push('\n');

    if let Some(reason) = report.failure_reason.as_deref() {
        if !reason.is_empty() {
            s.push('\n');
            s.push_str("## Failure reason\n");
            s.push_str(reason);
            s.push('\n');
        }
    }
    s
}

/// Append a per-run summary entry to the local `progress/runs/` journal, if a
/// progress directory is configured ([`progress_dir`]). No-op (returns
/// `Ok(())`) when no directory is present — local logging is opt-in. The
/// entry is written atomically (temp file + rename) and named
/// `<ts>-<run_id>.md`, so concurrent runs never collide.
pub fn write_local_progress(report: &JobReport, position: usize, total: usize) -> Result<()> {
    let Some(dir) = progress_dir() else {
        return Ok(());
    };
    if !dir.is_dir() {
        return Ok(());
    }
    let md = render_run_summary(report, position, total);
    let ts = report.started_at.format("%Y-%m-%dT%H%M");
    let name = format!("{}-{}.md", ts, report.run_id);
    write_local_entry(&dir, "runs", &name, md.as_bytes())?;
    Ok(())
}

/// Resolve the local progress directory. `SMID_PROGRESS_DIR` if set and
/// non-empty, else `./progress`. The caller checks `.is_dir()` before
/// writing, so an unset/absent directory is a clean no-op.
pub fn progress_dir() -> Option<PathBuf> {
    match std::env::var("SMID_PROGRESS_DIR") {
        Ok(s) if !s.is_empty() => Some(PathBuf::from(s)),
        _ => Some(PathBuf::from("./progress")),
    }
}

/// Atomically write `<dir>/<kind>/<name>` (temp file + rename in the same
/// directory). Creates `<dir>/<kind>` if needed. Returns the final path.
pub fn write_local_entry(dir: &Path, kind: &str, name: &str, bytes: &[u8]) -> Result<PathBuf> {
    let sub = dir.join(kind);
    std::fs::create_dir_all(&sub)?;
    let final_path = sub.join(name);
    atomic_write(&final_path, bytes)?;
    Ok(final_path)
}

/// Atomic write: stage a uniquely-named temp file next to the target, write
/// the bytes, then rename over the target. POSIX `rename` is atomic, so
/// readers never observe a half-written file.
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("entry");
    let tmp = dir.join(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn fmt_ts(ts: &DateTime<Utc>) -> String {
    ts.format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

fn layer_str(l: TestLayer) -> &'static str {
    match l {
        TestLayer::L0 => "L0",
        TestLayer::L1 => "L1",
        TestLayer::L2 => "L2",
        TestLayer::L3 => "L3",
        TestLayer::L4 => "L4",
    }
}

fn outcome_str(o: &RunOutcome) -> &'static str {
    match o {
        RunOutcome::Success => "Success",
        RunOutcome::DedupHit => "DedupHit",
        RunOutcome::Preempted => "Preempted",
        RunOutcome::Failed => "Failed",
        RunOutcome::CostCeilingTripped => "CostCeilingTripped",
        RunOutcome::IdleTimeout => "IdleTimeout",
    }
}

fn job_outcome_str(o: &JobOutcome) -> &'static str {
    match o {
        JobOutcome::Success => "Success",
        JobOutcome::DedupHit => "DedupHit",
        JobOutcome::Preempted => "Preempted",
        JobOutcome::Failed => "Failed",
        JobOutcome::CostCeilingTripped => "CostCeilingTripped",
        JobOutcome::IdleTimeout => "IdleTimeout",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use smid_storage::backend::InMemoryObjectStore;

    fn t(minute: i64) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 6, 17, 14, 0, 0)
            .unwrap()
            .checked_add_signed(chrono::Duration::minutes(minute))
            .unwrap()
    }

    fn sample_record() -> TelemetryRecord {
        TelemetryRecord {
            run_id: "r-123".into(),
            campaign: "nightly".into(),
            instance_id: "vast-1".into(),
            provider_offer_id: Some("offer-1".into()),
            gpu_sku: "a100-sxm-40gb".into(),
            model: "meta-llama/Llama-3.1-8B".into(),
            workload: "chat-mixed".into(),
            layer: "L1".into(),
            tags: vec!["kernel:matmul-tensorcore".into()],
            job_hash: "ab12".into(),
            smid_git_sha: "deadbeef".into(),
            started_at: t(0),
            finished_at: Some(
                t(0).checked_add_signed(chrono::Duration::seconds(30))
                    .unwrap(),
            ),
            provision_wait_s: 12.0,
            image_pull_s: 40.0,
            hf_download_s: 0.0,
            compile_s: 5.0,
            warmup_s: 3.0,
            bench_s: 10.0,
            idle_s: 0.0,
            gpu_util_p50: 0.6,
            gpu_util_p99: 0.9,
            hbm_util_p50: 0.7,
            hbm_util_p99: 0.95,
            throughput_tok_s: 1500.0,
            ttft_p50_ms: 20.0,
            mmlu: 68.0,
            mmlu_drop_from_exact: 0.05,
            speedup_vs_baseline: 1.7,
            total_cost_usd: 0.12,
            cost_per_successful_test_usd: 0.12,
            preempted: false,
            outcome: RunOutcome::Success,
            acceptance_evaluated: false,
            failure_reason: None,
        }
    }

    fn sample_report() -> JobReport {
        JobReport {
            run_id: "r-123".into(),
            campaign: "nightly".into(),
            gpu_sku: "a100-sxm-40gb".into(),
            model: "meta-llama/Llama-3.1-8B".into(),
            workload: "chat-mixed".into(),
            layer: TestLayer::L1,
            tags: vec!["kernel:matmul-tensorcore".into()],
            outcome: JobOutcome::Success,
            spend_usd: 0.12,
            started_at: t(0),
            finished_at: t(0)
                .checked_add_signed(chrono::Duration::seconds(30))
                .unwrap(),
            instance_id: Some("vast-1".into()),
            provider_offer_id: Some("offer-1".into()),
            failure_reason: None,
        }
    }

    #[test]
    fn render_run_entry_has_key_fields() {
        let md = render_run_entry(&sample_record());
        assert!(md.starts_with("# L1 · nightly · Success"));
        assert!(md.contains("run_id: `r-123`"));
        assert!(md.contains("instance_id: `vast-1`"));
        assert!(md.contains("provider_offer_id: `offer-1`"));
        assert!(md.contains("kernel:matmul-tensorcore"));
        assert!(md.contains("throughput_tok_s: 1500.0"));
        assert!(md.contains("runs/r-123/telemetry.json"));
        // No failure/reproducer block on success.
        assert!(!md.contains("## Failure reason"));
        assert!(!md.contains("## Reproducer"));
    }

    #[test]
    fn render_run_entry_includes_reproducer_on_failure() {
        let mut rec = sample_record();
        rec.outcome = RunOutcome::Failed;
        rec.failure_reason = Some("matmul mismatch on M=4096".into());
        let md = render_run_entry(&rec);
        assert!(md.contains("## Failure reason"));
        assert!(md.contains("matmul mismatch on M=4096"));
        assert!(md.contains("## Reproducer"));
        assert!(md.contains("runs/r-123/reproducer.json"));
    }

    #[test]
    fn render_run_summary_has_pos_and_report_link() {
        let md = render_run_summary(&sample_report(), 2, 5);
        assert!(md.contains("# L1 · nightly · Success"));
        assert!(md.contains("provider_offer_id: `offer-1`"));
        assert!(md.contains("pos: 2/5"));
        assert!(md.contains("runs/r-123/report.md"));
    }

    #[tokio::test]
    async fn mirror_report_writes_report_md_key() {
        let storage = InMemoryObjectStore::new();
        let record = sample_record();
        mirror_report(&storage, &record, None).await.unwrap();
        let got = storage.get("runs/r-123/report.md").await.unwrap().unwrap();
        let md = String::from_utf8(got.clone()).unwrap();
        assert!(md.contains("# L1 · nightly · Success"));
        assert!(md.contains("r-123"));
        // Idempotent: re-mirror writes the same key, no duplicate.
        mirror_report(&storage, &record, None).await.unwrap();
        let again = storage.get("runs/r-123/report.md").await.unwrap().unwrap();
        assert_eq!(again, got);
    }

    #[tokio::test]
    async fn mirror_report_embeds_onstart_log_when_present() {
        let storage = InMemoryObjectStore::new();
        // The orchestrator fetches the onstart log immediately on Success
        // (before object store-side cleanup removes it) and passes it here.
        let log = b"engine target=Cuda kernels_loaded=1\nfused matmul+epilogue fired: node=NodeId(0)\npassed=12 failed=0\n";
        mirror_report(&storage, &sample_record(), Some(log))
            .await
            .unwrap();
        let md =
            String::from_utf8(storage.get("runs/r-123/report.md").await.unwrap().unwrap()).unwrap();
        assert!(md.contains("## Onstart log"));
        // Per-case dispatch evidence survives inside the host-uploaded report.
        assert!(md.contains("engine target=Cuda kernels_loaded=1"));
        assert!(md.contains("fused matmul+epilogue fired"));
        assert!(md.contains("passed=12 failed=0"));
        assert!(md.contains("```log"));
    }

    #[tokio::test]
    async fn mirror_report_notes_absent_onstart_log() {
        let storage = InMemoryObjectStore::new();
        mirror_report(&storage, &sample_record(), None)
            .await
            .unwrap();
        let md =
            String::from_utf8(storage.get("runs/r-123/report.md").await.unwrap().unwrap()).unwrap();
        assert!(md.contains("## Onstart log"));
        assert!(md.contains("onstart.log not captured for this run"));
        // The headline report is still intact.
        assert!(md.contains("# L1 · nightly · Success"));
    }

    #[test]
    fn tail_or_full_keeps_tail_when_over_cap() {
        // A payload over the cap keeps the LAST cap bytes — the per-case
        // summary + "fired" markers come at the end of the log, so the
        // tail (not the head) is what must survive truncation.
        let big = vec![b'x'; ONSTART_LOG_CAP + 1000];
        let rendered = tail_or_full(&big, ONSTART_LOG_CAP);
        assert!(rendered.contains("truncated"));
        assert!(rendered.contains("showing last"));
        // 1000-byte unique tail marker must be present; 1000-byte head
        // marker must not.
        let mut head = vec![b'H'; 1000];
        head.extend_from_slice(&vec![b'x'; ONSTART_LOG_CAP]);
        let r = tail_or_full(&head, ONSTART_LOG_CAP);
        assert!(!r.contains('H'), "head bytes leaked into the tail");
    }

    #[test]
    fn atomic_write_leaves_no_temp_behind() {
        let tmp = tempfile::tempdir().unwrap();
        let target = tmp.path().join("entry.md");
        atomic_write(&target, b"hello").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "hello");
        let leftover: Vec<String> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with('.'))
            .collect();
        assert!(
            leftover.is_empty(),
            "temp file should be renamed away: {leftover:?}"
        );
    }

    #[test]
    fn write_local_progress_writes_when_dir_present_and_noops_otherwise() {
        // Only this test touches SMID_PROGRESS_DIR in the binary, so the
        // process-global set/remove is race-free against the rest of the
        // suite (no other test reads it).
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("SMID_PROGRESS_DIR", tmp.path());
        let report = sample_report();
        write_local_progress(&report, 1, 3).unwrap();

        let runs_dir = tmp.path().join("runs");
        assert!(runs_dir.is_dir(), "runs/ subdir created");
        let entries: Vec<_> = std::fs::read_dir(&runs_dir).unwrap().collect();
        assert_eq!(entries.len(), 1);
        let entry = entries[0].as_ref().unwrap();
        let content = std::fs::read_to_string(entry.path()).unwrap();
        assert!(content.contains("# L1 · nightly · Success"));
        assert!(content.contains("pos: 1/3"));
        assert!(content.contains("runs/r-123/report.md"));

        // Idempotent: same run re-written → rename overwrites, single file.
        write_local_progress(&report, 1, 3).unwrap();
        let entries2: Vec<_> = std::fs::read_dir(&runs_dir).unwrap().collect();
        assert_eq!(entries2.len(), 1, "idempotent: no duplicate file");

        // No-op: dir absent → nothing written, no error, dir not created.
        let nowhere = tmp.path().join("does-not-exist");
        std::env::set_var("SMID_PROGRESS_DIR", nowhere.as_os_str());
        write_local_progress(&report, 1, 3).unwrap();
        assert!(!nowhere.is_dir(), "no-op must not create the dir");

        std::env::remove_var("SMID_PROGRESS_DIR");
    }
}
