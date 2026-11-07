//! Measured-window GPU saturation sampling.
//!
//! NVIDIA's `utilization.gpu` counter reports the fraction of a sampling
//! interval during which one or more kernels executed. It is a GPU-busy
//! signal, not achieved SM occupancy. Likewise, `utilization.memory` is the
//! memory-controller active fraction, not achieved HBM bandwidth. The names in
//! this module preserve that distinction so coarse telemetry is not mistaken
//! for Nsight attribution.

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

const SCHEMA: &str = "smid.gpu-saturation.v1";
const DEFAULT_INTERVAL_MS: u64 = 100;
const DEFAULT_MIN_SAMPLES: usize = 3;
const MIN_SUCCESS_RATIO: f64 = 0.9;

/// Coarse GPU telemetry captured only across a benchmark's measured passes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuSaturation {
    /// Versioned schema identifier.
    pub schema: String,
    /// Sampling source (`nvidia-smi`).
    pub source: String,
    /// Benchmark stack whose measured window was sampled.
    pub stack: String,
    /// Stable NVIDIA GPU UUID.
    pub gpu_uuid: String,
    /// Wall duration covered by this sampling window.
    pub measured_window_ms: f64,
    /// Requested sampling interval.
    pub sample_interval_ms: u64,
    /// Valid samples retained.
    pub sample_count: usize,
    /// Sampling attempts that failed after capture started.
    pub failed_sample_count: usize,
    /// p50 fraction of sample intervals in which a GPU kernel was executing.
    pub gpu_busy_p50: f32,
    /// p99 GPU-busy fraction.
    pub gpu_busy_p99: f32,
    /// p50 memory-controller active fraction.
    pub memory_controller_active_p50: f32,
    /// p99 memory-controller active fraction.
    pub memory_controller_active_p99: f32,
    /// p50 allocated device memory, in MiB, when the driver exposes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_used_mib_p50: Option<f32>,
    /// p99 allocated device memory, in MiB.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_used_mib_p99: Option<f32>,
    /// p50 board power in watts, when the driver exposes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_draw_w_p50: Option<f32>,
    /// p99 board power in watts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_draw_w_p99: Option<f32>,
}

impl GpuSaturation {
    /// Validate a deserialized saturation artifact.
    pub fn validate(&self, min_samples: usize, min_success_ratio: f64) -> Result<()> {
        anyhow::ensure!(
            self.schema == SCHEMA,
            "unsupported saturation schema {:?}",
            self.schema
        );
        anyhow::ensure!(
            self.source == "nvidia-smi",
            "unsupported saturation source {:?}",
            self.source
        );
        anyhow::ensure!(!self.stack.trim().is_empty(), "saturation stack is empty");
        anyhow::ensure!(
            !self.gpu_uuid.trim().is_empty(),
            "saturation GPU UUID is empty"
        );
        anyhow::ensure!(
            self.measured_window_ms.is_finite() && self.measured_window_ms > 0.0,
            "invalid measured window {} ms",
            self.measured_window_ms
        );
        anyhow::ensure!(
            self.sample_interval_ms > 0,
            "sample interval must be positive"
        );
        anyhow::ensure!(
            self.sample_count >= min_samples,
            "{} has {} valid saturation samples; require at least {min_samples}",
            self.stack,
            self.sample_count
        );
        anyhow::ensure!(
            min_success_ratio.is_finite() && (0.0..=1.0).contains(&min_success_ratio),
            "minimum sampling success ratio must be in 0..=1"
        );
        let attempts = self.sample_count + self.failed_sample_count;
        anyhow::ensure!(attempts > 0, "saturation artifact has no sampling attempts");
        let success_ratio = self.sample_count as f64 / attempts as f64;
        anyhow::ensure!(
            success_ratio >= min_success_ratio,
            "{} saturation sampling success {:.1}% is below required {:.1}%",
            self.stack,
            success_ratio * 100.0,
            min_success_ratio * 100.0
        );
        for (name, value) in [
            ("gpu_busy_p50", self.gpu_busy_p50),
            ("gpu_busy_p99", self.gpu_busy_p99),
            (
                "memory_controller_active_p50",
                self.memory_controller_active_p50,
            ),
            (
                "memory_controller_active_p99",
                self.memory_controller_active_p99,
            ),
        ] {
            anyhow::ensure!(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "{name} must be a finite fraction in 0..=1, got {value}"
            );
        }
        anyhow::ensure!(
            self.gpu_busy_p50 <= self.gpu_busy_p99,
            "GPU-busy p50 exceeds p99"
        );
        anyhow::ensure!(
            self.memory_controller_active_p50 <= self.memory_controller_active_p99,
            "memory-controller p50 exceeds p99"
        );
        validate_optional_pair(
            "memory_used_mib",
            self.memory_used_mib_p50,
            self.memory_used_mib_p99,
        )?;
        validate_optional_pair("power_draw_w", self.power_draw_w_p50, self.power_draw_w_p99)?;
        Ok(())
    }
}

fn validate_optional_pair(name: &str, p50: Option<f32>, p99: Option<f32>) -> Result<()> {
    anyhow::ensure!(
        p50.is_some() == p99.is_some(),
        "{name} percentiles must both be present or absent"
    );
    if let (Some(p50), Some(p99)) = (p50, p99) {
        anyhow::ensure!(
            p50.is_finite() && p99.is_finite() && p50 >= 0.0 && p50 <= p99,
            "invalid {name} percentile pair {p50}/{p99}"
        );
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
struct GpuSample {
    gpu_uuid: String,
    gpu_busy_pct: f64,
    memory_controller_active_pct: f64,
    memory_used_mib: Option<f64>,
    power_draw_w: Option<f64>,
}

#[derive(Debug)]
struct SampleBatch {
    samples: Vec<GpuSample>,
    failures: Vec<String>,
}

/// Active measured-window sampler. Capture is opt-in through environment.
pub(crate) struct SaturationSampler {
    stack: String,
    interval_ms: u64,
    min_samples: usize,
    required: bool,
    started: Instant,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<SampleBatch>>,
}

impl SaturationSampler {
    /// Start sampling when `SMID_CAPTURE_SATURATION=1` or
    /// `SMID_REQUIRE_SATURATION=1`. Required mode turns setup or data-quality
    /// failures into benchmark failures.
    pub(crate) fn start(stack: &str) -> Result<Option<Self>> {
        let required = env_flag("SMID_REQUIRE_SATURATION")?;
        let enabled = required || env_flag("SMID_CAPTURE_SATURATION")?;
        if !enabled {
            return Ok(None);
        }
        let interval_ms =
            positive_env_u64("SMID_SATURATION_INTERVAL_MS")?.unwrap_or(DEFAULT_INTERVAL_MS);
        let min_samples =
            positive_env_usize("SMID_SATURATION_MIN_SAMPLES")?.unwrap_or(DEFAULT_MIN_SAMPLES);
        let selector = std::env::var("SMID_SATURATION_GPU")
            .ok()
            .filter(|value| !value.trim().is_empty());

        match query_once(selector.as_deref()) {
            Ok(_) => {}
            Err(error) if required => {
                return Err(error).context("required GPU saturation capture could not start")
            }
            Err(error) => {
                tracing::warn!("GPU saturation capture disabled: {error:#}");
                return Ok(None);
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker = thread::Builder::new()
            .name(format!("smid-gpu-sampler-{stack}"))
            .spawn(move || {
                let mut batch = SampleBatch {
                    samples: Vec::new(),
                    failures: Vec::new(),
                };
                let interval = Duration::from_millis(interval_ms);
                while !worker_stop.load(Ordering::Acquire) {
                    // The setup query above is deliberately discarded because
                    // its driver window can overlap warm-up. Waiting one full
                    // interval makes every retained query belong to measured
                    // execution rather than model load or warm-up.
                    thread::sleep(interval);
                    if worker_stop.load(Ordering::Acquire) {
                        break;
                    }
                    match query_once(selector.as_deref()) {
                        Ok(sample) => batch.samples.push(sample),
                        Err(error) => batch.failures.push(format!("{error:#}")),
                    }
                }
                batch
            })
            .context("spawn GPU saturation sampler thread")?;

        Ok(Some(Self {
            stack: stack.to_owned(),
            interval_ms,
            min_samples,
            required,
            started: Instant::now(),
            stop,
            worker: Some(worker),
        }))
    }

    /// Stop capture, summarize percentiles, and enforce capture integrity.
    pub(crate) fn finish(mut self) -> Result<Option<GpuSaturation>> {
        self.stop.store(true, Ordering::Release);
        let elapsed = self.started.elapsed();
        let worker = self
            .worker
            .take()
            .context("saturation sampler already stopped")?;
        let batch = worker
            .join()
            .map_err(|_| anyhow::anyhow!("GPU saturation sampler thread panicked"))?;
        let summary = summarize(
            &self.stack,
            self.interval_ms,
            elapsed,
            batch.samples,
            batch.failures.len(),
        );
        match summary.and_then(|summary| {
            summary.validate(self.min_samples, MIN_SUCCESS_RATIO)?;
            Ok(summary)
        }) {
            Ok(summary) => Ok(Some(summary)),
            Err(error) if self.required => {
                Err(error).context("required GPU saturation capture was invalid")
            }
            Err(error) => {
                tracing::warn!("discarding invalid GPU saturation capture: {error:#}");
                Ok(None)
            }
        }
    }
}

impl Drop for SaturationSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn query_once(selector: Option<&str>) -> Result<GpuSample> {
    let mut command = Command::new("nvidia-smi");
    if let Some(selector) = selector {
        command.args(["-i", selector]);
    }
    let output = command
        .args([
            "--query-gpu=uuid,utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .context("run nvidia-smi saturation query")?;
    if !output.status.success() {
        bail!(
            "nvidia-smi saturation query exited {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let stdout = String::from_utf8(output.stdout).context("nvidia-smi output is not UTF-8")?;
    let rows = stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        rows.len() == 1,
        "nvidia-smi returned {} GPUs; set SMID_SATURATION_GPU to an index or UUID",
        rows.len()
    );
    parse_sample(rows[0])
}

fn parse_sample(row: &str) -> Result<GpuSample> {
    let fields = row.split(',').map(str::trim).collect::<Vec<_>>();
    anyhow::ensure!(
        fields.len() == 5,
        "expected 5 nvidia-smi fields, got {} in {row:?}",
        fields.len()
    );
    let gpu_uuid = fields[0].to_owned();
    anyhow::ensure!(
        !gpu_uuid.is_empty(),
        "nvidia-smi returned an empty GPU UUID"
    );
    Ok(GpuSample {
        gpu_uuid,
        gpu_busy_pct: parse_percentage("utilization.gpu", fields[1])?,
        memory_controller_active_pct: parse_percentage("utilization.memory", fields[2])?,
        memory_used_mib: parse_optional_number(fields[3])?,
        power_draw_w: parse_optional_number(fields[4])?,
    })
}

fn parse_percentage(name: &str, value: &str) -> Result<f64> {
    let parsed = value
        .parse::<f64>()
        .with_context(|| format!("parse nvidia-smi {name} value {value:?}"))?;
    anyhow::ensure!(
        parsed.is_finite() && (0.0..=100.0).contains(&parsed),
        "nvidia-smi {name} must be in 0..=100, got {parsed}"
    );
    Ok(parsed)
}

fn parse_optional_number(value: &str) -> Result<Option<f64>> {
    if matches!(value, "N/A" | "[Not Supported]" | "Not Supported") {
        return Ok(None);
    }
    let parsed = value
        .parse::<f64>()
        .with_context(|| format!("parse optional nvidia-smi value {value:?}"))?;
    anyhow::ensure!(
        parsed.is_finite() && parsed >= 0.0,
        "nvidia-smi value must be finite and non-negative, got {parsed}"
    );
    Ok(Some(parsed))
}

fn summarize(
    stack: &str,
    interval_ms: u64,
    elapsed: Duration,
    samples: Vec<GpuSample>,
    failed_sample_count: usize,
) -> Result<GpuSaturation> {
    let gpu_uuid = samples
        .first()
        .map(|sample| sample.gpu_uuid.clone())
        .context("GPU saturation capture contains no valid samples")?;
    anyhow::ensure!(
        samples.iter().all(|sample| sample.gpu_uuid == gpu_uuid),
        "GPU UUID changed during saturation capture"
    );
    let mut gpu_busy = samples
        .iter()
        .map(|sample| sample.gpu_busy_pct / 100.0)
        .collect::<Vec<_>>();
    let mut memory_active = samples
        .iter()
        .map(|sample| sample.memory_controller_active_pct / 100.0)
        .collect::<Vec<_>>();
    let memory_used = optional_percentiles(samples.iter().map(|sample| sample.memory_used_mib));
    let power = optional_percentiles(samples.iter().map(|sample| sample.power_draw_w));
    let (gpu_busy_p50, gpu_busy_p99) = percentiles(&mut gpu_busy)?;
    let (memory_controller_active_p50, memory_controller_active_p99) =
        percentiles(&mut memory_active)?;
    Ok(GpuSaturation {
        schema: SCHEMA.to_owned(),
        source: "nvidia-smi".to_owned(),
        stack: stack.to_owned(),
        gpu_uuid,
        measured_window_ms: elapsed.as_secs_f64() * 1000.0,
        sample_interval_ms: interval_ms,
        sample_count: samples.len(),
        failed_sample_count,
        gpu_busy_p50,
        gpu_busy_p99,
        memory_controller_active_p50,
        memory_controller_active_p99,
        memory_used_mib_p50: memory_used.map(|pair| pair.0),
        memory_used_mib_p99: memory_used.map(|pair| pair.1),
        power_draw_w_p50: power.map(|pair| pair.0),
        power_draw_w_p99: power.map(|pair| pair.1),
    })
}

fn optional_percentiles(values: impl Iterator<Item = Option<f64>>) -> Option<(f32, f32)> {
    let values = values.collect::<Option<Vec<_>>>()?;
    let mut values = values;
    percentiles(&mut values).ok()
}

fn percentiles(values: &mut [f64]) -> Result<(f32, f32)> {
    anyhow::ensure!(!values.is_empty(), "cannot summarize empty samples");
    anyhow::ensure!(
        values.iter().all(|value| value.is_finite()),
        "cannot summarize non-finite samples"
    );
    values.sort_by(f64::total_cmp);
    let p50 = nearest_rank(values, 0.50);
    let p99 = nearest_rank(values, 0.99);
    Ok((p50 as f32, p99 as f32))
}

fn nearest_rank(sorted: &[f64], quantile: f64) -> f64 {
    let rank = (quantile * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

fn env_flag(name: &str) -> Result<bool> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => Ok(true),
        Ok(value) => bail!("{name} must be 0 or 1, got {value:?}"),
        Err(error) => Err(error).with_context(|| format!("read {name}")),
    }
}

fn positive_env_u64(name: &str) -> Result<Option<u64>> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(value) => {
            let parsed = value
                .parse::<u64>()
                .with_context(|| format!("{name} must be a positive integer, got {value:?}"))?;
            anyhow::ensure!(parsed > 0, "{name} must be greater than zero");
            Ok(Some(parsed))
        }
        Err(error) => Err(error).with_context(|| format!("read {name}")),
    }
}

fn positive_env_usize(name: &str) -> Result<Option<usize>> {
    positive_env_u64(name)?
        .map(|value| usize::try_from(value).context(format!("{name} does not fit usize")))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(gpu: f64, memory: f64, used: Option<f64>, power: Option<f64>) -> GpuSample {
        GpuSample {
            gpu_uuid: "GPU-test".into(),
            gpu_busy_pct: gpu,
            memory_controller_active_pct: memory,
            memory_used_mib: used,
            power_draw_w: power,
        }
    }

    #[test]
    fn parses_nvidia_smi_csv_without_units() {
        let parsed = parse_sample("GPU-abc, 97, 83, 22341, 71.25").unwrap();
        assert_eq!(parsed.gpu_uuid, "GPU-abc");
        assert_eq!(parsed.gpu_busy_pct, 97.0);
        assert_eq!(parsed.memory_controller_active_pct, 83.0);
        assert_eq!(parsed.memory_used_mib, Some(22341.0));
        assert_eq!(parsed.power_draw_w, Some(71.25));
    }

    #[test]
    fn accepts_unsupported_optional_driver_counters() {
        let parsed = parse_sample("GPU-abc, 50, 25, N/A, [Not Supported]").unwrap();
        assert_eq!(parsed.memory_used_mib, None);
        assert_eq!(parsed.power_draw_w, None);
    }

    #[test]
    fn summary_is_fractional_and_validated() {
        let samples = vec![
            sample(10.0, 20.0, Some(100.0), Some(20.0)),
            sample(80.0, 60.0, Some(120.0), Some(40.0)),
            sample(100.0, 90.0, Some(140.0), Some(60.0)),
        ];
        let summary = summarize("smid", 100, Duration::from_secs(1), samples, 0).unwrap();
        assert_eq!(summary.gpu_busy_p50, 0.8);
        assert_eq!(summary.gpu_busy_p99, 1.0);
        assert_eq!(summary.memory_controller_active_p50, 0.6);
        assert_eq!(summary.memory_used_mib_p50, Some(120.0));
        summary.validate(3, 0.9).unwrap();
    }

    #[test]
    fn validation_fails_closed_on_sparse_or_corrupt_capture() {
        let mut summary = summarize(
            "smid",
            100,
            Duration::from_secs(1),
            vec![sample(50.0, 50.0, None, None)],
            2,
        )
        .unwrap();
        assert!(summary.validate(3, 0.9).is_err());
        summary.sample_count = 20;
        summary.failed_sample_count = 3;
        assert!(summary.validate(3, 0.9).is_err());
        summary.failed_sample_count = 0;
        summary.gpu_busy_p50 = 1.1;
        assert!(summary.validate(3, 0.9).is_err());
    }
}
