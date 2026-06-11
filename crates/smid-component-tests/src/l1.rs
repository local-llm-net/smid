//! L1 per-kernel verifier: enumerate a fixed set of (op, shape, dtype)
//! cases, exercise each through the engine, compare against the pure-Rust
//! reference, write a `KernelDiffReport` if any mismatch.
//!
//! The orchestrator drives this on the vast.ai instance with the real
//! engine compiled against cudarc. When run locally without a GPU the
//! engine falls back to CPU reference inside the runtime — which is
//! *the same code* the verifier uses as reference, so on CPU the
//! verifier will always pass. The signal value of this verifier is GPU
//! divergence detection.

use anyhow::Result;
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use smid_ir::{
    ir::{Node, NodeId},
    ops::{DType, MatMul, Op},
    IrModule, TensorId,
};
use smid_runtime::engine::Engine;
use smid_storage::{KernelDiffReport, KernelMismatch, Reproducer};
use std::collections::HashMap;

use crate::reference;

/// A single (op, shape, dtype) test case.
#[derive(Debug, Clone)]
pub struct KernelCase {
    /// Logical case name for tracing.
    pub name: String,
    /// Op variant label, e.g. `MatMul`.
    pub op_kind: String,
    /// Component tag identifying which kernel template.
    pub tag: String,
    /// Shape: for MatMul `[m, n, k]`.
    pub shape: Vec<u32>,
    /// Op dtype labels, `[a, b, c]`.
    pub dtypes: [String; 3],
    /// Single-node IR for this case.
    pub module: IrModule,
    /// Input bytes for `module.inputs[0]`, packed f32 little-endian.
    pub input_bytes: Vec<u8>,
    /// Weight bytes for the MatMul (`b_is_weight=true`), packed f32 LE.
    pub weight_bytes: Vec<u8>,
    /// Reference weight bytes. `None` ⇒ use `weight_bytes` (the common
    /// case). Production code uses this when smid's loaded weights have
    /// been quantised but the reference is computed in fp32, so the byte
    /// representations differ legitimately.
    pub reference_weight_bytes: Option<Vec<u8>>,
    /// Tolerance: absolute.
    pub atol: f64,
    /// Tolerance: relative.
    pub rtol: f64,
}

impl KernelCase {
    /// Generate a deterministic MatMul case with random inputs.
    pub fn matmul_f32(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let w: Vec<f32> = (0..k * n)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("W".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let input_bytes = f32_slice_to_bytes(&a);
        let weight_bytes = f32_slice_to_bytes(&w);
        Self {
            name: format!("matmul-f32-{m}x{n}x{k}-seed{seed}"),
            op_kind: "MatMul".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_CONST_FOLDED.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes,
            weight_bytes,
            reference_weight_bytes: None,
            atol: 1e-4,
            rtol: 1e-3,
        }
    }
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Result of one verifier run.
#[derive(Debug, Clone)]
pub struct VerifierReport {
    /// Total cases attempted.
    pub total: usize,
    /// Cases that matched reference within tolerance.
    pub passed: usize,
    /// Cases that mismatched. Always written to `KernelDiffReport`.
    pub failed: usize,
    /// Per-failure reproducers (one per failed case).
    pub reproducers: Vec<Reproducer>,
    /// The full kernel-diff report. Empty mismatches when all passed.
    pub diff_report: KernelDiffReport,
}

/// Run a list of kernel cases, return a verifier report.
///
/// `run_id` ties the report to a storage location; the caller is
/// responsible for uploading the report + reproducers.
pub fn run_kernel_verifier(run_id: &str, cases: Vec<KernelCase>) -> Result<VerifierReport> {
    let mut mismatches = Vec::new();
    let mut reproducers = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;
    let total = cases.len();

    for case in cases {
        match run_one_case(&case) {
            Ok((smid_out, ref_out, compare)) => {
                if compare.passed {
                    passed += 1;
                } else {
                    failed += 1;
                    mismatches.push(KernelMismatch {
                        node_id: 0,
                        kernel_name: "smid_kernel_0".into(),
                        tag: case.tag.clone(),
                        dtypes: case.dtypes.clone(),
                        shape: case.shape.clone(),
                        samples: compare.mismatched_samples.clone(),
                        max_abs_error: compare.max_abs_error,
                        max_rel_error: compare.max_rel_error,
                    });
                    reproducers.push(Reproducer {
                        op_kind: case.op_kind.clone(),
                        dtypes: case.dtypes.clone(),
                        shape: case.shape.clone(),
                        weight_hash: Some(
                            blake3::hash(&case.weight_bytes).to_hex().to_string(),
                        ),
                        input_bytes_b64: Some(B64.encode(&case.input_bytes)),
                        input_object_keys: vec![],
                        input_hash: blake3::hash(&case.input_bytes).to_hex().to_string(),
                        expected_output_hash: Some(
                            blake3::hash(&f32_slice_to_bytes(&ref_out)).to_hex().to_string(),
                        ),
                        smid_output_hash: Some(
                            blake3::hash(&f32_slice_to_bytes(&smid_out)).to_hex().to_string(),
                        ),
                        notes: Some(format!(
                            "{}: max_abs={:.3e} max_rel={:.3e}",
                            case.name, compare.max_abs_error, compare.max_rel_error
                        )),
                    });
                }
            }
            Err(e) => {
                failed += 1;
                mismatches.push(KernelMismatch {
                    node_id: 0,
                    kernel_name: "smid_kernel_0".into(),
                    tag: case.tag.clone(),
                    dtypes: case.dtypes.clone(),
                    shape: case.shape.clone(),
                    samples: vec![],
                    max_abs_error: f64::INFINITY,
                    max_rel_error: f64::INFINITY,
                });
                reproducers.push(Reproducer {
                    op_kind: case.op_kind.clone(),
                    dtypes: case.dtypes.clone(),
                    shape: case.shape.clone(),
                    weight_hash: Some(blake3::hash(&case.weight_bytes).to_hex().to_string()),
                    input_bytes_b64: Some(B64.encode(&case.input_bytes)),
                    input_object_keys: vec![],
                    input_hash: blake3::hash(&case.input_bytes).to_hex().to_string(),
                    expected_output_hash: None,
                    smid_output_hash: None,
                    notes: Some(format!("{}: engine error: {e}", case.name)),
                });
            }
        }
    }

    Ok(VerifierReport {
        total,
        passed,
        failed,
        reproducers,
        diff_report: KernelDiffReport {
            run_id: run_id.to_string(),
            mismatches,
        },
    })
}

/// Run a single case through the engine, return `(smid_output, reference_output, compare)`.
fn run_one_case(case: &KernelCase) -> Result<(Vec<f32>, Vec<f32>, reference::CompareResult)> {
    // CUDA-first auto-detect: on a vast.ai GPU box this links cudarc +
    // nvcc-compiled PTX; on a dev/CPU box the engine returns stub
    // kernels and the runtime uses the pure-Rust reference. The signal
    // value of L1 is the GPU path — but the CPU path must still pass
    // so dev-machine iteration isn't blocked.
    let mut engine = Engine::compile(&case.module)?;
    tracing::info!(
        "L1 case {}: engine target={:?} kernels_loaded={}",
        case.name,
        engine.target(),
        engine.kernel_count()
    );
    let weights = bytes_to_f32_vec(&case.weight_bytes);
    engine.weights.insert("W".to_string(), weights.clone());

    let inputs = {
        let mut m = HashMap::new();
        m.insert(case.module.inputs[0], bytes_to_f32_vec(&case.input_bytes));
        m
    };
    let smid_out = engine.run_module(&inputs)?;

    let ref_out = match case.op_kind.as_str() {
        "MatMul" => {
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let ref_w = match &case.reference_weight_bytes {
                Some(b) => bytes_to_f32_vec(b),
                None => weights.clone(),
            };
            // The engine now applies `x @ W^T` for `b_is_weight`
            // MatMuls — matches HF projection layout. Mirror that
            // in the reference; otherwise the synthetic L1 case
            // disagrees with the engine purely on a transpose
            // convention, hiding any real kernel divergence.
            reference::matmul_xwt_f32(&a, &ref_w, m, n, k)
        }
        other => anyhow::bail!("L1 verifier: unknown op kind {other}"),
    };

    let compare = reference::compare(&smid_out, &ref_out, case.rtol, case.atol);
    Ok((smid_out, ref_out, compare))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "diagnostic: print emitted .cu for the L1 suite — run with `--ignored --nocapture`"]
    fn dump_l1_suite_cu_source() {
        for case in [
            KernelCase::matmul_f32(1, 4, 4, 0),
            KernelCase::matmul_f32(8, 8, 8, 1),
            KernelCase::matmul_f32(16, 32, 16, 2),
            KernelCase::matmul_f32(64, 64, 64, 3),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let paths = smid_codegen_cuda::emit_and_compile(&case.module, tmp.path()).unwrap();
            for p in &paths {
                println!("======== {} (case: {}) ========", p.display(), case.name);
                println!("{}", std::fs::read_to_string(p).unwrap());
            }
        }
    }

    #[test]
    fn matmul_case_runs_and_passes_on_cpu_path() {
        let case = KernelCase::matmul_f32(2, 4, 3, 7);
        let report = run_kernel_verifier("rtest", vec![case]).unwrap();
        // On the CPU fallback the runtime *is* the reference, so this
        // must pass. The first GPU divergence will surface as `failed`.
        assert_eq!(report.total, 1);
        assert_eq!(report.passed, 1);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
        assert!(report.reproducers.is_empty());
    }

    #[test]
    fn injected_mismatch_writes_reproducer() {
        // Engine gets one set of weights; the verifier reference is
        // computed with a different set. The verifier must flag the
        // mismatch and emit a reproducer.
        let mut case = KernelCase::matmul_f32(2, 3, 2, 11);
        let mut ref_w = case.weight_bytes.clone();
        // Bump the first reference weight away from the engine's value.
        let mut b0 = f32::from_le_bytes([ref_w[0], ref_w[1], ref_w[2], ref_w[3]]);
        b0 += 1.0;
        ref_w[..4].copy_from_slice(&b0.to_le_bytes());
        case.reference_weight_bytes = Some(ref_w);

        let report = run_kernel_verifier("rtest", vec![case]).unwrap();
        assert_eq!(report.failed, 1);
        assert_eq!(report.reproducers.len(), 1);
        assert!(!report.diff_report.mismatches.is_empty());
        assert!(report.diff_report.mismatches[0].max_abs_error > 0.0);
        let repro = &report.reproducers[0];
        assert_eq!(repro.op_kind, "MatMul");
        assert!(repro.expected_output_hash.is_some());
        assert!(repro.smid_output_hash.is_some());
    }
}
