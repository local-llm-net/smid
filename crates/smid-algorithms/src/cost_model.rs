//! Cost estimates for algorithm selection.
//!
//! Phase 1–2: cost models are parameterized by operation shape, dtype,
//! and target bandwidth. Costs are normalized relative to a reference
//! H100 matmul of shape (4096, 4096, 4096) in FP16.

use smid_ir::ops::Op;

use crate::algorithm::Target;

/// Estimated execution cost on a specific target (lower is better).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostEstimate {
    /// Predicted relative cost normalized to a reference operation.
    pub relative_cost: f64,
}

/// Reference FLOPs for normalization: 2*4096*4096*4096 ≈ 137 GFLOP.
const REF_GFLOP: f64 = 2.0 * 4096.0 * 4096.0 * 4096.0 / 1e9;

/// Compute a shape-aware, bandwidth-normalized cost for any exact operation.
///
/// Returns relative_cost where 1.0 ≈ one reference H100 FP16 matmul.
pub fn op_cost(op: &Op, target: &Target) -> f64 {
    let bw = target.hbm_bandwidth_gb_s.max(1) as f64;
    match op {
        Op::MatMul(m) => {
            let gflop = 2.0 * m.m as f64 * m.n as f64 * m.k as f64 / 1e9;
            let bytes =
                ((m.m * m.k + m.k * m.n + m.m * m.n) * element_bytes(m.a_dtype)) as f64 / 1e9;
            // Compute-bound: FLOPs dominate, bandwidth adds floor.
            (gflop / REF_GFLOP).max(bytes / bw)
        }
        Op::Contract(c) => {
            let tot_a: u32 = c.a_shape.iter().product();
            let tot_b: u32 = c.b_shape.iter().product();
            let gflop = 2.0 * tot_a as f64 * tot_b as f64 / 1e9;
            (gflop / REF_GFLOP).max(0.01)
        }
        Op::Softmax(s) => {
            // 3-pass softmax: 5 * nelem FLOPs
            let nelem = s.dim as f64 * s.dim as f64; // rough upper bound
            let gflop = 5.0 * nelem / 1e9;
            (gflop / REF_GFLOP * 0.1).max(0.001)
        }
        Op::Norm(n) => {
            let nelem: f64 = n.normalized_shape.iter().map(|&s| s as f64).sum();
            let gflop = 4.0 * nelem / 1e9; // mean, var, normalize
            (gflop / REF_GFLOP * 0.1).max(0.001)
        }
        Op::Elementwise(_) => {
            // Bandwidth-bound: ~1 FLOP/element.
            0.001 // very cheap relative to matmul
        }
        Op::BiasAdd(_) => 0.001,
        Op::LastDimSlice(_) => 0.001,
        Op::Gather(g) => {
            let bytes = (g.vocab_size * g.embedding_dim) as f64 * 4.0 / 1e9;
            (bytes / bw).max(0.001)
        }
        Op::Reduce(r) => {
            let nelem = r.dim as f64;
            let gflop = nelem / 1e9;
            (gflop / REF_GFLOP * 0.1).max(0.001)
        }
        Op::KvRead(_) | Op::KvWrite(_) => 0.01,
        Op::Sample(_) => 0.005,
        Op::Attention(a) => {
            // Conservative bound: O(seq_len * num_heads * head_dim)
            // dot products; cost model can't see seq_len so we
            // budget for a typical 1k-token context.
            let nelem = (a.num_heads as f64) * (a.head_dim as f64) * 1024.0;
            let gflop = 4.0 * nelem / 1e9;
            (gflop / REF_GFLOP * 0.1).max(0.05)
        }
        Op::RotaryPositionEmbedding(r) => {
            let nelem = (r.num_heads * r.head_dim) as f64;
            let gflop = 2.0 * nelem / 1e9; // sin/cos + rotation
            (gflop / REF_GFLOP * 0.1).max(0.001)
        }
    }
}

fn element_bytes(dt: smid_ir::ops::DType) -> u32 {
    match dt {
        smid_ir::ops::DType::F32 => 4,
        smid_ir::ops::DType::F16 | smid_ir::ops::DType::Bf16 => 2,
        smid_ir::ops::DType::F8e4m3
        | smid_ir::ops::DType::F8e5m2
        | smid_ir::ops::DType::I8
        | smid_ir::ops::DType::U8 => 1,
        smid_ir::ops::DType::I32 => 4,
    }
}
