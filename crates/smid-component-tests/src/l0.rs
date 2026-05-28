//! L0 smoke: connect, compile a 2-layer module, run one forward, exit
//! cleanly. Designed to be the cheapest possible signal that the runtime
//! is loadable on this instance.

use anyhow::Result;
use smid_ir::{
    ir::{Node, NodeId},
    ops::{DType, MatMul, Op},
    IrModule, TensorId,
};
use smid_runtime::engine::Engine;
use std::collections::HashMap;

/// Outcome of an L0 smoke run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SmokeReport {
    /// Time spent compiling the engine, in milliseconds.
    pub compile_ms: u128,
    /// Time spent on the single forward pass, in milliseconds.
    pub forward_ms: u128,
    /// First output element, sanity check.
    pub first_output_element: f32,
    /// Number of output elements.
    pub output_len: usize,
}

/// Build a tiny 2-MatMul module, compile, run forward. Returns the
/// timing & a hash of the output for downstream comparison.
pub fn run_smoke() -> Result<SmokeReport> {
    let module = tiny_two_layer();
    let mut weights = HashMap::new();
    weights.insert("W0".to_string(), identity_like(4, 4));
    weights.insert("W1".to_string(), identity_like(4, 4));

    let t0 = std::time::Instant::now();
    let mut engine = Engine::compile_cpu_fallback(&module)?;
    engine.weights = weights;
    let compile_ms = t0.elapsed().as_millis();

    let mut inputs = HashMap::new();
    inputs.insert(TensorId(0), vec![1.0f32, 0.5, -0.25, 2.0]);

    let t1 = std::time::Instant::now();
    let out = engine.run_module(&inputs)?;
    let forward_ms = t1.elapsed().as_millis();

    if out.is_empty() {
        anyhow::bail!("smoke: empty output tensor");
    }

    Ok(SmokeReport {
        compile_ms,
        forward_ms,
        first_output_element: out[0],
        output_len: out.len(),
    })
}

/// A tiny 2-MatMul module: input → MatMul(W0) → MatMul(W1) → output.
/// Both weights are 4×4, so the output is the same shape as the input.
fn tiny_two_layer() -> IrModule {
    IrModule {
        inputs: vec![TensorId(0)],
        outputs: vec![TensorId(2)],
        nodes: vec![
            Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: 4,
                    k: 4,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("W0".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            },
            Node {
                id: NodeId(1),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: 4,
                    k: 4,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("W1".into()),
                }),
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
            },
        ],
    }
}

fn identity_like(rows: usize, cols: usize) -> Vec<f32> {
    let n = rows.min(cols);
    let mut w = vec![0.0f32; rows * cols];
    for i in 0..n {
        w[i * cols + i] = 1.0;
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_completes_on_cpu() {
        let r = run_smoke().expect("smoke run must succeed on CPU");
        assert_eq!(r.output_len, 4);
        // Identity × identity × input = input.
        assert!((r.first_output_element - 1.0).abs() < 1e-5);
    }
}
