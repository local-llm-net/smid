//! L2 per-op fingerprint: run an engine through `run_module_with_observer`,
//! capture every intermediate, build a [`smid_eval::ModuleFingerprint`].
//!
//! The triage flow:
//!
//! 1. Capture an exact-fp16 reference fingerprint once and stash it in the
//!    `.smid` binary (or in object storage keyed by `module_hash`).
//! 2. After a code change, recapture on the same inputs.
//! 3. `first_divergence` returns the first node whose output disagrees,
//!    pinpointing the broken component without re-running L3/L4.

use std::collections::HashMap;

use anyhow::Result;
use smid_eval::fingerprint::{ModuleFingerprint, NodeFingerprint};
use smid_ir::{IrModule, TensorId};
use smid_runtime::engine::Engine;

/// Run the engine and produce a per-node fingerprint.
///
/// `module_hash` should be the canonical hash of the module shape — pass
/// `blake3::hash(serialized_ir_bytes)` from the caller. Mismatched
/// module hashes guarantee the diff reports `ModuleShapeMismatch`.
pub fn capture(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
    module_hash: impl Into<String>,
) -> Result<ModuleFingerprint> {
    let mut fp = ModuleFingerprint::new(module_hash);
    engine.run_module_with_observer(inputs, &engine.weights.clone(), |node_id, op_kind, out| {
        fp.push(NodeFingerprint::from_output(node_id.0, op_kind, out));
    })?;
    Ok(fp)
}

/// Convenience: blake3 a module's serialized bytes for the module-hash field.
pub fn module_hash(module: &IrModule) -> String {
    match smid_ir::archive::serialize(module) {
        Ok(bytes) => blake3::hash(&bytes).to_hex().to_string(),
        Err(_) => "unknown".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::{
        ir::{Node, NodeId},
        ops::{DType, MatMul, Op},
    };

    fn two_layer() -> IrModule {
        IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1, n: 4, k: 4,
                        a_dtype: DType::F32, b_dtype: DType::F32, c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("W0".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::MatMul(MatMul {
                        m: 1, n: 4, k: 4,
                        a_dtype: DType::F32, b_dtype: DType::F32, c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("W1".into()),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        }
    }

    fn identity(n: usize) -> Vec<f32> {
        let mut w = vec![0.0f32; n * n];
        for i in 0..n {
            w[i * n + i] = 1.0;
        }
        w
    }

    #[test]
    fn capture_records_every_node() {
        let m = two_layer();
        let mut engine = Engine::compile_cpu_fallback(&m).unwrap();
        engine.weights.insert("W0".into(), identity(4));
        engine.weights.insert("W1".into(), identity(4));

        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), vec![1.0, 2.0, 3.0, 4.0]);

        let fp = capture(&engine, &inputs, module_hash(&m)).unwrap();
        assert_eq!(fp.nodes.len(), 2);
        assert_eq!(fp.nodes[0].op_kind, "MatMul");
        assert_eq!(fp.nodes[1].op_kind, "MatMul");
        // Identity × identity × input = input → all rows have head[0]=1.
        assert!((fp.nodes[1].head[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn perturbed_weight_diverges_at_specific_node() {
        let m = two_layer();
        let mut a = Engine::compile_cpu_fallback(&m).unwrap();
        a.weights.insert("W0".into(), identity(4));
        a.weights.insert("W1".into(), identity(4));

        let mut b = Engine::compile_cpu_fallback(&m).unwrap();
        b.weights.insert("W0".into(), identity(4));
        // Perturb the SECOND layer in `b`. The fingerprint should match
        // at node 0 and diverge at node 1.
        let mut w1 = identity(4);
        w1[0] = 2.0;
        b.weights.insert("W1".into(), w1);

        let inputs = {
            let mut m = HashMap::new();
            m.insert(TensorId(0), vec![1.0, 2.0, 3.0, 4.0]);
            m
        };
        let fpa = capture(&a, &inputs, module_hash(&m)).unwrap();
        let fpb = capture(&b, &inputs, module_hash(&m)).unwrap();
        let d = fpa.first_divergence(&fpb).unwrap();
        assert_eq!(d.node_index, 1, "divergence must land on the perturbed node");
    }
}
