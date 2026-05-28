//! Integration test: empirical sensitivity analysis driven by the runtime engine.
//!
//! Demonstrates that `smid_analysis::sensitivity::analyze_empirical` can be
//! driven by `Engine::run_module_with_weights` without `smid-analysis`
//! depending on `smid-runtime`. Each tile of the weight is perturbed in
//! place; the L2 distance between the perturbed and baseline outputs becomes
//! the per-tile sensitivity score.

use std::collections::HashMap;

use smid_analysis::sensitivity::analyze_empirical;
use smid_ir::{
    ir::{Node, NodeId},
    ops::{DType, MatMul, Op},
    IrModule, TensorId,
};
use smid_runtime::engine::Engine;

#[test]
fn empirical_sensitivity_through_engine() {
    // A single MatMul node: y = a @ W, with W as a 4×4 weight tensor.
    let module = IrModule {
        inputs: vec![TensorId(0)],
        outputs: vec![TensorId(1)],
        nodes: vec![Node {
            id: NodeId(0),
            op: Op::MatMul(MatMul {
                m: 1,
                n: 4,
                k: 4,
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

    let weights = {
        let mut w = HashMap::new();
        // Identity-ish: y[i] = a[i].
        w.insert(
            "W".to_string(),
            vec![
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
        );
        w
    };

    let mut engine = Engine::compile_cpu_fallback(&module).expect("engine compiles");
    engine.weights.insert("W".to_string(), weights["W"].clone());

    let inputs = {
        let mut m = HashMap::new();
        m.insert(TensorId(0), vec![0.5f32, -1.0, 2.0, 0.25]);
        m
    };

    let run_fn = |w: &HashMap<String, Vec<f32>>| -> anyhow::Result<Vec<f32>> {
        engine.run_module_with_weights(&inputs, w)
    };

    // 2×2 tiles → 4 tiles total.
    let map = analyze_empirical(&module, &weights, run_fn, 0.05, 4)
        .expect("empirical analysis succeeds");

    assert_eq!(map.method, "Empirical");
    assert_eq!(map.ops.len(), 1, "one MatMul op");
    let op = &map.ops[0];
    assert_eq!(op.op_kind, "MatMul");
    assert_eq!(op.tiles.len(), 4, "16 elements / 4 elements per tile = 4 tiles");

    // Tiles perturbing the weight rows whose input is nonzero should have
    // higher raw divergence than those that don't move output. With our
    // identity W and input [0.5, -1, 2, 0.25] every row contributes to the
    // output, so the map should be normalised but with non-zero spread.
    assert!((map.global_max - 1.0).abs() < 1e-3, "normalised to 1.0");
    let max_score = op.tiles.iter().map(|t| t.score).fold(0.0f32, f32::max);
    assert!(max_score > 0.0, "at least one tile should be sensitive");
}
