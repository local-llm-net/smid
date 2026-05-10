//! Greedy selection optimizer with backtracking.

use anyhow::Result;
use smid_algorithms::{
    algorithm::{Algorithm, Context, Target},
    catalog::Catalog,
};
use smid_analysis::bundle::AnalysisBundle;
use smid_ir::IrModule;

use crate::result::{AlgorithmChoice, SelectionResult};

/// Run the selection optimizer.
///
/// Phase 0: exact-only greedy pass.
/// For each node, find all applicable algorithms, pick the cheapest one.
/// Since Phase 0 only registers exact stubs, this is deterministic.
pub fn select(
    module: &IrModule,
    _bundle: &AnalysisBundle,
    catalog: &Catalog,
    target: &Target,
) -> Result<SelectionResult> {
    let ctx = Context {};
    let mut choices = Vec::with_capacity(module.nodes.len());

    for node in &module.nodes {
        let op_kind = smid_algorithms::op_kind_of(&node.op);
        let candidates: Vec<&std::sync::Arc<dyn Algorithm>> = catalog.for_op(op_kind).collect();

        if candidates.is_empty() {
            anyhow::bail!(
                "no algorithms registered for op kind {:?} on node {:?}",
                op_kind,
                node.id
            );
        }

        let mut best: Option<(&std::sync::Arc<dyn Algorithm>, f64)> = None;
        for algo in candidates {
            let app = algo.applicability(&node.op, &ctx);
            if !app.can_apply {
                continue;
            }
            let cost = algo.cost_model(&node.op, target).relative_cost;
            match best {
                None => best = Some((algo, cost)),
                Some((_, best_cost)) if cost < best_cost => best = Some((algo, cost)),
                Some(_) => {}
            }
        }

        let (algo, cost) = best.ok_or_else(|| {
            anyhow::anyhow!(
                "no applicable algorithm for node {:?} (op kind {:?})",
                node.id,
                op_kind
            )
        })?;

        choices.push(AlgorithmChoice {
            node_id: node.id,
            op_kind,
            algorithm: std::sync::Arc::clone(algo),
            estimated_cost: cost,
        });
    }

    Ok(SelectionResult { choices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_algorithms::default_catalog;
    use smid_ir::{
        ir::{Node, NodeId},
        ops::{DType, MatMul, Op},
        types::TensorType,
        weights::WeightRef,
        IrModule, TensorId,
    };

    fn simple_matmul_module() -> IrModule {
        IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: 32,
                    n: 64,
                    k: 128,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        }
    }

    #[test]
    fn exact_only_selects_stub() {
        let module = simple_matmul_module();
        let catalog = default_catalog();
        let bundle = AnalysisBundle {};
        let target = Target { id: "test".into() };
        let result = select(&module, &bundle, &catalog, &target).unwrap();
        assert_eq!(result.choices.len(), 1);
        assert_eq!(result.choices[0].node_id, NodeId(0));
        assert_eq!(
            result.choices[0].op_kind,
            smid_algorithms::algorithm::OpKind::MatMul
        );
        assert_eq!(result.choices[0].estimated_cost, 1.0);
    }

    #[test]
    fn no_algorithm_fails() {
        let module = simple_matmul_module();
        let catalog = Catalog::new(); // empty
        let bundle = AnalysisBundle {};
        let target = Target { id: "test".into() };
        assert!(select(&module, &bundle, &catalog, &target).is_err());
    }
}
