//! Megakernel fusion pass: groups adjacent IR nodes into fused kernels.
//!
//! Phase 1 fusion rules:
//! - Elementwise → elementwise: always fuse.
//! - MatMul → unary elementwise: fuse elementwise into matmul epilogue.
//! - MatMul → BiasAdd: fuse learned linear bias into the sole output store.
//! - MatMul → MatMul: fuse when they share inputs (QKV projections).
//!
//! Out of Phase 1 scope: Norm→MatMul (needs row-wise reduction),
//! Softmax fusion (needs cross-thread sync), KvRead/KvWrite (side effects).

use std::collections::{HashMap, HashSet};

use smid_ir::{
    ir::{IrModule, Node, NodeId, TensorId},
    ops::{DType, Op, RopeScaling},
};

/// A group of IR nodes fused into a single kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionGroup {
    /// Node IDs in this group, in topological order.
    pub nodes: Vec<NodeId>,
    /// Tensor IDs that are inputs to this group from outside.
    pub inputs: Vec<TensorId>,
    /// Tensor IDs that are outputs from this group consumed outside.
    pub outputs: Vec<TensorId>,
    /// Whether this group contains any MatMul (implies 2D thread topology).
    pub has_matmul: bool,
}

/// Run the fusion pass over an IR module.
///
/// Returns a list of fusion groups. Every node in the module appears in exactly
/// one group (possibly a singleton).
pub fn fuse_module(module: &IrModule) -> Vec<FusionGroup> {
    if module.nodes.is_empty() {
        return Vec::new();
    }

    let producer = build_producer_map(module);
    let consumers = build_consumer_map(module);

    let mut groups: Vec<FusionGroup> = Vec::new();
    let mut current: Vec<NodeId> = Vec::new();
    let mut current_set: HashSet<NodeId> = HashSet::new();

    for node in &module.nodes {
        if current.is_empty() {
            current.push(node.id);
            current_set.insert(node.id);
            continue;
        }

        if can_add_to_group(node, &current, &current_set, module, &producer, &consumers) {
            current.push(node.id);
            current_set.insert(node.id);
        } else {
            groups.push(finalize_group(&current, module, &consumers));
            current.clear();
            current_set.clear();
            current.push(node.id);
            current_set.insert(node.id);
        }
    }

    if !current.is_empty() {
        groups.push(finalize_group(&current, module, &consumers));
    }

    let groups = merge_parallel_bias_groups(groups, module);
    let groups = merge_decode_qkv_rope_attention_groups(groups, module);
    merge_standard_rope_attention_groups(groups, module)
}

/// Coalesce Q/K/V `MatMul -> BiasAdd` groups that share one activation.
///
/// The greedy pass deliberately keeps a projection epilogue executable, which
/// means a following projection cannot join the now-mixed group. A short
/// post-pass recognizes the canonical six-node learned-bias topology and
/// exposes it to the specialized multi-output emitter/runtime as one group.
fn merge_parallel_bias_groups(groups: Vec<FusionGroup>, module: &IrModule) -> Vec<FusionGroup> {
    let mut merged = Vec::with_capacity(groups.len());
    let mut index = 0;
    while index < groups.len() {
        let candidate = groups.get(index..index + 3);
        let shared_input = candidate.and_then(|triple| {
            let first = triple.first()?.inputs.as_slice();
            (first.len() == 1 && triple.iter().all(|group| group.inputs == first))
                .then_some(first[0])
        });
        let executable = candidate.is_some_and(|triple| {
            triple.iter().all(|group| {
                if group.nodes.len() != 2 || group.outputs.len() != 1 {
                    return false;
                }
                let Some(matmul_node) = module.nodes.iter().find(|n| n.id == group.nodes[0]) else {
                    return false;
                };
                let Some(bias_node) = module.nodes.iter().find(|n| n.id == group.nodes[1]) else {
                    return false;
                };
                let (Op::MatMul(matmul), Op::BiasAdd(bias)) = (&matmul_node.op, &bias_node.op)
                else {
                    return false;
                };
                matmul.b_is_weight
                    && bias.dim == matmul.n
                    && matmul_node.inputs == group.inputs
                    && matmul_node.outputs.as_slice() == bias_node.inputs.as_slice()
                    && bias_node.outputs.as_slice() == group.outputs.as_slice()
            })
        });
        if executable {
            if let (Some(triple), Some(input)) = (candidate, shared_input) {
                merged.push(FusionGroup {
                    nodes: triple
                        .iter()
                        .flat_map(|group| group.nodes.iter().copied())
                        .collect(),
                    inputs: vec![input],
                    outputs: triple
                        .iter()
                        .flat_map(|group| group.outputs.iter().copied())
                        .collect(),
                    has_matmul: true,
                });
                index += 3;
                continue;
            }
        }
        merged.push(groups[index].clone());
        index += 1;
    }
    merged
}

/// Node identities for the exact decode QKV→RoPE→attention megakernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeQkvRopeAttentionIds {
    /// Q, K, and V weighted projections.
    pub projections: [NodeId; 3],
    /// Optional learned Q, K, and V biases (Qwen-family topology).
    pub biases: Option<[NodeId; 3]>,
    /// Optional per-head Q and K RMSNorm nodes (Qwen 3 / Gemma 3 topology).
    pub qk_norms: Option<[NodeId; 2]>,
    /// Q and K compatible split-half RoPE nodes.
    pub ropes: [NodeId; 2],
    /// Attention node that consumes rotated Q/K and projected V.
    pub attention: NodeId,
}

/// Whether Q/K RoPE schedules are identical and executable inside attention
/// fusion for the requested head dimension.
pub fn compatible_attention_rope_scaling(q: &RopeScaling, k: &RopeScaling, head_dim: u32) -> bool {
    match (q, k) {
        (RopeScaling::None, RopeScaling::None) => true,
        (RopeScaling::Linear(q_scaling), RopeScaling::Linear(k_scaling))
            if q_scaling.factor.is_finite()
                && q_scaling.factor >= 1.0
                && q_scaling.factor == k_scaling.factor =>
        {
            true
        }
        (RopeScaling::Llama3(q_scaling), RopeScaling::Llama3(k_scaling)) => {
            head_dim % 2 == 0
                && q_scaling.factors.len() == head_dim as usize / 2
                && q_scaling.factors == k_scaling.factors
                && q_scaling
                    .factors
                    .iter()
                    .all(|factor| factor.is_finite() && *factor > 0.0)
        }
        _ => false,
    }
}

/// Recognize the production BF16 decode topology implemented by the
/// projection-to-attention megakernel.
///
/// The kernel uses one block per KV head and places every Q head sharing that
/// KV head in the block's second thread dimension. This computes K/V exactly
/// once under GQA. The block-size guard is part of recognition so an
/// unsupported architecture retains the per-node fallback instead of emitting
/// an unlaunchable CUDA kernel.
pub fn decode_qkv_rope_attention_ids(
    module: &IrModule,
    group: &FusionGroup,
) -> Option<DecodeQkvRopeAttentionIds> {
    if group.inputs.len() != 1 || group.outputs.len() != 1 {
        return None;
    }
    let (biased, qk_normalized) = match group.nodes.len() {
        6 => (false, false),
        8 => (false, true),
        9 => (true, false),
        11 => (true, true),
        _ => return None,
    };
    let projection_ids = if biased {
        [group.nodes[0], group.nodes[2], group.nodes[4]]
    } else {
        [group.nodes[0], group.nodes[1], group.nodes[2]]
    };
    let bias_ids = biased.then_some([group.nodes[1], group.nodes[3], group.nodes[5]]);
    let projection_tail = if biased { 6 } else { 3 };
    let qk_norm_ids = qk_normalized.then_some([
        group.nodes[projection_tail],
        group.nodes[projection_tail + 1],
    ]);
    let rope_offset = projection_tail + if qk_normalized { 2 } else { 0 };
    let rope_ids = [group.nodes[rope_offset], group.nodes[rope_offset + 1]];
    let attention_id = group.nodes[rope_offset + 2];

    let projection_nodes = projection_ids
        .iter()
        .map(|id| module.nodes.iter().find(|node| node.id == *id))
        .collect::<Option<Vec<_>>>()?;
    let projections = projection_nodes
        .iter()
        .map(|node| match &node.op {
            Op::MatMul(matmul) => Some(matmul),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    if projections.iter().any(|matmul| {
        !matmul.b_is_weight
            || matmul.a_dtype != DType::F32
            || !matches!(matmul.b_dtype, DType::F32 | DType::Bf16)
            || matmul.c_dtype != DType::F32
    }) || projections
        .iter()
        .any(|matmul| matmul.k != projections[0].k)
        || projection_nodes
            .iter()
            .any(|node| node.inputs.as_slice() != group.inputs.as_slice())
    {
        return None;
    }

    let raw_projected_outputs = if let Some(ids) = bias_ids {
        let mut outputs = [TensorId(0); 3];
        for index in 0..3 {
            let bias_node = module.nodes.iter().find(|node| node.id == ids[index])?;
            let Op::BiasAdd(bias) = &bias_node.op else {
                return None;
            };
            if bias.dim != projections[index].n
                || projection_nodes[index].outputs.as_slice() != bias_node.inputs.as_slice()
                || bias_node.outputs.len() != 1
            {
                return None;
            }
            outputs[index] = bias_node.outputs[0];
        }
        outputs
    } else {
        if projection_nodes.iter().any(|node| node.outputs.len() != 1) {
            return None;
        }
        [
            projection_nodes[0].outputs[0],
            projection_nodes[1].outputs[0],
            projection_nodes[2].outputs[0],
        ]
    };

    let mut projected_outputs = raw_projected_outputs;
    let qk_norm_nodes = if let Some(ids) = qk_norm_ids {
        Some(
            ids.iter()
                .map(|id| module.nodes.iter().find(|node| node.id == *id))
                .collect::<Option<Vec<_>>>()?,
        )
    } else {
        None
    };
    if let Some(nodes) = qk_norm_nodes.as_ref() {
        for index in 0..2 {
            let Op::Norm(norm) = &nodes[index].op else {
                return None;
            };
            if !norm.has_gamma
                || norm.has_beta
                || norm.gamma_name.is_none()
                || norm.gamma_offset != 0.0
                || !norm.epsilon.is_finite()
                || norm.epsilon < 0.0
                || nodes[index].inputs.as_slice() != [raw_projected_outputs[index]]
                || nodes[index].outputs.len() != 1
            {
                return None;
            }
            projected_outputs[index] = nodes[index].outputs[0];
        }
    }

    let q_rope_node = module.nodes.iter().find(|node| node.id == rope_ids[0])?;
    let k_rope_node = module.nodes.iter().find(|node| node.id == rope_ids[1])?;
    let attention_node = module.nodes.iter().find(|node| node.id == attention_id)?;
    let (
        Op::RotaryPositionEmbedding(q_rope),
        Op::RotaryPositionEmbedding(k_rope),
        Op::Attention(attention),
    ) = (&q_rope_node.op, &k_rope_node.op, &attention_node.op)
    else {
        return None;
    };
    if !compatible_attention_rope_scaling(&q_rope.scaling, &k_rope.scaling, attention.head_dim)
        || q_rope.rope_theta != k_rope.rope_theta
        || q_rope.head_dim != attention.head_dim
        || k_rope.head_dim != attention.head_dim
        || q_rope.num_heads != attention.num_heads
        || k_rope.num_heads != attention.num_kv_heads
        || attention.num_kv_heads == 0
        || attention.num_heads % attention.num_kv_heads != 0
        || attention.head_dim == 0
        || (qk_normalized
            && (attention.head_dim < 32
                || attention.head_dim > 256
                || attention.head_dim % 32 != 0
                || qk_norm_nodes.as_ref().map_or(true, |nodes| {
                    nodes.iter().any(|node| {
                        !matches!(
                            &node.op,
                            Op::Norm(norm)
                                if norm.normalized_shape.last() == Some(&attention.head_dim)
                        )
                    })
                })))
        || attention.head_dim % 2 != 0
        || attention
            .head_dim
            .checked_mul(attention.num_heads / attention.num_kv_heads)?
            > 1024
        || projections[0].n != attention.num_heads.checked_mul(attention.head_dim)?
        || projections[1].n != attention.num_kv_heads.checked_mul(attention.head_dim)?
        || projections[2].n != projections[1].n
        || q_rope_node.inputs.as_slice() != [projected_outputs[0]]
        || k_rope_node.inputs.as_slice() != [projected_outputs[1]]
        || q_rope_node.outputs.len() != 1
        || k_rope_node.outputs.len() != 1
        || attention_node.inputs.as_slice()
            != [
                q_rope_node.outputs[0],
                k_rope_node.outputs[0],
                projected_outputs[2],
            ]
        || attention_node.outputs.as_slice() != group.outputs.as_slice()
    {
        return None;
    }

    let sole_consumer = |tensor: TensorId, expected: NodeId| {
        module
            .nodes
            .iter()
            .filter(|node| node.inputs.contains(&tensor))
            .map(|node| node.id)
            .eq(std::iter::once(expected))
    };
    let q_projection_consumer = qk_norm_ids.map_or(q_rope_node.id, |ids| ids[0]);
    let k_projection_consumer = qk_norm_ids.map_or(k_rope_node.id, |ids| ids[1]);
    if !sole_consumer(raw_projected_outputs[0], q_projection_consumer)
        || !sole_consumer(raw_projected_outputs[1], k_projection_consumer)
        || !sole_consumer(raw_projected_outputs[2], attention_node.id)
        || qk_norm_ids.is_some_and(|_| {
            !sole_consumer(projected_outputs[0], q_rope_node.id)
                || !sole_consumer(projected_outputs[1], k_rope_node.id)
        })
        || !sole_consumer(q_rope_node.outputs[0], attention_node.id)
        || !sole_consumer(k_rope_node.outputs[0], attention_node.id)
    {
        return None;
    }

    Some(DecodeQkvRopeAttentionIds {
        projections: projection_ids,
        biases: bias_ids,
        qk_norms: qk_norm_ids,
        ropes: rope_ids,
        attention: attention_id,
    })
}

/// Merge adjacent QKV, Q-RoPE, K-RoPE, and attention groups when their full
/// decode topology is executable as one kernel.
fn merge_decode_qkv_rope_attention_groups(
    groups: Vec<FusionGroup>,
    module: &IrModule,
) -> Vec<FusionGroup> {
    let mut merged = Vec::with_capacity(groups.len());
    let mut index = 0;
    while index < groups.len() {
        let mut consumed = 0;
        for group_count in [6, 4] {
            let Some(candidate) = groups.get(index..index + group_count) else {
                continue;
            };
            if !candidate[1..].iter().all(|group| group.nodes.len() == 1)
                || !matches!(candidate[0].nodes.len(), 3 | 6)
            {
                continue;
            }
            let prospective = FusionGroup {
                nodes: candidate
                    .iter()
                    .flat_map(|group| group.nodes.iter().copied())
                    .collect(),
                inputs: candidate[0].inputs.clone(),
                outputs: candidate[group_count - 1].outputs.clone(),
                has_matmul: true,
            };
            if decode_qkv_rope_attention_ids(module, &prospective).is_some() {
                merged.push(prospective);
                consumed = group_count;
                break;
            }
        }
        if consumed > 0 {
            index += consumed;
            continue;
        }
        merged.push(groups[index].clone());
        index += 1;
    }
    merged
}

/// Fuse the canonical `Q RoPE, K RoPE, Attention` tail for standard, uniformly
/// linearly-scaled, or static per-pair Llama 3 RoPE.
///
/// Attention can rotate Q/K while loading them, persist the rotated current K
/// row, and read historical rotated K from cache. Keeping this as a post-pass
/// preserves the greedy planner's simple producer/consumer rules while
/// exposing one exact three-node launch boundary. Dynamic LongRoPE schedules
/// retain their standalone kernels because schedule selection depends on the
/// invocation sequence length.
fn merge_standard_rope_attention_groups(
    groups: Vec<FusionGroup>,
    module: &IrModule,
) -> Vec<FusionGroup> {
    let mut merged = Vec::with_capacity(groups.len());
    let mut index = 0;
    while index < groups.len() {
        let candidate = groups.get(index..index + 3);
        let topology = candidate.and_then(|triple| {
            if triple.iter().any(|group| group.nodes.len() != 1) {
                return None;
            }
            let q_node = module
                .nodes
                .iter()
                .find(|node| node.id == triple[0].nodes[0])?;
            let k_node = module
                .nodes
                .iter()
                .find(|node| node.id == triple[1].nodes[0])?;
            let attention_node = module
                .nodes
                .iter()
                .find(|node| node.id == triple[2].nodes[0])?;
            let (
                Op::RotaryPositionEmbedding(q_rope),
                Op::RotaryPositionEmbedding(k_rope),
                Op::Attention(attention),
            ) = (&q_node.op, &k_node.op, &attention_node.op)
            else {
                return None;
            };
            if !compatible_attention_rope_scaling(
                &q_rope.scaling,
                &k_rope.scaling,
                attention.head_dim,
            ) || q_rope.head_dim != attention.head_dim
                || k_rope.head_dim != attention.head_dim
                || q_rope.num_heads != attention.num_heads
                || k_rope.num_heads != attention.num_kv_heads
                || q_rope.rope_theta != k_rope.rope_theta
                || q_node.inputs.len() != 1
                || k_node.inputs.len() != 1
                || q_node.outputs.len() != 1
                || k_node.outputs.len() != 1
                || attention_node.inputs.len() != 3
                || attention_node.outputs.len() != 1
                || attention_node.inputs[0] != q_node.outputs[0]
                || attention_node.inputs[1] != k_node.outputs[0]
            {
                return None;
            }
            Some((
                q_node.inputs[0],
                k_node.inputs[0],
                attention_node.inputs[2],
                attention_node.outputs[0],
            ))
        });
        if let (Some(triple), Some((q, k, v, output))) = (candidate, topology) {
            merged.push(FusionGroup {
                nodes: triple.iter().map(|group| group.nodes[0]).collect(),
                inputs: vec![q, k, v],
                outputs: vec![output],
                has_matmul: false,
            });
            index += 3;
            continue;
        }
        merged.push(groups[index].clone());
        index += 1;
    }
    merged
}

/// Build tensor → producing node mapping.
fn build_producer_map(module: &IrModule) -> HashMap<TensorId, NodeId> {
    let mut map = HashMap::new();
    for node in &module.nodes {
        for &out in &node.outputs {
            map.insert(out, node.id);
        }
    }
    map
}

/// Build tensor → consuming nodes mapping.
fn build_consumer_map(module: &IrModule) -> HashMap<TensorId, Vec<NodeId>> {
    let mut map: HashMap<TensorId, Vec<NodeId>> = HashMap::new();
    for node in &module.nodes {
        for &inp in &node.inputs {
            map.entry(inp).or_default().push(node.id);
        }
    }
    map
}

/// Check whether `node` can be added to the current fusion group.
fn can_add_to_group(
    node: &Node,
    group: &[NodeId],
    group_set: &HashSet<NodeId>,
    module: &IrModule,
    producer: &HashMap<TensorId, NodeId>,
    consumers: &HashMap<TensorId, Vec<NodeId>>,
) -> bool {
    let mut has_producer_consumer = false;
    let mut shares_external_input = false;

    // Check all inputs of this node.
    for &input in &node.inputs {
        // Producer-consumer: input is produced by a node already in the group.
        if let Some(&prod_id) = producer.get(&input) {
            if group_set.contains(&prod_id) {
                let prod_node = module.nodes.iter().find(|n| n.id == prod_id).unwrap();
                if !can_fuse_edge(&prod_node.op, &node.op) {
                    return false;
                }
                has_producer_consumer = true;
            }
        }

        // Shared external input: the tensor is also read by the existing
        // group but is not produced inside it. Real Q/K/V projections share
        // the preceding RMSNorm output, which is not a module input.
        let produced_inside_group = producer
            .get(&input)
            .is_some_and(|producer_id| group_set.contains(producer_id));
        if !produced_inside_group
            && group.iter().any(|&gid| {
                module
                    .nodes
                    .iter()
                    .find(|n| n.id == gid)
                    .unwrap()
                    .inputs
                    .contains(&input)
            })
        {
            shares_external_input = true;
        }
    }

    // Safety: reject backward edges.
    for &output in &node.outputs {
        if let Some(cs) = consumers.get(&output) {
            if cs.iter().any(|c| group_set.contains(c)) {
                return false;
            }
        }
    }

    // A completed parallel projection group is an executable three-output
    // kernel. Do not absorb a consumer epilogue into that group: the runtime
    // must still dispatch the Q/K/V launch and then schedule the consumer.
    if has_producer_consumer
        && group.len() > 1
        && group.iter().all(|&gid| {
            matches!(
                module.nodes.iter().find(|n| n.id == gid).unwrap().op,
                Op::MatMul(_)
            )
        })
    {
        return false;
    }

    // Must have a producer-consumer link, OR share an external input and
    // support parallel fusion.
    has_producer_consumer || (shares_external_input && can_fuse_parallel(&node.op, group, module))
}

/// Parallel fusion: can this op be fused side-by-side with existing group nodes?
fn can_fuse_parallel(op: &Op, group: &[NodeId], module: &IrModule) -> bool {
    // Phase 1: only MatMul supports parallel fusion (QKV projections).
    if !matches!(op, Op::MatMul(_)) || group.len() >= 3 {
        return false;
    }
    // Parallel projection fusion is only valid while the existing group is
    // entirely MatMul. Once a pointwise epilogue has joined a projection,
    // appending another MatMul creates a mixed group that neither the
    // specialized emitter nor runtime can execute as one launch.
    group.iter().all(|&gid| {
        matches!(
            module.nodes.iter().find(|n| n.id == gid).unwrap().op,
            Op::MatMul(_)
        )
    })
}

/// Fusion rule: can a producer and consumer be fused into the same kernel?
///
/// Gated on what the engine can actually dispatch, not just what the
/// codegen can emit. The emitter emits `smid_fused_<head>` for a
/// multi-node group AND, since the device-resident-activations landing,
/// keeps the per-node `smid_kernel_<id>` for every folded node too (see
/// `emit_and_compile_with_target`). So folding a GPU-dispatched op into
/// a fused group no longer steals its per-node symbol — the engine's
/// per-node `get_func` lookup still resolves, and the fused kernel is
/// an *additional* launch path the engine opt-ins to via
/// `SMID_FUSED_MATMUL`. That decouples "the codegen can fuse" from "the
/// engine GPU-launches the fused kernel", which is what lets these
/// edges flip without a silent GPU→CPU regression.
fn can_fuse_edge(producer: &Op, consumer: &Op) -> bool {
    // (Elementwise → Elementwise): the SmolLM2 MLP `silu(gate) * up`
    // tail. The per-node elementwise kernels stay present (emitter keeps
    // them), so the validated per-node GPU path is the default; the
    // fused `smid_fused_<head>` is an opt-in launch.
    //
    // (MatMul → Elementwise): the gate/up projection matmul feeding its
    // SiLU/GELU epilogue — the load-bearing fusion for the megakernel
    // thesis (matmul output stays in registers for the epilogue, no HBM
    // round-trip). Re-enabled now that the engine GPU-launches the fused
    // matmul+epilogue kernel under `SMID_FUSED_MATMUL=1` (device-resident
    // activations, workstream B, are the prerequisite). With the flag
    // off the per-node matmul + per-node elementwise kernels still run
    // (both symbols are emitted), so the validated baseline is unchanged.
    // (MatMul → BiasAdd): Qwen-family Q/K/V projections. Bias is indexed by
    // output column and can be applied at the matmul's sole global store.
    matches!(
        (producer, consumer),
        (Op::Elementwise(_), Op::Elementwise(_))
    ) || is_executable_matmul_epilogue(producer, consumer)
}

/// Whether the runtime and specialized CUDA emitter can execute this weighted
/// MatMul edge as one fused kernel.
///
/// Binary Add/Mul are executable with the second external activation passed
/// through the fused launch ABI. Learned bias retains its typed resource path
/// and is executable only when its column dimension exactly matches the MatMul
/// output width.
pub fn is_executable_matmul_epilogue(producer: &Op, consumer: &Op) -> bool {
    let Op::MatMul(matmul) = producer else {
        return false;
    };
    if !matmul.b_is_weight {
        return false;
    }
    match consumer {
        Op::Elementwise(_) => true,
        Op::BiasAdd(bias) => bias.dim == matmul.n,
        _ => false,
    }
}

/// Finalize a fusion group: compute external inputs and outputs.
fn finalize_group(
    group_ids: &[NodeId],
    module: &IrModule,
    consumers: &HashMap<TensorId, Vec<NodeId>>,
) -> FusionGroup {
    let group_set: HashSet<NodeId> = group_ids.iter().copied().collect();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut has_matmul = false;

    for &node_id in group_ids {
        let node = module.nodes.iter().find(|n| n.id == node_id).unwrap();

        if matches!(node.op, Op::MatMul(_)) {
            has_matmul = true;
        }

        // Inputs that come from outside the group.
        for &inp in &node.inputs {
            if module.inputs.contains(&inp) {
                if !inputs.contains(&inp) {
                    inputs.push(inp);
                }
                continue;
            }
            let from_group = module
                .nodes
                .iter()
                .any(|n| n.outputs.contains(&inp) && group_set.contains(&n.id));
            if !from_group && !inputs.contains(&inp) {
                inputs.push(inp);
            }
        }

        // Outputs consumed outside the group or by the module itself.
        for &out in &node.outputs {
            let consumed_outside = consumers
                .get(&out)
                .map(|cs| cs.iter().any(|c| !group_set.contains(c)))
                .unwrap_or(false);
            let is_module_output = module.outputs.contains(&out);
            if (consumed_outside || is_module_output) && !outputs.contains(&out) {
                outputs.push(out);
            }
        }
    }

    FusionGroup {
        nodes: group_ids.to_vec(),
        inputs,
        outputs,
        has_matmul,
    }
}

/// Runtime batch-size guard for megakernel fusion.
///
/// Megakernel fusion is validated for batch=1 latency.  For throughput-
/// oriented serving (batch ≥ 8), fusion is bounded by cuBLAS GEMM efficiency
/// and grid-sync overhead; the scheduler should reject megakernel plans
/// that lose to multi-kernel cuBLAS paths at the target batch size.
///
/// Phase 2: elementwise-only fusion is always allowed.  MatMul-containing
/// fusion is rejected when batch_size ≥ 8.
pub fn group_fits_batch_size(group: &FusionGroup, batch_size: u32) -> bool {
    if batch_size < 8 {
        return true;
    }
    // For batch ≥ 8, only allow elementwise-only groups.
    // MatMul fusion loses to cuBLAS at higher batch sizes.
    !group.has_matmul
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::{
        ir::{IrModule, Node, NodeId, TensorId},
        ops::{
            Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, LinearRopeScaling, MatMul,
            Norm, Op, RopeScaling, RotaryPositionEmbedding,
        },
    };

    fn matmul_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 32,
                n: 64,
                k: 128,
                a_dtype: DType::F16,
                b_dtype: DType::F16,
                c_dtype: DType::F16,
                b_is_weight: true,
                weight_name: None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn silu_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Silu,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn gelu_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Gelu,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    #[test]
    fn standard_qk_rope_and_attention_fuse() {
        let rope = |id, input, output, heads| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads,
                head_dim: 8,
                rope_theta: 10_000.0,
                max_position_embeddings: 4096,
                scaling: RopeScaling::None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            nodes: vec![
                rope(0, 0, 3, 4),
                rope(1, 1, 4, 2),
                Node {
                    id: NodeId(2),
                    op: Op::Attention(Attention {
                        num_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 8,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: 8.0f32.sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(3), TensorId(4), TensorId(2)],
                    outputs: vec![TensorId(5)],
                },
            ],
            inputs: vec![TensorId(0), TensorId(1), TensorId(2)],
            outputs: vec![TensorId(5)],
        };

        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(
            groups[0].inputs,
            vec![TensorId(0), TensorId(1), TensorId(2)]
        );
        assert_eq!(groups[0].outputs, vec![TensorId(5)]);
    }

    fn decode_qkv_rope_module(scaling: RopeScaling) -> IrModule {
        let projection = |id: u32, output: u32, n: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n,
                k: 16,
                a_dtype: DType::F32,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(output)],
        };
        let rope = |id, input, output, heads| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads,
                head_dim: 8,
                rope_theta: 10_000.0,
                max_position_embeddings: 4096,
                scaling: scaling.clone(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        IrModule {
            nodes: vec![
                projection(0, 1, 32, "WQ"),
                projection(1, 2, 16, "WK"),
                projection(2, 3, 16, "WV"),
                rope(3, 1, 4, 4),
                rope(4, 2, 5, 2),
                Node {
                    id: NodeId(5),
                    op: Op::Attention(Attention {
                        num_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 8,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: 8.0f32.sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(4), TensorId(5), TensorId(3)],
                    outputs: vec![TensorId(6)],
                },
            ],
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(6)],
        }
    }

    #[test]
    fn decode_qkv_standard_rope_attention_fuses_end_to_end() {
        let module = decode_qkv_rope_module(RopeScaling::None);
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes, (0..6).map(NodeId).collect::<Vec<_>>());
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(groups[0].outputs, vec![TensorId(6)]);
        let ids = decode_qkv_rope_attention_ids(&module, &groups[0]).unwrap();
        assert_eq!(ids.projections, [NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(ids.ropes, [NodeId(3), NodeId(4)]);
        assert_eq!(ids.attention, NodeId(5));
        assert!(ids.biases.is_none());
    }

    #[test]
    fn scaled_rope_decode_requires_matching_valid_qk_schedules() {
        let module = decode_qkv_rope_module(RopeScaling::Linear(smid_ir::ops::LinearRopeScaling {
            factor: 2.0,
        }));
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert!(decode_qkv_rope_attention_ids(&module, &groups[0]).is_some());

        let module = decode_qkv_rope_module(RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
            factors: vec![1.0, 1.5, 4.0, 8.0],
        }));
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert!(decode_qkv_rope_attention_ids(&module, &groups[0]).is_some());

        let mut invalid = module.clone();
        let Op::RotaryPositionEmbedding(k_rope) = &mut invalid.nodes[4].op else {
            unreachable!()
        };
        k_rope.scaling = RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
            factors: vec![1.0, 1.5, 4.0],
        });
        assert!(fuse_module(&invalid)
            .iter()
            .all(|group| decode_qkv_rope_attention_ids(&invalid, group).is_none()));

        let mut mismatched = module.clone();
        let Op::RotaryPositionEmbedding(k_rope) = &mut mismatched.nodes[4].op else {
            unreachable!()
        };
        let RopeScaling::Llama3(k_scaling) = &mut k_rope.scaling else {
            unreachable!()
        };
        k_scaling.factors[2] = 2.0;
        assert!(fuse_module(&mismatched)
            .iter()
            .all(|group| decode_qkv_rope_attention_ids(&mismatched, group).is_none()));
    }

    #[test]
    fn qwen3_qk_norm_decode_topology_fuses_end_to_end() {
        let projection = |id: u32, output: u32, n: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n,
                k: 64,
                a_dtype: DType::F32,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(output)],
        };
        let norm = |id, input, output, name: &str| Node {
            id: NodeId(id),
            op: Op::Norm(Norm {
                normalized_shape: vec![32],
                has_gamma: true,
                has_beta: false,
                gamma_name: Some(name.into()),
                epsilon: 1e-6,
                gamma_offset: 0.0,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let rope = |id, input, output, heads| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads,
                head_dim: 32,
                rope_theta: 10_000.0,
                max_position_embeddings: 4096,
                scaling: RopeScaling::None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            nodes: vec![
                projection(0, 1, 128, "WQ"),
                projection(1, 2, 64, "WK"),
                projection(2, 3, 64, "WV"),
                norm(3, 1, 4, "QNorm"),
                norm(4, 2, 5, "KNorm"),
                rope(5, 4, 6, 4),
                rope(6, 5, 7, 2),
                Node {
                    id: NodeId(7),
                    op: Op::Attention(Attention {
                        num_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 32,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: 32.0f32.sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(6), TensorId(7), TensorId(3)],
                    outputs: vec![TensorId(8)],
                },
            ],
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(8)],
        };

        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes, (0..8).map(NodeId).collect::<Vec<_>>());
        let ids = decode_qkv_rope_attention_ids(&module, &groups[0]).unwrap();
        assert_eq!(ids.qk_norms, Some([NodeId(3), NodeId(4)]));
        assert_eq!(ids.ropes, [NodeId(5), NodeId(6)]);
        assert_eq!(ids.attention, NodeId(7));

        let mut gemma3_full_attention = module.clone();
        for rope_id in [NodeId(5), NodeId(6)] {
            let Op::RotaryPositionEmbedding(rope) = &mut gemma3_full_attention
                .nodes
                .iter_mut()
                .find(|node| node.id == rope_id)
                .unwrap()
                .op
            else {
                unreachable!()
            };
            rope.scaling = RopeScaling::Linear(LinearRopeScaling { factor: 8.0 });
        }
        let groups = fuse_module(&gemma3_full_attention);
        assert_eq!(groups.len(), 1);
        assert!(
            decode_qkv_rope_attention_ids(&gemma3_full_attention, &groups[0]).is_some(),
            "matching Gemma 3 linear RoPE must retain the full decode boundary"
        );
        let Op::RotaryPositionEmbedding(k_rope) = &mut gemma3_full_attention.nodes[6].op else {
            unreachable!()
        };
        k_rope.scaling = RopeScaling::Linear(LinearRopeScaling { factor: 4.0 });
        assert!(fuse_module(&gemma3_full_attention)
            .iter()
            .all(|group| decode_qkv_rope_attention_ids(&gemma3_full_attention, group).is_none()));

        let mut invalid = module.clone();
        let Op::Norm(q_norm) = &mut invalid.nodes[3].op else {
            unreachable!()
        };
        q_norm.gamma_offset = 1.0;
        assert!(fuse_module(&invalid)
            .iter()
            .all(|group| decode_qkv_rope_attention_ids(&invalid, group).is_none()));
    }

    fn bias_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::BiasAdd(BiasAdd {
                dim: 64,
                bias_name: "q_proj.bias".into(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn add_node(id: u32, lhs: u32, rhs: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Add,
            }),
            inputs: vec![TensorId(lhs), TensorId(rhs)],
            outputs: vec![TensorId(output)],
        }
    }

    fn mul_node(id: u32, lhs: u32, rhs: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Mul,
            }),
            inputs: vec![TensorId(lhs), TensorId(rhs)],
            outputs: vec![TensorId(output)],
        }
    }

    #[test]
    fn elementwise_chain_fuses() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![silu_node(0, 0, 1), gelu_node(1, 1, 2), silu_node(2, 2, 3)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 3);
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(groups[0].outputs, vec![TensorId(3)]);
        assert!(!groups[0].has_matmul);
    }

    #[test]
    fn matmul_elementwise_fuses() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 2);
        assert!(groups[0].has_matmul);
    }

    #[test]
    fn scheduled_gated_mlp_fuses_gate_activation_before_independent_up_projection() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(4)],
            nodes: vec![
                matmul_node(0, 0, 1),
                silu_node(1, 1, 2),
                matmul_node(2, 0, 3),
                Node {
                    id: NodeId(3),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Mul,
                    }),
                    inputs: vec![TensorId(2), TensorId(3)],
                    outputs: vec![TensorId(4)],
                },
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1)]);
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(groups[0].outputs, vec![TensorId(2)]);
        assert!(groups[0].has_matmul);
        assert_eq!(groups[1].nodes, vec![NodeId(2), NodeId(3)]);
        assert_eq!(groups[1].inputs, vec![TensorId(0), TensorId(2)]);
        assert_eq!(groups[1].outputs, vec![TensorId(4)]);
        assert!(groups[1].has_matmul);
    }

    #[test]
    fn matmul_bias_fuses() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), bias_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1)]);
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(groups[0].outputs, vec![TensorId(2)]);
        assert!(groups[0].has_matmul);
    }

    #[test]
    fn matmul_binary_add_fuses_with_external_epilogue_operand() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(2)],
            outputs: vec![TensorId(3)],
            nodes: vec![matmul_node(0, 0, 1), add_node(1, 1, 2, 3)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1)]);
        assert_eq!(groups[0].inputs, vec![TensorId(0), TensorId(2)]);
        assert_eq!(groups[0].outputs, vec![TensorId(3)]);
        assert!(groups[0].has_matmul);
    }

    #[test]
    fn matmul_binary_mul_fuses_with_external_epilogue_operand() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(2)],
            outputs: vec![TensorId(3)],
            nodes: vec![matmul_node(0, 0, 1), mul_node(1, 2, 1, 3)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1)]);
        assert_eq!(groups[0].inputs, vec![TensorId(0), TensorId(2)]);
        assert_eq!(groups[0].outputs, vec![TensorId(3)]);
        assert!(groups[0].has_matmul);
    }

    #[test]
    fn matmul_mismatched_bias_stays_separate() {
        let mut bias = bias_node(1, 1, 2);
        let Op::BiasAdd(bias_add) = &mut bias.op else {
            unreachable!()
        };
        bias_add.dim = 32;
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), bias],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn unrelated_nodes_stay_separate() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2), TensorId(3)],
            nodes: vec![silu_node(0, 0, 2), gelu_node(1, 1, 3)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn qkv_matmuls_fuse() {
        // Shared input 0 -> three matmuls -> outputs 1, 2, 3
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1), TensorId(2), TensorId(3)],
            nodes: vec![
                matmul_node(0, 0, 1),
                matmul_node(1, 0, 2),
                matmul_node(2, 0, 3),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 3);
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(
            groups[0].outputs,
            vec![TensorId(1), TensorId(2), TensorId(3)]
        );
    }

    #[test]
    fn learned_bias_qkv_groups_coalesce() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2), TensorId(4), TensorId(6)],
            nodes: vec![
                matmul_node(0, 0, 1),
                bias_node(1, 1, 2),
                matmul_node(2, 0, 3),
                bias_node(3, 3, 4),
                matmul_node(4, 0, 5),
                bias_node(5, 5, 6),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(
            groups[0].nodes,
            vec![
                NodeId(0),
                NodeId(1),
                NodeId(2),
                NodeId(3),
                NodeId(4),
                NodeId(5)
            ]
        );
        assert_eq!(groups[0].inputs, vec![TensorId(0)]);
        assert_eq!(
            groups[0].outputs,
            vec![TensorId(2), TensorId(4), TensorId(6)]
        );
    }

    #[test]
    fn qkv_matmuls_fuse_when_shared_input_is_an_intermediate() {
        // Real decoder blocks project Q/K/V from the preceding norm output,
        // not directly from a module input.
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2), TensorId(3), TensorId(4)],
            nodes: vec![
                silu_node(0, 0, 1),
                matmul_node(1, 1, 2),
                matmul_node(2, 1, 3),
                matmul_node(3, 1, 4),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].nodes, vec![NodeId(0)]);
        assert_eq!(groups[1].nodes, vec![NodeId(1), NodeId(2), NodeId(3)]);
        assert_eq!(groups[1].inputs, vec![TensorId(1)]);
        assert_eq!(
            groups[1].outputs,
            vec![TensorId(2), TensorId(3), TensorId(4)]
        );
    }

    #[test]
    fn qkv_group_does_not_absorb_a_projection_consumer() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2), TensorId(3), TensorId(4)],
            nodes: vec![
                matmul_node(0, 0, 1),
                matmul_node(1, 0, 2),
                matmul_node(2, 0, 3),
                silu_node(3, 1, 4),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(groups[1].nodes, vec![NodeId(3)]);
    }

    #[test]
    fn parallel_matmul_group_is_capped_at_three_outputs() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1), TensorId(2), TensorId(3), TensorId(4)],
            nodes: vec![
                matmul_node(0, 0, 1),
                matmul_node(1, 0, 2),
                matmul_node(2, 0, 3),
                matmul_node(3, 0, 4),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].nodes, vec![NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(groups[1].nodes, vec![NodeId(3)]);
    }

    #[test]
    fn elementwise_group_fits_any_batch() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![silu_node(0, 0, 1), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        assert!(group_fits_batch_size(&groups[0], 1));
        assert!(group_fits_batch_size(&groups[0], 8));
        assert!(group_fits_batch_size(&groups[0], 64));
    }

    #[test]
    fn matmul_group_rejected_at_high_batch() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        assert!(group_fits_batch_size(&groups[0], 1));
        assert!(group_fits_batch_size(&groups[0], 7));
        assert!(!group_fits_batch_size(&groups[0], 8));
        assert!(!group_fits_batch_size(&groups[0], 16));
    }
}
