//! Fused CUDA kernel emission for megakernel groups.
//!
//! Phase 1 supports four fusion patterns:
//! - Elementwise chains (1D thread topology).
//! - MatMul → Elementwise (2D thread topology, unary or binary epilogue).
//! - MatMul → BiasAdd (2D thread topology, learned-bias epilogue).
//! - Multiple MatMul with shared input (QKV, 2D thread topology).

use std::collections::HashMap;

use smid_ir::{
    ir::{Node, NodeId, TensorId},
    ops::{BiasAdd, DType, ElementwiseExpr, MatMul, Op},
};

use crate::{
    emitter::WeightMap,
    fusion::{compatible_attention_rope_scaling, decode_qkv_rope_attention_ids, FusionGroup},
    kernels::{
        bf16_wmma_warps_per_block, BF16_GEMM_K_TILE, BF16_GEMM_OUTPUT_TILE, BF16_GEMM_THREADS_AXIS,
        BF16_GEMV_K_TILE, BF16_GEMV_WARPS_PER_BLOCK,
    },
};

/// Emit a single fused CUDA kernel for a fusion group.
pub fn emit_fused_kernel(group: &FusionGroup, nodes: &[Node], weights: &WeightMap) -> String {
    if let Some(kernel) = emit_decode_qkv_rope_attention(group, nodes) {
        return kernel;
    }
    if let Some(kernel) = emit_standard_rope_attention(group, nodes) {
        return kernel;
    }
    // Runtime bf16 projections keep weights in typed device buffers rather
    // than constant-folding them. Emit a matching fused ABI and, when the
    // projection is tile-aligned, preserve the production WMMA path with the
    // unary epilogue applied directly to accumulator fragments.
    if weights.is_empty() {
        if let Some(kernel) = emit_bf16_parallel_matmuls(group, nodes) {
            return kernel;
        }
        if let Some(kernel) = emit_bf16_matmul_bias(group, nodes) {
            return kernel;
        }
        if let Some(kernel) = emit_bf16_matmul_epilogue(group, nodes) {
            return kernel;
        }
    }

    let mut out = String::new();

    // Emit __constant__ arrays for constant-folded weights.
    for &node_id in &group.nodes {
        if let Some(node) = nodes.iter().find(|n| n.id == node_id) {
            if let Op::MatMul(m) = &node.op {
                if m.b_is_weight {
                    if let Some(data) = weights.get(&node_id.0) {
                        let name = format!("smid_kernel_{}_b_weight", node_id.0);
                        let mut init = String::new();
                        for (i, v) in data.iter().enumerate() {
                            if i > 0 {
                                init.push_str(", ");
                            }
                            if i % 8 == 0 {
                                init.push('\n');
                            }
                            init.push_str(&format!("{:.6e}f", v));
                        }
                        out.push_str(&format!(
                            "__constant__ float {}[{}] = {{{}}};
",
                            name,
                            data.len(),
                            init
                        ));
                    }
                }
            }
        }
    }

    // Determine topology and bounds strategy.
    let matmul_nodes: Vec<&Node> = group
        .nodes
        .iter()
        .filter_map(|&nid| {
            nodes
                .iter()
                .find(|n| n.id == nid)
                .filter(|n| matches!(n.op, Op::MatMul(_)))
        })
        .collect();
    let matmul_count = matmul_nodes.len();
    let has_pointwise_epilogue = group.nodes.iter().any(|&nid| {
        nodes
            .iter()
            .any(|n| n.id == nid && matches!(n.op, Op::Elementwise(_) | Op::BiasAdd(_)))
    });
    let wrap_whole_body = matmul_count == 0 || (matmul_count == 1 && has_pointwise_epilogue);

    // Build argument lists and variable maps.
    let mut args: Vec<String> = Vec::new();
    let mut input_map: HashMap<TensorId, String> = HashMap::new();
    let mut output_map: HashMap<TensorId, String> = HashMap::new();
    let mut weight_ptrs: HashMap<NodeId, String> = HashMap::new();
    let mut bias_ptrs: HashMap<NodeId, String> = HashMap::new();

    for (i, inp) in group.inputs.iter().enumerate() {
        let name = format!("input_{}", i);
        args.push(format!("const float* {}", name));
        input_map.insert(*inp, name);
    }

    for (i, out) in group.outputs.iter().enumerate() {
        let name = format!("output_{}", i);
        args.push(format!("float* {}", name));
        output_map.insert(*out, name);
    }

    for &node_id in &group.nodes {
        if let Some(node) = nodes.iter().find(|n| n.id == node_id) {
            match &node.op {
                Op::MatMul(m) if m.b_is_weight && !weights.contains_key(&node_id.0) => {
                    let name = format!("weight_{}", node_id.0);
                    args.push(format!("const float* {}", name));
                    weight_ptrs.insert(node_id, name);
                }
                Op::BiasAdd(_) => {
                    let name = format!("bias_{}", node_id.0);
                    args.push(format!("const float* {}", name));
                    bias_ptrs.insert(node_id, name);
                }
                _ => {}
            }
        }
    }

    let mut n_names: HashMap<NodeId, String> = HashMap::new();
    if matmul_count > 0 {
        args.push("uint32_t m".to_string());
        args.push("uint32_t k".to_string());
        for node in &matmul_nodes {
            let n_name = if matmul_count == 1 {
                "n".to_string()
            } else {
                format!("n_{}", node.id.0)
            };
            args.push(format!("uint32_t {}", n_name));
            n_names.insert(node.id, n_name);
        }
    } else {
        args.push("uint32_t n".to_string());
    }

    let kernel_name = format!("smid_fused_{}", group.nodes[0].0);
    out.push_str(&format!(
        "__global__ void {}({}) {{\n",
        kernel_name,
        args.join(", ")
    ));

    // Thread indexing.
    if matmul_count > 0 {
        out.push_str("    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;\n");
        out.push_str("    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n");
    } else {
        out.push_str("    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n");
    }

    if wrap_whole_body {
        if matmul_count > 0 {
            out.push_str("    if (row < m && col < n) {\n");
        } else {
            out.push_str("    if (i < n) {\n");
        }
    }

    let mut intermediate_vars: HashMap<TensorId, String> = HashMap::new();

    for &node_id in &group.nodes {
        let node = nodes.iter().find(|n| n.id == node_id).unwrap();
        let index_expr = if matmul_count > 0 {
            "row * n + col"
        } else {
            "i"
        };
        let inline = emit_fused_op_inline(
            node,
            &input_map,
            &output_map,
            &intermediate_vars,
            &weight_ptrs,
            &bias_ptrs,
            &n_names,
            !wrap_whole_body,
            index_expr,
        );
        out.push_str(&inline);
        out.push('\n');

        for &out_tensor in &node.outputs {
            intermediate_vars.insert(out_tensor, format!("reg_{}", out_tensor.0));
        }
    }

    if wrap_whole_body {
        out.push_str("    }\n");
    }

    out.push_str("}\n");
    out
}

/// Emit the two established fused boundaries nested inside a recognized
/// projection-to-attention decode group.
///
/// The full group remains one fusion-planner unit and keeps
/// `smid_fused_<head>` as its opt-in one-launch implementation. These
/// companions give the runtime a faithful two-launch baseline:
///
/// 1. `smid_fused_<head>_qkv_{gemv,exact}` projects Q/K/V.
/// 2. `smid_fused_<head>_rope_attention` rotates Q/K, appends K/V, and
///    computes attention.
///
/// Keeping both paths in the same generated module makes paired megakernel
/// experiments differ only in the boundary between those kernels.
pub fn emit_decode_qkv_rope_attention_fallbacks(
    group: &FusionGroup,
    nodes: &[Node],
) -> Option<String> {
    let module = smid_ir::ir::IrModule {
        inputs: group.inputs.clone(),
        outputs: group.outputs.clone(),
        nodes: nodes.to_vec(),
    };
    let ids = decode_qkv_rope_attention_ids(&module, group)?;
    let head = ids.projections[0].0;
    let projection_nodes = if ids.biases.is_some() {
        group.nodes[..6].to_vec()
    } else {
        group.nodes[..3].to_vec()
    };
    let projection_outputs = if let Some(biases) = ids.biases {
        biases
            .iter()
            .map(|id| {
                nodes
                    .iter()
                    .find(|node| node.id == *id)?
                    .outputs
                    .first()
                    .copied()
            })
            .collect::<Option<Vec<_>>>()?
    } else {
        ids.projections
            .iter()
            .map(|id| {
                nodes
                    .iter()
                    .find(|node| node.id == *id)?
                    .outputs
                    .first()
                    .copied()
            })
            .collect::<Option<Vec<_>>>()?
    };
    let projection_group = FusionGroup {
        nodes: projection_nodes,
        inputs: group.inputs.clone(),
        outputs: projection_outputs.clone(),
        has_matmul: true,
    };
    let rope_inputs = if let Some(norm_ids) = ids.qk_norms {
        let q_norm_output = nodes
            .iter()
            .find(|node| node.id == norm_ids[0])?
            .outputs
            .first()
            .copied()?;
        let k_norm_output = nodes
            .iter()
            .find(|node| node.id == norm_ids[1])?
            .outputs
            .first()
            .copied()?;
        vec![q_norm_output, k_norm_output, projection_outputs[2]]
    } else {
        projection_outputs
    };
    let rope_attention_group = FusionGroup {
        nodes: vec![ids.ropes[0], ids.ropes[1], ids.attention],
        inputs: rope_inputs,
        outputs: group.outputs.clone(),
        has_matmul: false,
    };
    let qkv = emit_bf16_parallel_matmuls_named(
        &projection_group,
        nodes,
        &format!("smid_fused_{head}_qkv"),
    )?;
    let rope_attention = emit_standard_rope_attention_named(
        &rope_attention_group,
        nodes,
        &format!("smid_fused_{head}_rope_attention"),
    )?;
    Some(format!("{qkv}{rope_attention}"))
}

fn emit_decode_qkv_rope_attention(group: &FusionGroup, nodes: &[Node]) -> Option<String> {
    let module = smid_ir::ir::IrModule {
        inputs: group.inputs.clone(),
        outputs: group.outputs.clone(),
        nodes: nodes.to_vec(),
    };
    let ids = decode_qkv_rope_attention_ids(&module, group)?;
    let projection = |id| {
        let node = nodes.iter().find(|node| node.id == id)?;
        let Op::MatMul(matmul) = &node.op else {
            return None;
        };
        Some(matmul)
    };
    let q = projection(ids.projections[0])?;
    let k = projection(ids.projections[1])?;
    let v = projection(ids.projections[2])?;
    let q_rope_node = nodes.iter().find(|node| node.id == ids.ropes[0])?;
    let attention_node = nodes.iter().find(|node| node.id == ids.attention)?;
    let (Op::RotaryPositionEmbedding(q_rope), Op::Attention(attention)) =
        (&q_rope_node.op, &attention_node.op)
    else {
        return None;
    };
    let qk_norms = if let Some(norm_ids) = ids.qk_norms {
        let q_node = nodes.iter().find(|node| node.id == norm_ids[0])?;
        let k_node = nodes.iter().find(|node| node.id == norm_ids[1])?;
        let (Op::Norm(q_norm), Op::Norm(k_norm)) = (&q_node.op, &k_node.op) else {
            return None;
        };
        Some((q_norm, k_norm))
    } else {
        None
    };
    Some(crate::kernels::emit_decode_qkv_rope_attention_kernel(
        q,
        k,
        v,
        q_rope,
        attention,
        ids.biases.is_some(),
        qk_norms,
        &format!("smid_fused_{}", ids.projections[0].0),
    ))
}

fn emit_standard_rope_attention(group: &FusionGroup, nodes: &[Node]) -> Option<String> {
    let q_node = nodes.iter().find(|node| node.id == group.nodes[0])?;
    emit_standard_rope_attention_named(group, nodes, &format!("smid_fused_{}", q_node.id.0))
}

fn emit_standard_rope_attention_named(
    group: &FusionGroup,
    nodes: &[Node],
    kernel_name: &str,
) -> Option<String> {
    if group.nodes.len() != 3 || group.inputs.len() != 3 || group.outputs.len() != 1 {
        return None;
    }
    let q_node = nodes.iter().find(|node| node.id == group.nodes[0])?;
    let k_node = nodes.iter().find(|node| node.id == group.nodes[1])?;
    let attention_node = nodes.iter().find(|node| node.id == group.nodes[2])?;
    let (
        Op::RotaryPositionEmbedding(q_rope),
        Op::RotaryPositionEmbedding(k_rope),
        Op::Attention(attention),
    ) = (&q_node.op, &k_node.op, &attention_node.op)
    else {
        return None;
    };
    if !compatible_attention_rope_scaling(&q_rope.scaling, &k_rope.scaling, attention.head_dim)
        || q_rope.head_dim != attention.head_dim
        || k_rope.head_dim != attention.head_dim
        || q_rope.num_heads != attention.num_heads
        || k_rope.num_heads != attention.num_kv_heads
        || q_rope.rope_theta != k_rope.rope_theta
        || q_node.outputs.len() != 1
        || k_node.outputs.len() != 1
        || q_node.inputs.as_slice() != [group.inputs[0]]
        || k_node.inputs.as_slice() != [group.inputs[1]]
        || attention_node.inputs.as_slice()
            != [q_node.outputs[0], k_node.outputs[0], group.inputs[2]]
        || attention_node.outputs.as_slice() != group.outputs.as_slice()
    {
        return None;
    }
    Some(crate::kernels::emit_standard_rope_attention_kernel(
        q_rope,
        attention,
        kernel_name,
    ))
}

/// Exact BF16-weight fusion for three projections sharing one activation.
///
/// Q/K/V widths are treated as one logical concatenated output axis while
/// retaining separate weight and output pointers. Decode assigns one warp to
/// each logical output column and shares the F32 activation tile across eight
/// warps. Prefill computes a 32×32 tile over that same concatenated axis, so a
/// tile may cross a Q/K/V boundary without materialising a concatenated tensor.
fn emit_bf16_parallel_matmuls(group: &FusionGroup, nodes: &[Node]) -> Option<String> {
    let head = group.nodes.first()?;
    emit_bf16_parallel_matmuls_named(group, nodes, &format!("smid_fused_{}", head.0))
}

fn emit_bf16_parallel_matmuls_named(
    group: &FusionGroup,
    nodes: &[Node],
    kernel_name: &str,
) -> Option<String> {
    let biased = group.nodes.len() == 6;
    if (!biased && group.nodes.len() != 3) || group.inputs.len() != 1 || group.outputs.len() != 3 {
        return None;
    }
    let projection_ids = if biased {
        group.nodes.iter().step_by(2).copied().collect::<Vec<_>>()
    } else {
        group.nodes.clone()
    };
    let projections = projection_ids
        .iter()
        .map(|node_id| {
            let node = nodes.iter().find(|node| node.id == *node_id)?;
            let Op::MatMul(matmul) = &node.op else {
                return None;
            };
            Some((node, matmul))
        })
        .collect::<Option<Vec<_>>>()?;
    let biases = if biased {
        group
            .nodes
            .iter()
            .skip(1)
            .step_by(2)
            .map(|node_id| {
                let node = nodes.iter().find(|node| node.id == *node_id)?;
                let Op::BiasAdd(bias) = &node.op else {
                    return None;
                };
                Some((node, bias))
            })
            .collect::<Option<Vec<(&Node, &BiasAdd)>>>()?
    } else {
        Vec::new()
    };
    let first_input = projections[0].0.inputs.first().copied()?;
    let k = projections[0].1.k;
    for (index, (node, matmul)) in projections.iter().enumerate() {
        let output_matches = if biased {
            let (bias_node, bias) = biases[index];
            bias.dim == matmul.n
                && node.outputs.as_slice() == bias_node.inputs.as_slice()
                && bias_node.outputs.as_slice() == [group.outputs[index]]
        } else {
            node.outputs.as_slice() == [group.outputs[index]]
        };
        if !matmul.b_is_weight
            || matmul.a_dtype != DType::F32
            || matmul.b_dtype != DType::Bf16
            || matmul.c_dtype != DType::F32
            || matmul.k != k
            || node.inputs.as_slice() != [first_input]
            || !output_matches
        {
            return None;
        }
    }

    let output_args = projections
        .iter()
        .enumerate()
        .map(|(index, _)| format!(", float* output_{index}"))
        .collect::<String>();
    let weight_args = projections
        .iter()
        .map(|(node, _)| format!(", const __nv_bfloat16* weight_{}", node.id.0))
        .collect::<String>();
    let bias_args = biases
        .iter()
        .map(|(node, _)| format!(", const float* bias_{}", node.id.0))
        .collect::<String>();
    let n_args = projections
        .iter()
        .map(|(node, _)| format!(", uint32_t n_{}", node.id.0))
        .collect::<String>();
    let n_names = projections
        .iter()
        .map(|(node, _)| format!("n_{}", node.id.0))
        .collect::<Vec<_>>();
    let total_n = n_names.join(" + ");

    let select_projection = |suffix: &str, combined_col: &str| {
        let (first_node, _) = projections[0];
        let first_bias = biases.first().map(|(node, _)| node.id.0);
        let bias_init = first_bias
            .map(|id| format!("    const float* bias_ptr{suffix} = bias_{id};\n"))
            .unwrap_or_default();
        let mut source = format!(
            "    uint32_t local_col{suffix} = {combined_col};\n\
    uint32_t local_n{suffix} = {n0};\n\
    const __nv_bfloat16* weight_ptr{suffix} = weight_{first_id};\n\
    float* output_ptr{suffix} = output_0;\n\
{bias_init}",
            n0 = n_names[0],
            first_id = first_node.id.0,
        );
        let mut prefix = n_names[0].clone();
        for (index, (node, _)) in projections.iter().enumerate().skip(1) {
            source.push_str(&format!(
                "    if ({combined_col} >= {prefix}) {{\n\
        local_col{suffix} = {combined_col} - ({prefix});\n\
        local_n{suffix} = {n_name};\n\
        weight_ptr{suffix} = weight_{node_id};\n\
        output_ptr{suffix} = output_{index};\n",
                n_name = n_names[index],
                node_id = node.id.0,
            ));
            if let Some((bias_node, _)) = biases.get(index) {
                source.push_str(&format!(
                    "        bias_ptr{suffix} = bias_{};\n",
                    bias_node.id.0
                ));
            }
            source.push_str("    }\n");
            prefix = format!("{prefix} + {}", n_names[index]);
        }
        source
    };

    let signature = format!(
        "const float* input_0{output_args}{weight_args}{bias_args}, uint32_t m, uint32_t k{n_args}"
    );
    let gemv_value = if biased {
        "acc + bias_ptr[local_col]"
    } else {
        "acc"
    };
    let gemv_select = select_projection("", "combined_col");
    let emit_gemv = |symbol_name: &str, dot_loop: &str| {
        format!(
            "__global__ void {symbol_name}({signature}) {{
    constexpr uint32_t WARPS_PER_BLOCK = {warps_per_block}u;
    constexpr uint32_t K_TILE = {gemv_k_tile}u;
    __shared__ float a_tile[K_TILE];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t combined_col = blockIdx.x * WARPS_PER_BLOCK + warp;
    uint32_t row = blockIdx.y;
    uint32_t total_n = {total_n};
    if (row >= m) return;
    bool active = combined_col < total_n;
{gemv_select}
    float acc = 0.0f;
    for (uint32_t tile_k = 0; tile_k < k; tile_k += K_TILE) {{
        uint32_t activation_k = tile_k + tid;
        a_tile[tid] = activation_k < k
            ? input_0[row * k + activation_k]
            : 0.0f;
        __syncthreads();
        if (active) {{
{dot_loop}
        }}
        __syncthreads();
    }}
    for (int offset = 16; offset > 0; offset >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }}
    if (active && lane == 0) {{
        output_ptr[row * local_n + local_col] = {gemv_value};
    }}
}}\n",
            warps_per_block = BF16_GEMV_WARPS_PER_BLOCK,
            gemv_k_tile = BF16_GEMV_K_TILE,
        )
    };
    let scalar_dot_loop =
        "            for (uint32_t local_k = lane; local_k < K_TILE; local_k += 32u) {
                uint32_t weight_k = tile_k + local_k;
                if (weight_k < k) {
                    float wv = __bfloat162float(weight_ptr[local_col * k + weight_k]);
                    acc = fmaf(a_tile[local_k], wv, acc);
                }
            }";
    let gemv = emit_gemv(&format!("{kernel_name}_gemv"), scalar_dot_loop);
    let packed_gemv = if k % 2 == 0 {
        let packed_dot_loop =
            "            for (uint32_t local_pair = lane; local_pair < K_TILE / 2u;
                 local_pair += 32u) {
                uint32_t local_k = local_pair * 2u;
                uint32_t weight_k = tile_k + local_k;
                if (weight_k + 1u < k) {
                    const __nv_bfloat162 packed_weight =
                        *reinterpret_cast<const __nv_bfloat162*>(
                            &weight_ptr[local_col * k + weight_k]);
                    acc = fmaf(a_tile[local_k], __bfloat162float(packed_weight.x), acc);
                    acc = fmaf(a_tile[local_k + 1u], __bfloat162float(packed_weight.y), acc);
                }
            }";
        emit_gemv(&format!("{kernel_name}_gemv_packed"), packed_dot_loop)
    } else {
        String::new()
    };
    let emit_tiled = |name: &str| {
        let select0 = select_projection("0", "combined_col0");
        let select1 = select_projection("1", "combined_col1");
        let value00 = if biased {
            "acc00 + bias_ptr0[local_col0]"
        } else {
            "acc00"
        };
        let value01 = if biased {
            "acc01 + bias_ptr1[local_col1]"
        } else {
            "acc01"
        };
        let value10 = if biased {
            "acc10 + bias_ptr0[local_col0]"
        } else {
            "acc10"
        };
        let value11 = if biased {
            "acc11 + bias_ptr1[local_col1]"
        } else {
            "acc11"
        };
        format!(
            "__global__ void {name}({signature}) {{
    constexpr uint32_t OUT_TILE = {out_tile}u;
    constexpr uint32_t THREADS = {threads}u;
    constexpr uint32_t K_TILE = {gemm_k_tile}u;
    __shared__ float a_tile[OUT_TILE][K_TILE];
    __shared__ __nv_bfloat16 w_tile[OUT_TILE][K_TILE + 1];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t row0 = blockIdx.y * OUT_TILE + ty;
    uint32_t row1 = row0 + THREADS;
    uint32_t combined_col0 = blockIdx.x * OUT_TILE + tx;
    uint32_t combined_col1 = combined_col0 + THREADS;
    uint32_t total_n = {total_n};
{select0}{select1}
    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    for (uint32_t tile_k = 0; tile_k < k; tile_k += K_TILE) {{
        uint32_t operand_k = tile_k + tx;
        a_tile[ty][tx] = row0 < m && operand_k < k
            ? input_0[row0 * k + operand_k]
            : 0.0f;
        a_tile[ty + THREADS][tx] = row1 < m && operand_k < k
            ? input_0[row1 * k + operand_k]
            : 0.0f;
        uint32_t weight_combined_col0 = blockIdx.x * OUT_TILE + ty;
        uint32_t weight_combined_col1 = weight_combined_col0 + THREADS;
        uint32_t weight_local_col0 = weight_combined_col0;
        uint32_t weight_local_col1 = weight_combined_col1;
        const __nv_bfloat16* weight_load_ptr0 = weight_{first_id};
        const __nv_bfloat16* weight_load_ptr1 = weight_{first_id};
{weight_selection}
        w_tile[ty][tx] = weight_combined_col0 < total_n && operand_k < k
            ? weight_load_ptr0[weight_local_col0 * k + operand_k]
            : __float2bfloat16(0.0f);
        w_tile[ty + THREADS][tx] = weight_combined_col1 < total_n && operand_k < k
            ? weight_load_ptr1[weight_local_col1 * k + operand_k]
            : __float2bfloat16(0.0f);
        __syncthreads();
        #pragma unroll
        for (uint32_t local_k = 0; local_k < K_TILE; ++local_k) {{
            float a0 = a_tile[ty][local_k];
            float a1 = a_tile[ty + THREADS][local_k];
            float w0 = __bfloat162float(w_tile[tx][local_k]);
            float w1 = __bfloat162float(w_tile[tx + THREADS][local_k]);
            acc00 = fmaf(a0, w0, acc00);
            acc01 = fmaf(a0, w1, acc01);
            acc10 = fmaf(a1, w0, acc10);
            acc11 = fmaf(a1, w1, acc11);
        }}
        __syncthreads();
    }}
    if (row0 < m && combined_col0 < total_n)
        output_ptr0[row0 * local_n0 + local_col0] = {value00};
    if (row0 < m && combined_col1 < total_n)
        output_ptr1[row0 * local_n1 + local_col1] = {value01};
    if (row1 < m && combined_col0 < total_n)
        output_ptr0[row1 * local_n0 + local_col0] = {value10};
    if (row1 < m && combined_col1 < total_n)
        output_ptr1[row1 * local_n1 + local_col1] = {value11};
}}\n",
            out_tile = BF16_GEMM_OUTPUT_TILE,
            threads = BF16_GEMM_THREADS_AXIS,
            gemm_k_tile = BF16_GEMM_K_TILE,
            first_id = projections[0].0.id.0,
            weight_selection = emit_parallel_weight_selection(&projections, &n_names),
        )
    };

    let unsuffixed = emit_tiled(kernel_name);
    let exact = emit_tiled(&format!("{kernel_name}_exact"));
    Some(format!("{unsuffixed}{gemv}{packed_gemv}{exact}"))
}

fn emit_parallel_weight_selection(projections: &[(&Node, &MatMul)], n_names: &[String]) -> String {
    let mut source = String::new();
    let mut prefix = n_names[0].clone();
    for (index, (node, _)) in projections.iter().enumerate().skip(1) {
        source.push_str(&format!(
            "        if (weight_combined_col0 >= {prefix}) {{\n\
            weight_local_col0 = weight_combined_col0 - ({prefix});\n\
            weight_load_ptr0 = weight_{node_id};\n\
        }}\n\
        if (weight_combined_col1 >= {prefix}) {{\n\
            weight_local_col1 = weight_combined_col1 - ({prefix});\n\
            weight_load_ptr1 = weight_{node_id};\n\
        }}\n",
            node_id = node.id.0,
        ));
        prefix = format!("{prefix} + {}", n_names[index]);
    }
    source
}

/// Emit exact-quality BF16-weight companions for a fused pointwise epilogue.
///
/// The `_gemv` symbol serves decode-sized M with the same eight-warp,
/// shared-activation dot product as the standalone MatMul. Pair-aligned widths
/// also emit the independently gated `_gemv_packed` companion. The `_exact`
/// symbol serves prefill with the same four-output 32×32 SIMT tile. All keep
/// F32 activations and accumulation; only the final register value is
/// transformed before its sole global store.
fn emit_exact_bf16_fused_companions(
    kernel_name: &str,
    weight_name: &str,
    bias_name: Option<&str>,
    extra_input: bool,
    static_k: u32,
    transform: &dyn Fn(&str, &str, &str) -> String,
) -> String {
    let extra_input_arg = if extra_input {
        ", const float* input_1"
    } else {
        ""
    };
    let bias_arg = bias_name
        .map(|name| format!(", const float* {name}"))
        .unwrap_or_default();
    let gemv_store = transform("acc", "row", "col");
    let store00 = transform("acc00", "row0", "col0");
    let store01 = transform("acc01", "row0", "col1");
    let store10 = transform("acc10", "row1", "col0");
    let store11 = transform("acc11", "row1", "col1");
    let packed_gemv = if static_k % 2 == 0 {
        format!(
            "__global__ void {kernel_name}_gemv_packed(const float* input_0{extra_input_arg}, float* output_0, const __nv_bfloat16* {weight_name}{bias_arg}, uint32_t m, uint32_t k, uint32_t n) {{
    constexpr uint32_t WARPS_PER_BLOCK = {warps_per_block}u;
    constexpr uint32_t K_TILE = {gemv_k_tile}u;
    __shared__ float a_tile[K_TILE];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t col = blockIdx.x * WARPS_PER_BLOCK + warp;
    uint32_t row = blockIdx.y;
    if (row >= m) return;
    bool active = col < n;

    float acc = 0.0f;
    for (uint32_t tile_k = 0; tile_k < k; tile_k += K_TILE) {{
        uint32_t activation_k = tile_k + tid;
        a_tile[tid] = activation_k < k
            ? input_0[row * k + activation_k]
            : 0.0f;
        __syncthreads();
        if (active) {{
            for (uint32_t local_pair = lane; local_pair < K_TILE / 2u;
                 local_pair += 32u) {{
                uint32_t local_k = local_pair * 2u;
                uint32_t weight_k = tile_k + local_k;
                if (weight_k + 1u < k) {{
                    const __nv_bfloat162 packed_weight =
                        *reinterpret_cast<const __nv_bfloat162*>(
                            &{weight_name}[col * k + weight_k]);
                    acc = fmaf(a_tile[local_k], __bfloat162float(packed_weight.x), acc);
                    acc = fmaf(a_tile[local_k + 1u], __bfloat162float(packed_weight.y), acc);
                }}
            }}
        }}
        __syncthreads();
    }}
    for (int offset = 16; offset > 0; offset >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }}
    if (active && lane == 0) {{
        output_0[row * n + col] = {gemv_store};
    }}
}}\n",
            warps_per_block = BF16_GEMV_WARPS_PER_BLOCK,
            gemv_k_tile = BF16_GEMV_K_TILE,
        )
    } else {
        String::new()
    };

    let source = format!(
        "__global__ void {kernel_name}_gemv(const float* input_0{extra_input_arg}, float* output_0, const __nv_bfloat16* {weight_name}{bias_arg}, uint32_t m, uint32_t k, uint32_t n) {{
    constexpr uint32_t WARPS_PER_BLOCK = {warps_per_block}u;
    constexpr uint32_t K_TILE = {gemv_k_tile}u;
    __shared__ float a_tile[K_TILE];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t col = blockIdx.x * WARPS_PER_BLOCK + warp;
    uint32_t row = blockIdx.y;
    if (row >= m) return;
    bool active = col < n;

    float acc = 0.0f;
    for (uint32_t tile_k = 0; tile_k < k; tile_k += K_TILE) {{
        uint32_t activation_k = tile_k + tid;
        a_tile[tid] = activation_k < k
            ? input_0[row * k + activation_k]
            : 0.0f;
        __syncthreads();
        if (active) {{
            for (uint32_t local_k = lane; local_k < K_TILE; local_k += 32u) {{
                uint32_t weight_k = tile_k + local_k;
                if (weight_k < k) {{
                    float wv = __bfloat162float({weight_name}[col * k + weight_k]);
                    acc = fmaf(a_tile[local_k], wv, acc);
                }}
            }}
        }}
        __syncthreads();
    }}
    for (int offset = 16; offset > 0; offset >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }}
    if (active && lane == 0) {{
        output_0[row * n + col] = {gemv_store};
    }}
}}

__global__ void {kernel_name}_exact(const float* input_0{extra_input_arg}, float* output_0, const __nv_bfloat16* {weight_name}{bias_arg}, uint32_t m, uint32_t k, uint32_t n) {{
    constexpr uint32_t OUT_TILE = {out_tile}u;
    constexpr uint32_t THREADS = {threads}u;
    constexpr uint32_t K_TILE = {gemm_k_tile}u;
    __shared__ float a_tile[OUT_TILE][K_TILE];
    __shared__ __nv_bfloat16 w_tile[OUT_TILE][K_TILE + 1];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t row0 = blockIdx.y * OUT_TILE + ty;
    uint32_t row1 = row0 + THREADS;
    uint32_t col0 = blockIdx.x * OUT_TILE + tx;
    uint32_t col1 = col0 + THREADS;
    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;

    for (uint32_t tile_k = 0; tile_k < k; tile_k += K_TILE) {{
        uint32_t operand_k = tile_k + tx;
        a_tile[ty][tx] = row0 < m && operand_k < k
            ? input_0[row0 * k + operand_k]
            : 0.0f;
        a_tile[ty + THREADS][tx] = row1 < m && operand_k < k
            ? input_0[row1 * k + operand_k]
            : 0.0f;
        uint32_t weight_col0 = blockIdx.x * OUT_TILE + ty;
        uint32_t weight_col1 = weight_col0 + THREADS;
        w_tile[ty][tx] = weight_col0 < n && operand_k < k
            ? {weight_name}[weight_col0 * k + operand_k]
            : __float2bfloat16(0.0f);
        w_tile[ty + THREADS][tx] = weight_col1 < n && operand_k < k
            ? {weight_name}[weight_col1 * k + operand_k]
            : __float2bfloat16(0.0f);
        __syncthreads();
        #pragma unroll
        for (uint32_t local_k = 0; local_k < K_TILE; ++local_k) {{
            float a0 = a_tile[ty][local_k];
            float a1 = a_tile[ty + THREADS][local_k];
            float w0 = __bfloat162float(w_tile[tx][local_k]);
            float w1 = __bfloat162float(w_tile[tx + THREADS][local_k]);
            acc00 = fmaf(a0, w0, acc00);
            acc01 = fmaf(a0, w1, acc01);
            acc10 = fmaf(a1, w0, acc10);
            acc11 = fmaf(a1, w1, acc11);
        }}
        __syncthreads();
    }}
    if (row0 < m && col0 < n) output_0[row0 * n + col0] = {store00};
    if (row0 < m && col1 < n) output_0[row0 * n + col1] = {store01};
    if (row1 < m && col0 < n) output_0[row1 * n + col0] = {store10};
    if (row1 < m && col1 < n) output_0[row1 * n + col1] = {store11};
}}\n",
        warps_per_block = BF16_GEMV_WARPS_PER_BLOCK,
        gemv_k_tile = BF16_GEMV_K_TILE,
        out_tile = BF16_GEMM_OUTPUT_TILE,
        threads = BF16_GEMM_THREADS_AXIS,
        gemm_k_tile = BF16_GEMM_K_TILE,
    );
    format!("{source}{packed_gemv}")
}

/// Emit the first half of a deterministic split-K WMMA projection. Each Z
/// block owns one contiguous K partition and writes a disjoint `[split,m,n]`
/// partial tensor. A separate ordered reduction applies the fused epilogue.
fn emit_bf16_wmma_splitk_partial(kernel_name: &str, weight_name: &str, wmma_warps: u32) -> String {
    format!(
        "__global__ void {kernel_name}_splitk(const float* input_0, float* partials, const __nv_bfloat16* {weight_name}, uint32_t m, uint32_t k, uint32_t n, uint32_t split_k) {{
    using namespace nvcuda::wmma;
    constexpr int WARPS_PER_BLOCK = {wmma_warps};
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp;
    uint32_t split = blockIdx.z;
    uint32_t k_tiles = (k + 15u) / 16u;
    uint32_t tiles_per_split = (k_tiles + split_k - 1u) / split_k;
    uint32_t tile_begin = split * tiles_per_split;
    uint32_t tile_end = min(k_tiles, tile_begin + tiles_per_split);
    bool active = tile_m * 16 < (int)m && tile_n * 16 < (int)n;

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.0f);
    __shared__ __nv_bfloat16 a_tile[16 * 16];
    __shared__ float output_tiles[WARPS_PER_BLOCK][16 * 16];

    for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {{
        uint32_t tile_k = tile * 16u;
        for (int idx = threadIdx.x; idx < 16 * 16; idx += blockDim.x) {{
            int row = idx >> 4;
            int col = idx & 15;
            int a_row = tile_m * 16 + row;
            uint32_t a_col = tile_k + (uint32_t)col;
            float value = ((uint32_t)a_row < m && a_col < k)
                ? input_0[a_row * (int)k + (int)a_col]
                : 0.0f;
            a_tile[idx] = __float2bfloat16(value);
        }}
        __syncthreads();
        if (active) {{
            load_matrix_sync(a_frag, a_tile, 16);
            load_matrix_sync(b_frag, {weight_name} + tile_n * 16 * (int)k + (int)tile_k, k);
            mma_sync(acc, a_frag, b_frag, acc);
        }}
        __syncthreads();
    }}
    if (active) {{
        store_matrix_sync(output_tiles[warp], acc, 16, mem_row_major);
        __syncwarp();
        for (int i = 0; i < 8; ++i) {{
            int idx = lane * 8 + i;
            int row = idx >> 4;
            int col = idx & 15;
            int output_row = tile_m * 16 + row;
            int output_col = tile_n * 16 + col;
            if ((uint32_t)output_row < m && (uint32_t)output_col < n) {{
                size_t output_idx = (size_t)output_row * n + (uint32_t)output_col;
                partials[(size_t)split * m * n + output_idx] = output_tiles[warp][idx];
            }}
        }}
    }}
}}\n"
    )
}

/// Reduce split-K partials in a stable split order before applying the logical
/// fused epilogue. This avoids atomic update order changing model outputs.
fn emit_bf16_wmma_splitk_reduction(
    kernel_name: &str,
    arguments: &str,
    output_value: &str,
) -> String {
    format!(
        "__global__ void {kernel_name}_splitk_reduce(const float* partials, {arguments}, uint32_t m, uint32_t n, uint32_t split_k) {{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nelem = m * n;
    if (idx < nelem) {{
        float acc = partials[idx];
        for (uint32_t split = 1; split < split_k; ++split) {{
            acc += partials[(size_t)split * nelem + idx];
        }}
        uint32_t row = idx / n;
        uint32_t col = idx % n;
        (void)row;
        (void)col;
        output_0[idx] = {output_value};
    }}
}}\n"
    )
}

/// Specialized `(f32 activation × bf16 weight) -> learned bias` fusion.
///
/// The WMMA accumulator layout is opaque, so the aligned path stages the tile
/// in shared memory and adds the column bias during the already-masked logical
/// store. That keeps one output allocation and one global write while avoiding
/// a standalone BiasAdd launch.
fn emit_bf16_matmul_bias(group: &FusionGroup, nodes: &[Node]) -> Option<String> {
    if group.nodes.len() != 2 || group.inputs.len() != 1 || group.outputs.len() != 1 {
        return None;
    }
    let head = nodes.iter().find(|node| node.id == group.nodes[0])?;
    let tail = nodes.iter().find(|node| node.id == group.nodes[1])?;
    let matmul = match (&head.op, &tail.op) {
        (Op::MatMul(matmul), Op::BiasAdd(bias))
            if matmul.b_is_weight
                && matmul.a_dtype == DType::F32
                && matmul.b_dtype == DType::Bf16
                && matmul.c_dtype == DType::F32
                && bias.dim == matmul.n =>
        {
            matmul
        }
        _ => return None,
    };
    let kernel_name = format!("smid_fused_{}", head.id.0);
    let weight_name = format!("weight_{}", head.id.0);
    let bias_name = format!("bias_{}", tail.id.0);

    let exact = emit_exact_bf16_fused_companions(
        &kernel_name,
        &weight_name,
        Some(&bias_name),
        false,
        matmul.k,
        &|value, _, col| format!("{value} + {bias_name}[{col}]"),
    );
    if matmul.n % 16 == 0 && matmul.k % 16 == 0 {
        let wmma_warps = bf16_wmma_warps_per_block();
        let splitk = emit_bf16_wmma_splitk_partial(&kernel_name, &weight_name, wmma_warps);
        let splitk_reduce = emit_bf16_wmma_splitk_reduction(
            &kernel_name,
            &format!("float* output_0, const float* {bias_name}"),
            &format!("acc + {bias_name}[col]"),
        );
        let wmma = format!(
            "__global__ void {kernel_name}(const float* input_0, float* output_0, const __nv_bfloat16* {weight_name}, const float* {bias_name}, uint32_t m, uint32_t k, uint32_t n) {{
    using namespace nvcuda::wmma;
    constexpr int WARPS_PER_BLOCK = {wmma_warps};
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp;
    bool active = tile_m * 16 < (int)m && tile_n * 16 < (int)n;

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.0f);
    __shared__ __nv_bfloat16 a_tile[16 * 16];
    __shared__ float output_tiles[WARPS_PER_BLOCK][16 * 16];

    for (uint32_t tile_k = 0; tile_k < k; tile_k += 16) {{
        for (int idx = threadIdx.x; idx < 16 * 16; idx += blockDim.x) {{
            int row = idx >> 4;
            int col = idx & 15;
            int a_row = tile_m * 16 + row;
            int a_col = (int)tile_k + col;
            float value = ((uint32_t)a_row < m && (uint32_t)a_col < k)
                ? input_0[a_row * (int)k + a_col]
                : 0.0f;
            a_tile[idx] = __float2bfloat16(value);
        }}
        __syncthreads();
        if (active) {{
            load_matrix_sync(a_frag, a_tile, 16);
            load_matrix_sync(b_frag, {weight_name} + tile_n * 16 * (int)k + (int)tile_k, k);
            mma_sync(acc, a_frag, b_frag, acc);
        }}
        __syncthreads();
    }}
    if (active) {{
        store_matrix_sync(output_tiles[warp], acc, 16, mem_row_major);
        __syncwarp();
        for (int i = 0; i < 8; ++i) {{
            int idx = lane * 8 + i;
            int row = idx >> 4;
            int col = idx & 15;
            int output_row = tile_m * 16 + row;
            int output_col = tile_n * 16 + col;
            if ((uint32_t)output_row < m && (uint32_t)output_col < n) {{
                output_0[output_row * (int)n + output_col] =
                    output_tiles[warp][idx] + {bias_name}[output_col];
            }}
        }}
    }}
}}\n"
        );
        return Some(format!("{wmma}{splitk}{splitk_reduce}{exact}"));
    }

    let scalar = format!(
        "__global__ void {kernel_name}(const float* input_0, float* output_0, const __nv_bfloat16* {weight_name}, const float* {bias_name}, uint32_t m, uint32_t k, uint32_t n) {{
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {{
        float acc = 0.0f;
        for (uint32_t kk = 0; kk < k; ++kk) {{
            acc = fmaf(input_0[row * k + kk], __bfloat162float({weight_name}[col * k + kk]), acc);
        }}
        output_0[row * n + col] = acc + {bias_name}[col];
    }}
}}\n"
    );
    Some(format!("{scalar}{exact}"))
}

/// Specialized `(f32 activation × bf16 weight) -> elementwise` fusion.
///
/// Unary epilogues transform WMMA accumulator fragments directly. Binary
/// Add/Mul use the logical masked store because WMMA accumulator lanes do not
/// expose stable row/column coordinates. Non-aligned shapes use the same scalar
/// bf16-weight math as the runtime's per-node fallback.
fn emit_bf16_matmul_epilogue(group: &FusionGroup, nodes: &[Node]) -> Option<String> {
    if group.nodes.len() != 2 || group.outputs.len() != 1 {
        return None;
    }
    let head = nodes.iter().find(|node| node.id == group.nodes[0])?;
    let tail = nodes.iter().find(|node| node.id == group.nodes[1])?;
    let (matmul, elementwise) = match (&head.op, &tail.op) {
        (Op::MatMul(matmul), Op::Elementwise(elementwise))
            if matmul.b_is_weight
                && matmul.a_dtype == DType::F32
                && matmul.b_dtype == DType::Bf16
                && matmul.c_dtype == DType::F32 =>
        {
            (matmul, elementwise)
        }
        _ => return None,
    };
    let is_binary = matches!(
        elementwise.expr,
        ElementwiseExpr::Add | ElementwiseExpr::Mul
    );
    if group.inputs.len() != if is_binary { 2 } else { 1 } {
        return None;
    }
    let kernel_name = format!("smid_fused_{}", head.id.0);
    let weight_name = format!("weight_{}", head.id.0);
    let extra_input_arg = if is_binary {
        ", const float* input_1"
    } else {
        ""
    };
    let epilogue = |value: &str, row: &str, col: &str| {
        match elementwise.expr {
        ElementwiseExpr::Silu => format!("{value} / (1.0f + expf(-{value}))"),
        ElementwiseExpr::Gelu => format!(
            "{value} * (0.5f * (1.0f + tanhf(0.7978845608f * ({value} + 0.044715f * {value} * {value} * {value}))))"
        ),
        ElementwiseExpr::Relu => format!("fmaxf({value}, 0.0f)"),
        ElementwiseExpr::Rsqrt => format!("rsqrtf({value})"),
        ElementwiseExpr::Scale(scale) => format!("({value} * {scale:e}f)"),
        ElementwiseExpr::SoftCap(cap) => {
            format!("({cap:e}f * tanhf({value} / {cap:e}f))")
        }
        ElementwiseExpr::Mul => format!("{value} * input_1[{row} * n + {col}]"),
        ElementwiseExpr::Add => format!("{value} + input_1[{row} * n + {col}]"),
    }
    };

    let exact = emit_exact_bf16_fused_companions(
        &kernel_name,
        &weight_name,
        None,
        is_binary,
        matmul.k,
        &epilogue,
    );
    if matmul.n % 16 == 0 && matmul.k % 16 == 0 {
        let wmma_warps = bf16_wmma_warps_per_block();
        let splitk = emit_bf16_wmma_splitk_partial(&kernel_name, &weight_name, wmma_warps);
        let reduction_args = if is_binary {
            "const float* input_1, float* output_0"
        } else {
            "float* output_0"
        };
        let splitk_reduce = emit_bf16_wmma_splitk_reduction(
            &kernel_name,
            reduction_args,
            &epilogue("acc", "row", "col"),
        );
        let accumulator_epilogue = if is_binary {
            String::new()
        } else {
            let transformed = epilogue("acc.x[i]", "0", "0");
            format!(
                "    for (int i = 0; i < acc.num_elements; ++i) {{\n        acc.x[i] = {transformed};\n    }}\n"
            )
        };
        let store_value = if is_binary {
            epilogue("output_tiles[warp][idx]", "output_row", "output_col")
        } else {
            "output_tiles[warp][idx]".to_string()
        };
        let wmma = format!(
            "__global__ void {kernel_name}(const float* input_0{extra_input_arg}, float* output_0, const __nv_bfloat16* {weight_name}, uint32_t m, uint32_t k, uint32_t n) {{
    using namespace nvcuda::wmma;
    constexpr int WARPS_PER_BLOCK = {wmma_warps};
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp;
    bool active = tile_m * 16 < (int)m && tile_n * 16 < (int)n;

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.0f);
    __shared__ __nv_bfloat16 a_tile[16 * 16];
    __shared__ float output_tiles[WARPS_PER_BLOCK][16 * 16];

    for (uint32_t tile_k = 0; tile_k < k; tile_k += 16) {{
        for (int idx = threadIdx.x; idx < 16 * 16; idx += blockDim.x) {{
            int row = idx >> 4;
            int col = idx & 15;
            int a_row = tile_m * 16 + row;
            int a_col = (int)tile_k + col;
            float value = ((uint32_t)a_row < m && (uint32_t)a_col < k)
                ? input_0[a_row * (int)k + a_col]
                : 0.0f;
            a_tile[idx] = __float2bfloat16(value);
        }}
        __syncthreads();
        if (active) {{
            load_matrix_sync(a_frag, a_tile, 16);
            load_matrix_sync(b_frag, {weight_name} + tile_n * 16 * (int)k + (int)tile_k, k);
            mma_sync(acc, a_frag, b_frag, acc);
        }}
        __syncthreads();
    }}
{accumulator_epilogue}
    if (active) {{
        store_matrix_sync(output_tiles[warp], acc, 16, mem_row_major);
        __syncwarp();
        for (int i = 0; i < 8; ++i) {{
            int idx = lane * 8 + i;
            int row = idx >> 4;
            int col = idx & 15;
            int output_row = tile_m * 16 + row;
            int output_col = tile_n * 16 + col;
            if ((uint32_t)output_row < m && (uint32_t)output_col < n) {{
                output_0[output_row * (int)n + output_col] = {store_value};
            }}
        }}
    }}
}}\n"
        );
        return Some(format!("{wmma}{splitk}{splitk_reduce}{exact}"));
    }

    let transformed = epilogue("acc", "row", "col");
    let scalar = format!(
        "__global__ void {kernel_name}(const float* input_0{extra_input_arg}, float* output_0, const __nv_bfloat16* {weight_name}, uint32_t m, uint32_t k, uint32_t n) {{
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {{
        float acc = 0.0f;
        for (uint32_t kk = 0; kk < k; ++kk) {{
            acc = fmaf(input_0[row * k + kk], __bfloat162float({weight_name}[col * k + kk]), acc);
        }}
        output_0[row * n + col] = {transformed};
    }}
}}\n"
    );
    Some(format!("{scalar}{exact}"))
}

// The arguments are separate typed views over one fusion group; keeping them
// explicit makes accidental use of the wrong tensor namespace harder.
#[allow(clippy::too_many_arguments)]
fn emit_fused_op_inline(
    node: &Node,
    input_map: &HashMap<TensorId, String>,
    output_map: &HashMap<TensorId, String>,
    intermediates: &HashMap<TensorId, String>,
    weight_ptrs: &HashMap<NodeId, String>,
    bias_ptrs: &HashMap<NodeId, String>,
    n_names: &HashMap<NodeId, String>,
    self_bounds: bool,
    index_expr: &str,
) -> String {
    let input_bases: Vec<String> = node
        .inputs
        .iter()
        .map(|&inp| {
            input_map
                .get(&inp)
                .cloned()
                .or_else(|| intermediates.get(&inp).cloned())
                .unwrap_or_else(|| format!("UNKNOWN_{}", inp.0))
        })
        .collect();

    match &node.op {
        Op::Elementwise(e) => {
            let input_accesses: Vec<String> = node
                .inputs
                .iter()
                .map(|&inp| {
                    if intermediates.contains_key(&inp) {
                        intermediates[&inp].clone()
                    } else if let Some(name) = input_map.get(&inp) {
                        format!("{}[{}]", name, index_expr)
                    } else {
                        format!("UNKNOWN_{}", inp.0)
                    }
                })
                .collect();
            emit_fused_elementwise_inline(
                &e.expr,
                &input_accesses,
                node.outputs[0],
                output_map,
                index_expr,
            )
        }
        Op::MatMul(m) => {
            let b_ptr = if m.b_is_weight {
                weight_ptrs.get(&node.id).cloned()
            } else {
                input_bases.get(1).cloned()
            };
            let n_name = n_names
                .get(&node.id)
                .cloned()
                .unwrap_or_else(|| "n".to_string());
            emit_fused_matmul_inline(
                m,
                &input_bases[0],
                b_ptr.as_deref(),
                node.outputs[0],
                node.id.0,
                output_map,
                &n_name,
                self_bounds,
            )
        }
        Op::BiasAdd(bias) => {
            let input = if intermediates.contains_key(&node.inputs[0]) {
                intermediates[&node.inputs[0]].clone()
            } else {
                format!("{}[{}]", input_bases[0], index_expr)
            };
            let bias_ptr = bias_ptrs
                .get(&node.id)
                .expect("BiasAdd in a fused group has a pointer argument");
            let bias_index = if index_expr.contains("col") {
                "col".to_string()
            } else {
                format!("i % {}u", bias.dim)
            };
            let reg = format!("reg_{}", node.outputs[0].0);
            let mut body = format!("    float {reg} = {input} + {bias_ptr}[{bias_index}];\n");
            if let Some(output) = output_map.get(&node.outputs[0]) {
                body.push_str(&format!("    {output}[{index_expr}] = {reg};\n"));
            }
            body
        }
        _ => format!("    // Unsupported fused op: {:?}\n", node.op),
    }
}

fn emit_fused_elementwise_inline(
    expr: &ElementwiseExpr,
    inputs: &[String],
    output_tensor: TensorId,
    output_map: &HashMap<TensorId, String>,
    index_expr: &str,
) -> String {
    let a = &inputs[0];
    let reg = format!("reg_{}", output_tensor.0);

    let body = match expr {
        ElementwiseExpr::Silu => {
            format!("float v = {}; {} = v / (1.0f + expf(-v));", a, reg)
        }
        ElementwiseExpr::Gelu => format!(
            "float v = {}; float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))); {} = v * cdf;",
            a, reg
        ),
        ElementwiseExpr::Relu => {
            format!("float v = {}; {} = v > 0.0f ? v : 0.0f;", a, reg)
        }
        ElementwiseExpr::Add => format!("{} = {} + {};", reg, a, inputs[1]),
        ElementwiseExpr::Mul => format!("{} = {} * {};", reg, a, inputs[1]),
        ElementwiseExpr::Rsqrt => format!("{} = rsqrtf({});", reg, a),
        ElementwiseExpr::Scale(scale) => format!("{} = {} * {:e}f;", reg, a, scale),
        ElementwiseExpr::SoftCap(cap) => {
            format!("{} = {:e}f * tanhf({} / {:e}f);", reg, cap, a, cap)
        }
    };

    let mut out = format!("    float {};\n    {};\n", reg, body);

    if let Some(name) = output_map.get(&output_tensor) {
        out.push_str(&format!("    {}[{}] = {};\n", name, index_expr, reg));
    }

    out
}

// These parameters mirror the generated kernel's distinct operands and
// indexing domains.
#[allow(clippy::too_many_arguments)]
fn emit_fused_matmul_inline(
    m: &MatMul,
    a_var: &str,
    b_var: Option<&str>,
    output_tensor: TensorId,
    node_id: u32,
    output_map: &HashMap<TensorId, String>,
    n_name: &str,
    self_bounds: bool,
) -> String {
    let k = m.k;
    let reg = format!("reg_{}", output_tensor.0);
    let b_ref = b_var
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("smid_kernel_{}_b_weight", node_id));

    let outer_indent = if self_bounds { "        " } else { "    " };
    let inner_indent = if self_bounds {
        "            "
    } else {
        "        "
    };
    let mut body = String::new();
    body.push_str(&format!("{}float {};\n", outer_indent, reg));
    body.push_str(&format!("{}float acc_{} = 0.0f;\n", outer_indent, node_id));
    body.push_str(&format!(
        "{}for (uint32_t kk = 0; kk < {}; ++kk) {{\n",
        outer_indent, k
    ));
    // B is the HF `(n, k)` W^T weight, row-major — same layout the
    // per-node `emit_matmul_kernel` indexes as `b[col * k + i]`. Indexing
    // it as `b[kk * n + col]` (the `(k, n)` convention) computes the
    // transposed product and silently diverges from the CPU reference.
    body.push_str(&format!(
        "{}acc_{} += (float){}[row * {} + kk] * (float){}[col * {} + kk];\n",
        inner_indent, node_id, a_var, k, b_ref, k
    ));
    body.push_str(&format!("{}}};\n", outer_indent));
    body.push_str(&format!("{}{} = acc_{};\n", outer_indent, reg, node_id));

    if let Some(name) = output_map.get(&output_tensor) {
        body.push_str(&format!(
            "{}{}[row * {} + col] = {};\n",
            outer_indent, name, n_name, reg
        ));
    }

    if self_bounds {
        format!("    if (row < m && col < {}) {{\n{}}};\n", n_name, body)
    } else {
        body
    }
}

/// Emit a fused sparse matmul with block-level predication.
///
/// `block_mask` is a `uint32_t` array where each bit indicates whether
/// a tile of `block_k * block_n` elements is non-zero.  The kernel
/// skips zero blocks, saving memory bandwidth and compute.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn emit_fused_sparse_matmul_inline(
    m: &MatMul,
    a_var: &str,
    b_var: Option<&str>,
    output_tensor: TensorId,
    node_id: u32,
    output_map: &HashMap<TensorId, String>,
    n_name: &str,
    self_bounds: bool,
    block_k: u32,
    block_n: u32,
) -> String {
    let k = m.k;
    let reg = format!("reg_{}", output_tensor.0);
    let b_ref = b_var
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("smid_kernel_{}_b_weight", node_id));
    let mask_name = format!("smid_sparse_mask_{}", node_id);

    let outer_indent = if self_bounds { "        " } else { "    " };
    let inner_indent = if self_bounds {
        "            "
    } else {
        "        "
    };

    let num_block_k = k.div_ceil(block_k);
    let num_block_n = m.n.div_ceil(block_n);

    let mut body = String::new();
    body.push_str(&format!("{}float {};\n", outer_indent, reg));
    body.push_str(&format!("{}float acc_{} = 0.0f;\n", outer_indent, node_id));
    body.push_str(&format!(
        "{}for (uint32_t bk = 0; bk < {}; ++bk) {{\n",
        outer_indent, num_block_k
    ));
    body.push_str(&format!(
        "{}uint32_t block_idx = bk * {} + (col / {});\n",
        inner_indent, num_block_n, block_n
    ));
    body.push_str(&format!(
        "{}uint32_t word = block_idx / 32;\n",
        inner_indent
    ));
    body.push_str(&format!(
        "{}uint32_t bit  = block_idx % 32;\n",
        inner_indent
    ));
    body.push_str(&format!(
        "{}if (({}[word] >> bit) & 1u) {{\n",
        inner_indent, mask_name
    ));
    body.push_str(&format!(
        "{}    for (uint32_t kk = bk * {}; kk < (bk + 1) * {} && kk < {}; ++kk) {{\n",
        inner_indent, block_k, block_k, k
    ));
    body.push_str(&format!(
        "{}        acc_{} += (float){}[row * {} + kk] * (float){}[col * {} + kk];\n",
        inner_indent, node_id, a_var, k, b_ref, k
    ));
    body.push_str(&format!("{}    }}\n", inner_indent));
    body.push_str(&format!("{}}}\n", inner_indent));
    body.push_str(&format!("{}}};\n", outer_indent));
    body.push_str(&format!("{}{} = acc_{};\n", outer_indent, reg, node_id));

    if let Some(name) = output_map.get(&output_tensor) {
        body.push_str(&format!(
            "{}{}[row * {} + col] = {};\n",
            outer_indent, name, n_name, reg
        ));
    }

    if self_bounds {
        format!("    if (row < m && col < {}) {{\n{}}};\n", n_name, body)
    } else {
        body
    }
}

/// Emit a fused low-rank matmul decomposed into two smaller matmuls.
///
/// The original weight W (k x n) is approximated as U (k x rank) * V (rank x n).
/// The kernel performs: tmp = A * U, then output = tmp * V, all in registers.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn emit_fused_lowrank_matmul_inline(
    m: &MatMul,
    a_var: &str,
    u_var: &str,
    v_var: &str,
    rank: u32,
    output_tensor: TensorId,
    node_id: u32,
    output_map: &HashMap<TensorId, String>,
    n_name: &str,
    self_bounds: bool,
) -> String {
    let k = m.k;
    let reg = format!("reg_{}", output_tensor.0);
    let tmp_reg = format!("tmp_{}", node_id);

    let outer_indent = if self_bounds { "        " } else { "    " };
    let mut body = String::new();
    body.push_str(&format!("{}float {};\n", outer_indent, reg));

    // tmp = A @ U  (m x rank)
    body.push_str(&format!("{}float {}[{}];\n", outer_indent, tmp_reg, rank));
    body.push_str(&format!(
        "{}for (uint32_t r = 0; r < {}; ++r) {{\n",
        outer_indent, rank
    ));
    body.push_str(&format!("{}    float acc = 0.0f;\n", outer_indent));
    body.push_str(&format!(
        "{}    for (uint32_t kk = 0; kk < {}; ++kk) {{\n",
        outer_indent, k
    ));
    body.push_str(&format!(
        "{}        acc += (float){}[row * {} + kk] * (float){}[kk * {} + r];\n",
        outer_indent, a_var, k, u_var, rank
    ));
    body.push_str(&format!("{}    }}\n", outer_indent));
    body.push_str(&format!("{}    {}[r] = acc;\n", outer_indent, tmp_reg));
    body.push_str(&format!("{}}};\n", outer_indent));

    // output = tmp @ V  (rank x n)
    body.push_str(&format!("{}float acc_{} = 0.0f;\n", outer_indent, node_id));
    body.push_str(&format!(
        "{}for (uint32_t r = 0; r < {}; ++r) {{\n",
        outer_indent, rank
    ));
    body.push_str(&format!(
        "{}    acc_{} += {}[r] * (float){}[r * {} + col];\n",
        outer_indent, node_id, tmp_reg, v_var, n_name
    ));
    body.push_str(&format!("{}}};\n", outer_indent));
    body.push_str(&format!("{}{} = acc_{};\n", outer_indent, reg, node_id));

    if let Some(name) = output_map.get(&output_tensor) {
        body.push_str(&format!(
            "{}{}[row * {} + col] = {};\n",
            outer_indent, name, n_name, reg
        ));
    }

    if self_bounds {
        format!("    if (row < m && col < {}) {{\n{}}};\n", n_name, body)
    } else {
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::fuse_module;
    use smid_ir::{
        ir::{IrModule, Node, NodeId, TensorId},
        ops::{
            Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, LinearRopeScaling, MatMul, Op,
            RopeScaling, RotaryPositionEmbedding,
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
    fn emit_standard_rope_attention_rotates_q_and_persists_rotated_k() {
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
        let source = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(source.contains("__global__ void smid_fused_0("));
        assert!(source.contains("q_tile[tid] = tid < half"));
        assert!(source.contains("K_cache[cache_idx] = rotated"));
        assert!(source.contains("absolute_row < past_len"));
        assert!(source.contains("K_raw[raw_base + half + pair]"));
    }

    #[test]
    fn emit_decode_qkv_rope_attention_reuses_kv_projection_per_group() {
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
                bf16_matmul_node(0, 0, 1, 128, 16),
                bf16_matmul_node(1, 0, 2, 64, 16),
                bf16_matmul_node(2, 0, 3, 64, 16),
                rope(3, 1, 4, 4),
                rope(4, 2, 5, 2),
                Node {
                    id: NodeId(5),
                    op: Op::Attention(Attention {
                        num_heads: 4,
                        num_kv_heads: 2,
                        head_dim: 32,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: 32.0f32.sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(4), TensorId(5), TensorId(3)],
                    outputs: vec![TensorId(6)],
                },
            ],
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(6)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        let source = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(source.contains("__global__ void smid_fused_0("));
        assert!(source.contains("const uint32_t q_per_kv = num_heads / num_kv_heads"));
        assert!(source.contains("if (q_local == 0u)"));
        assert!(source.contains("projection_weight_0 = K_weight"));
        assert!(source.contains("projection_weight_0 = V_weight"));
        assert!(source.contains("local_pair = projection_lane"));
        assert!(source.contains("const __nv_bfloat162 packed_weight_0"));
        assert!(source.contains("projection_acc_1"));
        assert!(source.contains("projection_acc_3"));
        assert!(source.contains("__shfl_down_sync"));
        assert!(source.contains("score_warp_sums"));
        assert!(source.contains("score_warp == 0u"));
        assert!(source.contains("softmax_alpha[q_local][tile_row] = expf("));
        assert!(source.contains("softmax_probability[q_local][tile_row] = expf("));
        assert!(source.contains("softmax_alpha[q_local][tile_row] +"));
        assert!(source.contains("softmax_running_max[q_local] = next_max"));
        assert!(source.contains("stages coefficients for all value lanes"));
        assert!(source.contains("every value lane consumes the complete tile"));
        assert!(!source.contains("for (uint32_t d = 0; d < head_dim; ++d)"));
        assert!(source.contains("K_cache[cache_index] = k_projected[dim]"));
        assert!(
            source.contains("out[q_col] = denominator > 0.0f ? accumulator / denominator : 0.0f")
        );
        assert!(!source.contains("float* output_0"));

        let fallback = emit_decode_qkv_rope_attention_fallbacks(&groups[0], &module.nodes).unwrap();
        assert!(fallback.contains("__global__ void smid_fused_0_qkv_gemv("));
        assert!(fallback.contains("__global__ void smid_fused_0_qkv_gemv_packed("));
        assert!(fallback.contains("__global__ void smid_fused_0_qkv_exact("));
        assert!(fallback.contains("__global__ void smid_fused_0_rope_attention("));
        assert!(fallback.contains("float* output_0"));
        assert!(fallback.contains("K_cache[cache_idx] = rotated"));

        let mut linear = module.clone();
        for node in &mut linear.nodes {
            if let Op::RotaryPositionEmbedding(rope) = &mut node.op {
                rope.scaling = RopeScaling::Linear(LinearRopeScaling { factor: 8.0 });
            }
        }
        let groups = fuse_module(&linear);
        assert_eq!(groups.len(), 1);
        let fallback = emit_decode_qkv_rope_attention_fallbacks(&groups[0], &linear.nodes).unwrap();
        assert!(
            fallback.contains("powf(1e4f, -2.0f * (float)pair / (float)head_dim) / 8.000000000e0f")
        );

        let mut llama3 = module;
        for node in &mut llama3.nodes {
            if let Op::RotaryPositionEmbedding(rope) = &mut node.op {
                rope.scaling = RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
                    factors: vec![1.0; 16],
                });
            }
        }
        let groups = fuse_module(&llama3);
        assert_eq!(groups.len(), 1);
        let source = emit_fused_kernel(&groups[0], &llama3.nodes, &WeightMap::new());
        assert!(source.contains("__device__ const float smid_fused_0_llama3_factors[16]"));
        assert!(source.contains("/ smid_fused_0_llama3_factors[dim]"));
        let fallback = emit_decode_qkv_rope_attention_fallbacks(&groups[0], &llama3.nodes).unwrap();
        assert!(fallback
            .contains("__device__ const float smid_fused_0_rope_attention_llama3_factors[16]"));
        assert!(fallback.contains("/ smid_fused_0_rope_attention_llama3_factors[pair]"));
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

    fn bf16_matmul_node(id: u32, input: u32, output: u32, n: u32, k: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n,
                k,
                a_dtype: DType::F32,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some("W".into()),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn bias_node(id: u32, input: u32, output: u32, dim: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::BiasAdd(BiasAdd {
                dim,
                bias_name: "B".into(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    #[test]
    fn emit_elementwise_chain_fused_kernel() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                silu_node(0, 0, 1),
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Gelu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                silu_node(2, 2, 3),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);

        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());

        // Should be a single kernel, not three separate ones.
        assert!(kernel.contains("__global__ void smid_fused_0"));
        assert!(kernel.contains("reg_1"));
        assert!(kernel.contains("reg_2"));
        assert!(kernel.contains("reg_3"));
        // Should read from input and write to output.
        assert!(kernel.contains("input_0[i]"));
        assert!(kernel.contains("output_0[i] = reg_3"));
        // Should contain Silu and Gelu bodies.
        assert!(kernel.contains("expf(-v)"));
        assert!(kernel.contains("tanhf"));
    }

    #[test]
    fn emit_matmul_elementwise_fused_kernel() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);

        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());

        // Should be a single 2D kernel.
        assert!(kernel.contains("__global__ void smid_fused_0"));
        assert!(kernel.contains("uint32_t row = blockIdx.y"));
        assert!(kernel.contains("uint32_t col = blockIdx.x"));
        assert!(kernel.contains("if (row < m && col < n)"));
        // Matmul body.
        assert!(kernel.contains("acc_0"));
        assert!(kernel.contains("row * 128 + kk"));
        // B is indexed as the HF `(n, k)` W^T weight — `b[col * k + kk]`,
        // NOT the `(k, n)` `b[kk * n + col]` (which would transpose W and
        // diverge from the CPU reference). k=128 here.
        assert!(kernel.contains("weight_0[col * 128 + kk]"));
        assert!(!kernel.contains("weight_0[kk * 64 + col]"));
        // Silu epilogue.
        assert!(kernel.contains("reg_2 = v / (1.0f + expf(-v))"));
        // Output write.
        assert!(kernel.contains("output_0[row * n + col] = reg_2"));
    }

    #[test]
    fn emit_aligned_bf16_matmul_epilogue_uses_wmma() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![bf16_matmul_node(0, 0, 1, 320, 320), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains("const __nv_bfloat16* weight_0"));
        assert!(kernel.contains("fragment<matrix_a"));
        assert!(kernel.contains("mma_sync(acc"));
        assert!(kernel.contains("acc.x[i] = acc.x[i] / (1.0f + expf(-acc.x[i]))"));
        assert!(kernel.contains("__shared__ float output_tiles[WARPS_PER_BLOCK][16 * 16]"));
        assert!(kernel.contains("store_matrix_sync(output_tiles[warp], acc, 16, mem_row_major)"));
        assert!(kernel.contains("(uint32_t)output_row < m"));
        assert!(
            kernel.contains("output_0[output_row * (int)n + output_col] = output_tiles[warp][idx]")
        );
        assert!(!kernel.contains("store_matrix_sync(output_0"));
        assert_eq!(kernel.matches("store_matrix_sync").count(), 2);
        assert!(kernel.contains("__global__ void smid_fused_0_gemv"));
        assert!(kernel.contains("__global__ void smid_fused_0_gemv_packed"));
        assert!(kernel.contains("const __nv_bfloat162 packed_weight"));
        assert!(kernel.contains("__global__ void smid_fused_0_exact"));
        assert!(kernel.contains("__global__ void smid_fused_0_splitk("));
        assert!(kernel.contains("__global__ void smid_fused_0_splitk_reduce("));
        assert!(kernel.contains("uint32_t tile_begin = split * tiles_per_split"));
        assert!(kernel.contains("for (uint32_t split = 1; split < split_k; ++split)"));
        assert!(kernel.contains("constexpr uint32_t OUT_TILE = 32u"));
        assert!(kernel.contains("output_0[row * n + col] = acc / (1.0f + expf(-acc))"));
        assert!(kernel.contains("output_0[row1 * n + col1] = acc11 / (1.0f + expf(-acc11))"));
        assert_eq!(kernel.matches("__global__ void smid_fused_0").count(), 6);
    }

    #[test]
    fn emit_aligned_bf16_matmul_mul_uses_second_input_at_logical_stores() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(2)],
            outputs: vec![TensorId(3)],
            nodes: vec![bf16_matmul_node(0, 0, 1, 320, 320), mul_node(1, 2, 1, 3)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains(
            "__global__ void smid_fused_0(const float* input_0, const float* input_1, float* output_0"
        ));
        assert!(kernel.contains("mma_sync(acc"));
        assert!(!kernel.contains("acc.x[i] ="));
        assert!(kernel.contains("output_tiles[warp][idx] * input_1[output_row * n + output_col]"));
        assert!(kernel.contains(
            "__global__ void smid_fused_0_gemv(const float* input_0, const float* input_1, float* output_0"
        ));
        assert!(kernel.contains("output_0[row * n + col] = acc * input_1[row * n + col]"));
        assert!(kernel.contains("output_0[row1 * n + col1] = acc11 * input_1[row1 * n + col1]"));
        assert!(kernel.contains(
            "__global__ void smid_fused_0_splitk_reduce(const float* partials, const float* input_1, float* output_0"
        ));
        assert!(kernel.contains("output_0[idx] = acc * input_1[row * n + col]"));
        assert_eq!(kernel.matches("__global__ void smid_fused_0").count(), 6);
    }

    #[test]
    fn emit_aligned_bf16_matmul_add_uses_second_input_at_logical_stores() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(2)],
            outputs: vec![TensorId(3)],
            nodes: vec![bf16_matmul_node(0, 0, 1, 320, 320), add_node(1, 2, 1, 3)],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains(
            "__global__ void smid_fused_0(const float* input_0, const float* input_1, float* output_0"
        ));
        assert!(kernel.contains("mma_sync(acc"));
        assert!(!kernel.contains("acc.x[i] ="));
        assert!(kernel.contains("output_tiles[warp][idx] + input_1[output_row * n + output_col]"));
        assert!(kernel.contains("output_0[row * n + col] = acc + input_1[row * n + col]"));
        assert!(kernel.contains("output_0[row1 * n + col1] = acc11 + input_1[row1 * n + col1]"));
        assert!(kernel.contains("output_0[idx] = acc + input_1[row * n + col]"));
        assert_eq!(kernel.matches("__global__ void smid_fused_0").count(), 6);
    }

    #[test]
    fn emit_aligned_bf16_matmul_bias_uses_masked_wmma_store() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![bf16_matmul_node(0, 0, 1, 320, 320), bias_node(1, 1, 2, 320)],
        };
        let groups = fuse_module(&module);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains("const __nv_bfloat16* weight_0"));
        assert!(kernel.contains("const float* bias_1"));
        assert!(kernel.contains("mma_sync(acc"));
        assert!(kernel.contains("store_matrix_sync(output_tiles[warp], acc, 16, mem_row_major)"));
        assert!(kernel.contains("output_tiles[warp][idx] + bias_1[output_col]"));
        assert!(!kernel.contains("output_0 + tile_m"));
        assert!(kernel.contains("__global__ void smid_fused_0_gemv"));
        assert!(kernel.contains("__global__ void smid_fused_0_exact"));
        assert!(kernel.contains("output_0[row * n + col] = acc + bias_1[col]"));
        assert!(kernel.contains("output_0[row1 * n + col1] = acc11 + bias_1[col1]"));
        assert!(kernel.contains(
            "__global__ void smid_fused_0_splitk_reduce(const float* partials, float* output_0, const float* bias_1"
        ));
        assert!(kernel.contains("output_0[idx] = acc + bias_1[col]"));
        assert_eq!(kernel.matches("__global__ void smid_fused_0").count(), 6);
    }

    #[test]
    fn emit_f32_matmul_bias_adds_column_bias_in_epilogue() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), bias_node(1, 1, 2, 64)],
        };
        let groups = fuse_module(&module);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains("const float* weight_0"));
        assert!(kernel.contains("const float* bias_1"));
        assert!(kernel.contains("float reg_2 = reg_1 + bias_1[col]"));
        assert!(kernel.contains("output_0[row * n + col] = reg_2"));
    }

    #[test]
    fn emit_unaligned_bf16_matmul_epilogue_uses_typed_scalar_fallback() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![bf16_matmul_node(0, 0, 1, 319, 321), silu_node(1, 1, 2)],
        };
        let groups = fuse_module(&module);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains("const __nv_bfloat16* weight_0"));
        assert!(kernel.contains("__bfloat162float(weight_0[col * k + kk])"));
        assert!(kernel.contains("output_0[row * n + col] = acc /"));
        assert!(!kernel.contains("mma_sync"));
        assert!(!kernel.contains("_gemv_packed"));
    }

    #[test]
    fn emit_qkv_fused_kernel() {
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

        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());

        // Single kernel with three matmul bodies.
        assert!(kernel.contains("__global__ void smid_fused_0"));
        // Each matmul has its own bounds check.
        assert!(kernel.contains("if (row < m && col < n_0)"));
        assert!(kernel.contains("if (row < m && col < n_1)"));
        assert!(kernel.contains("if (row < m && col < n_2)"));
        // Three output writes.
        assert!(kernel.contains("output_0[row * n_0 + col]"));
        assert!(kernel.contains("output_1[row * n_1 + col]"));
        assert!(kernel.contains("output_2[row * n_2 + col]"));
    }

    #[test]
    fn emit_bf16_qkv_uses_one_concatenated_exact_output_axis() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1), TensorId(2), TensorId(3)],
            nodes: vec![
                bf16_matmul_node(0, 0, 1, 320, 320),
                bf16_matmul_node(1, 0, 2, 160, 320),
                bf16_matmul_node(2, 0, 3, 160, 320),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains("__global__ void smid_fused_0_gemv"));
        assert!(kernel.contains("__global__ void smid_fused_0_gemv_packed"));
        assert!(kernel.contains("__global__ void smid_fused_0_exact"));
        assert!(kernel.contains("uint32_t total_n = n_0 + n_1 + n_2"));
        assert!(kernel.contains("combined_col >= n_0 + n_1"));
        assert!(kernel.contains("weight_ptr = weight_2"));
        assert!(kernel.contains("output_ptr = output_2"));
        assert!(kernel.contains("output_ptr0[row0 * local_n0 + local_col0] = acc00"));
        assert_eq!(kernel.matches("__global__ void smid_fused_0").count(), 4);
    }

    #[test]
    fn emit_bf16_qkv_with_three_learned_biases() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2), TensorId(4), TensorId(6)],
            nodes: vec![
                bf16_matmul_node(0, 0, 1, 320, 320),
                bias_node(1, 1, 2, 320),
                bf16_matmul_node(2, 0, 3, 160, 320),
                bias_node(3, 3, 4, 160),
                bf16_matmul_node(4, 0, 5, 160, 320),
                bias_node(5, 5, 6, 160),
            ],
        };
        let groups = fuse_module(&module);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].nodes.len(), 6);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &WeightMap::new());
        assert!(kernel.contains("const __nv_bfloat16* weight_0"));
        assert!(kernel.contains("const __nv_bfloat16* weight_2"));
        assert!(kernel.contains("const __nv_bfloat16* weight_4"));
        assert!(kernel.contains("const float* bias_1"));
        assert!(kernel.contains("const float* bias_3"));
        assert!(kernel.contains("const float* bias_5"));
        assert!(kernel.contains("bias_ptr = bias_5"));
        assert!(
            kernel.contains("output_ptr[row * local_n + local_col] = acc + bias_ptr[local_col]")
        );
        assert!(kernel
            .contains("output_ptr1[row1 * local_n1 + local_col1] = acc11 + bias_ptr1[local_col1]"));
        assert_eq!(kernel.matches("__global__ void smid_fused_0").count(), 4);
    }

    #[test]
    fn emit_constant_folded_fused_matmul() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 4,
                        k: 4,
                        a_dtype: DType::F16,
                        b_dtype: DType::F16,
                        c_dtype: DType::F16,
                        b_is_weight: true,
                        weight_name: Some("test.weight".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                silu_node(1, 1, 2),
            ],
        };
        let mut weights = WeightMap::new();
        weights.insert(
            0,
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        );

        let groups = fuse_module(&module);
        let kernel = emit_fused_kernel(&groups[0], &module.nodes, &weights);

        // Should embed constant weight array.
        assert!(kernel.contains("__constant__ float smid_kernel_0_b_weight"));
        // Should NOT take B as an argument.
        assert!(!kernel.contains("const float* weight_0"));
        // Should reference the constant in the matmul body, indexed as the
        // HF `(n, k)` W^T weight: `b[col * k + kk]` (k=4 here).
        assert!(kernel.contains("smid_kernel_0_b_weight[col * 4 + kk]"));
        assert!(!kernel.contains("smid_kernel_0_b_weight[kk * 4 + col]"));
    }

    #[test]
    fn emit_sparse_matmul_inline_kernel() {
        let m = MatMul {
            m: 32,
            n: 64,
            k: 128,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let mut out_map = HashMap::new();
        out_map.insert(TensorId(1), "output_0".into());
        let kernel = emit_fused_sparse_matmul_inline(
            &m,
            "input_0",
            None,
            TensorId(1),
            0,
            &out_map,
            "n",
            true,
            16,
            16,
        );
        assert!(kernel.contains("if (row < m && col < n)"));
        assert!(kernel.contains("smid_sparse_mask_0"));
        assert!(kernel.contains("uint32_t word = block_idx / 32;"));
        assert!(kernel.contains("uint32_t bit  = block_idx % 32;"));
        assert!(kernel.contains("if ((smid_sparse_mask_0[word] >> bit) & 1u)"));
        assert!(kernel.contains("output_0[row * n + col]"));
    }

    #[test]
    fn emit_lowrank_matmul_inline_kernel() {
        let m = MatMul {
            m: 32,
            n: 64,
            k: 128,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let mut out_map = HashMap::new();
        out_map.insert(TensorId(1), "output_0".into());
        let kernel = emit_fused_lowrank_matmul_inline(
            &m,
            "input_0",
            "u_weight",
            "v_weight",
            8,
            TensorId(1),
            0,
            &out_map,
            "n",
            true,
        );
        assert!(kernel.contains("if (row < m && col < n)"));
        // Two matmuls fused: A @ U then tmp @ V
        assert!(kernel.contains("u_weight"));
        assert!(kernel.contains("v_weight"));
        assert!(kernel.contains("tmp_0[8]"));
        assert!(kernel.contains("output_0[row * n + col]"));
    }
}
