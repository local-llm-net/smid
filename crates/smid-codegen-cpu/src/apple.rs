//! Apple Silicon dev-path: Accelerate framework wrappers.
//!
//! Phase 3: dev-only.  Uses `BNNS_*` and `vDSP_*` for correctness.
//! No performance claims; this path is for pre-merge CI on macOS only.

use smid_ir::ops::{DType, ElementwiseExpr, Gather, MatMul, Norm, Op, ReduceOp};

use crate::target::CpuTarget;

/// Emit an Apple Accelerate-based kernel for an operation.
pub fn emit_apple_kernel(op: &Op, name: &str, _target: &CpuTarget) -> String {
    match op {
        Op::MatMul(m) => emit_apple_matmul_kernel(m, name),
        Op::Softmax(_) => emit_apple_softmax_kernel(name),
        Op::Norm(n) => emit_apple_norm_kernel(n, name),
        Op::Elementwise(e) => emit_apple_elementwise_kernel(&e.expr, name),
        Op::BiasAdd(b) => format!(
            "void {name}(const float* input, const float* bias, float* output, uint32_t nelem) {{\n\
    for (uint32_t i = 0; i < nelem; ++i) output[i] = input[i] + bias[i % {dim}u];\n\
}}\n",
            name = name,
            dim = b.dim
        ),
        Op::LastDimSlice(s) => format!(
            "void {name}(const float* input, float* output, uint32_t rows) {{\n\
    for (uint32_t row = 0; row < rows; ++row)\n\
        memcpy(output + row * {len}u, input + row * {input_dim}u + {offset}u, {len}u * sizeof(float));\n\
}}\n",
            name = name,
            len = s.len,
            input_dim = s.input_dim,
            offset = s.offset
        ),
        Op::Gather(g) => emit_apple_gather_kernel(g, name),
        Op::Reduce(r) => emit_apple_reduce_kernel(&r.op, name),
        Op::RotaryPositionEmbedding(_)
        | Op::KvRead(_)
        | Op::KvWrite(_)
        | Op::Sample(_)
        | Op::Contract(_)
        | Op::Attention(_) => {
            format!(
                "void {name}(void) {{ /* Apple Accelerate stub — Phase 3 */ }}\n",
                name = name
            )
        }
    }
}

fn emit_apple_matmul_kernel(m: &MatMul, name: &str) -> String {
    let ta = apple_type(m.a_dtype);
    let tc = apple_type(m.c_dtype);
    format!(
        "#include <Accelerate/Accelerate.h>\n\
void {name}(const {ta}* a, const {ta}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    // Phase 3: uses vDSP_mmul for correctness.\n\
    vDSP_mmul((const float*)a, 1, (const float*)b, 1, (float*)c, 1, m, n, k);\n\
}}\n",
        name = name,
        ta = ta,
        tc = tc,
    )
}

fn emit_apple_softmax_kernel(name: &str) -> String {
    format!(
        "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* in, float* out, uint32_t dim) {{\n\
    // Phase 3: naive softmax (vDSP lacks a direct softmax).\n\
    for (uint32_t row = 0; row < dim; ++row) {{\n\
        float max_val = -INFINITY;\n\
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            float v = in[row * dim + i];\n\
            if (v > max_val) max_val = v;\n\
        }}\n\
        float sum = 0.0f;\n\
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            float ev = expf(in[row * dim + i] - max_val);\n\
            out[row * dim + i] = ev;\n\
            sum += ev;\n\
        }}\n\
        float inv_sum = 1.0f / sum;\n\
        vDSP_vsmul(out + row * dim, 1, &inv_sum, out + row * dim, 1, dim);\n\
    }}\n\
}}\n",
        name = name
    )
}

fn emit_apple_norm_kernel(n: &Norm, name: &str) -> String {
    let norm_size = n.normalized_shape.last().copied().unwrap_or(1);
    let gamma_load = if n.has_gamma {
        format!("float g = gamma[i] + {:e}f;", n.gamma_offset)
    } else {
        "float g = 1.0f;".to_owned()
    };
    let beta_load = if n.has_beta {
        "float b = beta[i];"
    } else {
        "float b = 0.0f;"
    };
    format!(
        "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* in, const float* gamma, const float* beta, float* out, uint32_t size) {{\n\
    for (uint32_t row = 0; row < size; ++row) {{\n\
        float sum_sq = 0.0f;\n\
        for (uint32_t i = 0; i < {norm_size}; ++i) {{\n\
            float v = in[row * {norm_size} + i];\n\
            sum_sq += v * v;\n\
        }}\n\
        float inv_rms = 1.0f / sqrtf(sum_sq / {norm_size} + {epsilon:e}f);\n\
        for (uint32_t i = 0; i < {norm_size}; ++i) {{\n\
            float v = in[row * {norm_size} + i];\n\
            {gamma_load}\n\
            {beta_load}\n\
            out[row * {norm_size} + i] = v * inv_rms * g + b;\n\
        }}\n\
    }}\n\
}}\n",
        name = name,
        norm_size = norm_size,
        gamma_load = gamma_load,
        beta_load = beta_load,
        epsilon = n.epsilon,
    )
}

fn emit_apple_elementwise_kernel(expr: &ElementwiseExpr, name: &str) -> String {
    let body = match expr {
        ElementwiseExpr::Silu => {
            format!(
                "void {name}(const float* a, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) {{\n\
        float v = a[i];\n\
        out[i] = v / (1.0f + expf(-v));\n\
    }}\n\
}}\n",
                name = name
            )
        }
        ElementwiseExpr::Gelu => {
            format!(
                "void {name}(const float* a, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) {{\n\
        float v = a[i];\n\
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));\n\
        out[i] = v * cdf;\n\
    }}\n\
}}\n",
                name = name
            )
        }
        ElementwiseExpr::Relu => {
            format!(
                "void {name}(const float* a, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) {{\n\
        float v = a[i];\n\
        out[i] = v > 0.0f ? v : 0.0f;\n\
    }}\n\
}}\n",
                name = name
            )
        }
        ElementwiseExpr::Add => {
            format!(
                "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* a, const float* b, float* out, uint32_t n) {{\n\
    vDSP_vadd(a, 1, b, 1, out, 1, n);\n\
}}\n",
                name = name
            )
        }
        ElementwiseExpr::Mul => {
            format!(
                "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* a, const float* b, float* out, uint32_t n) {{\n\
    vDSP_vmul(a, 1, b, 1, out, 1, n);\n\
}}\n",
                name = name
            )
        }
        ElementwiseExpr::Rsqrt => {
            format!(
                "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* a, float* out, uint32_t n) {{\n\
    vvrsqrtf(out, a, &n);\n\
}}\n",
                name = name
            )
        }
        ElementwiseExpr::Scale(scale) => {
            format!(
                "void {name}(const float* a, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) out[i] = a[i] * {scale:e}f;\n\
}}\n",
                name = name,
                scale = scale,
            )
        }
        ElementwiseExpr::SoftCap(cap) => {
            format!(
                "void {name}(const float* a, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) out[i] = {cap:e}f * tanhf(a[i] / {cap:e}f);\n\
}}\n",
                name = name,
                cap = cap,
            )
        }
    };
    body
}

fn emit_apple_gather_kernel(g: &Gather, name: &str) -> String {
    format!(
        "void {name}(const uint32_t* indices, const float* table, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) {{\n\
        uint32_t idx = indices[i];\n\
        if (idx < {vocab_size}) {{\n\
            memcpy(out + i * {embedding_dim}, table + idx * {embedding_dim}, {embedding_dim} * sizeof(float));\n\
        }}\n\
    }}\n\
}}\n",
        name = name,
        vocab_size = g.vocab_size,
        embedding_dim = g.embedding_dim
    )
}

fn emit_apple_reduce_kernel(op: &ReduceOp, name: &str) -> String {
    match op {
        ReduceOp::Argmax => format!(
            "void {name}(const float* in, uint32_t* out, uint32_t dim) {{\n\
    for (uint32_t row = 0; row < dim; ++row) {{\n\
        float best = -INFINITY;\n\
        uint32_t best_idx = 0;\n\
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            float v = in[row * dim + i];\n\
            if (v > best) {{ best = v; best_idx = i; }}\n\
        }}\n\
        out[row] = best_idx;\n\
    }}\n\
}}\n",
            name = name
        ),
        ReduceOp::Sum => format!(
            "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* in, float* out, uint32_t dim) {{\n\
    for (uint32_t row = 0; row < dim; ++row) {{\n\
        vDSP_sve(in + row * dim, 1, out + row, dim);\n\
    }}\n\
}}\n",
            name = name
        ),
        ReduceOp::Max => format!(
            "void {name}(const float* in, float* out, uint32_t dim) {{\n\
    for (uint32_t row = 0; row < dim; ++row) {{\n\
        float best = -INFINITY;\n\
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            float v = in[row * dim + i];\n\
            if (v > best) best = v;\n\
        }}\n\
        out[row] = best;\n\
    }}\n\
}}\n",
            name = name
        ),
    }
}

fn apple_type(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "float",
        DType::F16 => "uint16_t",
        DType::Bf16 => "uint16_t",
        DType::F8e4m3 => "uint8_t",
        DType::F8e5m2 => "uint8_t",
        DType::I32 => "int32_t",
        DType::I8 => "int8_t",
        DType::U8 => "uint8_t",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::ops::{DType, Elementwise, ElementwiseExpr, Gather, MatMul, Reduce, ReduceOp};

    #[test]
    fn apple_matmul_uses_vdsp() {
        let target = CpuTarget::apple_m4();
        let op = Op::MatMul(MatMul {
            m: 32,
            n: 64,
            k: 128,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        let kernel = emit_apple_kernel(&op, "test_apple", &target);
        assert!(kernel.contains("vDSP_mmul"));
        assert!(kernel.contains("Accelerate/Accelerate.h"));
    }

    #[test]
    fn apple_elementwise_add_uses_vdsp() {
        let target = CpuTarget::apple_m4();
        let op = Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Add,
        });
        let kernel = emit_apple_kernel(&op, "test_add", &target);
        assert!(kernel.contains("vDSP_vadd"));
    }

    #[test]
    fn apple_elementwise_mul_uses_vdsp() {
        let target = CpuTarget::apple_m4();
        let op = Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Mul,
        });
        let kernel = emit_apple_kernel(&op, "test_mul", &target);
        assert!(kernel.contains("vDSP_vmul"));
    }

    #[test]
    fn apple_rsqrt_uses_vvrsqrtf() {
        let target = CpuTarget::apple_m4();
        let op = Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Rsqrt,
        });
        let kernel = emit_apple_kernel(&op, "test_rsqrt", &target);
        assert!(kernel.contains("vvrsqrtf"));
    }

    #[test]
    fn apple_gather_uses_memcpy() {
        let target = CpuTarget::apple_m4();
        let op = Op::Gather(Gather {
            vocab_size: 32000,
            embedding_dim: 4096,
        });
        let kernel = emit_apple_kernel(&op, "test_gather", &target);
        assert!(kernel.contains("memcpy"));
    }

    #[test]
    fn apple_reduce_sum_uses_vdsp_sve() {
        let target = CpuTarget::apple_m4();
        let op = Op::Reduce(Reduce {
            dim: 1,
            op: ReduceOp::Sum,
        });
        let kernel = emit_apple_kernel(&op, "test_sum", &target);
        assert!(kernel.contains("vDSP_sve"));
    }
}
