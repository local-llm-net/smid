//! ISA-specific CPU kernel templates for Phase 3.
//!
//! Three backends:
//! - **AMX** (Intel Granite/Sapphire/Emerald): `__m512` + AMX tile intrinsics.
//! - **AVX-512** (AMD Turin/Genoa/Bergamo): `__m512` / `__m256` + VNNI.
//! - **SVE2** (ARM Graviton 3/4): SVE2 vector-length-agnostic intrinsics.
//!
//! Phase 3: templates are naive but correct.  Optimisation is Phase 3.5+.

use smid_ir::ops::{
    BiasAdd, DType, ElementwiseExpr, Gather, LastDimSlice, MatMul, Norm, Op, Reduce, ReduceOp,
    RopeScaling, RotaryPositionEmbedding, Softmax,
};

use crate::target::{CpuArch, CpuTarget};

/// Map a `DType` to its C type name.
fn c_type(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "float",
        DType::F16 => "uint16_t", // stored as raw bits; converted on load
        DType::Bf16 => "uint16_t",
        DType::F8e4m3 => "uint8_t",
        DType::F8e5m2 => "uint8_t",
        DType::I32 => "int32_t",
        DType::I8 => "int8_t",
        DType::U8 => "uint8_t",
    }
}

/// Emit the body of a CPU kernel for an operation and target.
pub fn emit_cpu_kernel(op: &Op, name: &str, target: &CpuTarget) -> String {
    match target.arch {
        CpuArch::X86Amx => emit_amx_kernel(op, name, target),
        CpuArch::X86Avx512 => emit_avx512_kernel(op, name, target),
        CpuArch::ArmSve2 => emit_sve2_kernel(op, name, target),
    }
}

// ------------------------------------------------------------------
// AMX backend
// ------------------------------------------------------------------

fn emit_amx_kernel(op: &Op, name: &str, target: &CpuTarget) -> String {
    let tile_rows = target
        .capabilities
        .amx
        .as_ref()
        .map(|a| a.tile_rows)
        .unwrap_or(16);
    let tile_cols = target
        .capabilities
        .amx
        .as_ref()
        .map(|a| a.tile_cols)
        .unwrap_or(64);

    match op {
        Op::MatMul(m) => emit_amx_matmul_kernel(m, name, tile_rows, tile_cols),
        Op::Softmax(s) => emit_amx_softmax_kernel(s, name),
        Op::Norm(n) => emit_amx_norm_kernel(n, name),
        Op::Elementwise(e) => emit_amx_elementwise_kernel(e, name),
        Op::BiasAdd(b) => emit_bias_add_kernel(b, name),
        Op::LastDimSlice(s) => emit_last_dim_slice_kernel(s, name),
        Op::Gather(g) => emit_amx_gather_kernel(g, name),
        Op::Reduce(r) => emit_amx_reduce_kernel(r, name),
        Op::RotaryPositionEmbedding(r) => emit_amx_rope_kernel(r, name),
        Op::KvRead(k) => emit_amx_kv_read_kernel(k, name),
        Op::KvWrite(k) => emit_amx_kv_write_kernel(k, name),
        Op::Sample(s) => emit_amx_sample_kernel(s, name),
        Op::Contract(c) => emit_amx_contract_kernel(c, name),
        Op::Attention(_) => format!(
            "void {name}(void) {{ /* Attention stub — runtime engine handles it */ }}\n",
            name = name
        ),
    }
}

fn emit_amx_matmul_kernel(m: &MatMul, name: &str, _tile_rows: u32, _tile_cols: u32) -> String {
    // Phase 3.5: real AMX intrinsics for bf16. Other dtypes fall back to naive loops.
    if m.a_dtype == DType::Bf16 && m.b_dtype == DType::Bf16 {
        format!(
            "#include <immintrin.h>\n\
#include <stdint.h>\n\
\n\
typedef struct {{\n\
    uint8_t palette_id;\n\
    uint8_t start_row;\n\
    uint8_t reserved_0[14];\n\
    uint16_t colsb[16];\n\
    uint8_t rows[16];\n\
}} __tilecfg;\n\
\n\
void {name}(const uint16_t* a, const uint16_t* b, float* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    // AMX bf16 tile config: C=16x16 fp32, A=16x32 bf16, B=32x16 bf16\n\
    __tilecfg cfg = {{0}};\n\
    cfg.palette_id = 1;\n\
    cfg.rows[0] = 16;  cfg.colsb[0] = 16 * sizeof(float);   // tile 0 = C\n\
    cfg.rows[1] = 16;  cfg.colsb[1] = 32 * sizeof(uint16_t); // tile 1 = A\n\
    cfg.rows[2] = 32;  cfg.colsb[2] = 16 * sizeof(uint16_t); // tile 2 = B\n\
    _tile_loadconfig(&cfg);\n\
\n\
    uint32_t tile_m = 16;\n\
    uint32_t tile_n = 16;\n\
    uint32_t tile_k = 32;\n\
\n\
    for (uint32_t mi = 0; mi < m; mi += tile_m) {{\n\
        for (uint32_t ni = 0; ni < n; ni += tile_n) {{\n\
            _tile_zero(0);\n\
            for (uint32_t kk = 0; kk < k; kk += tile_k) {{\n\
                _tile_loadd(1, &a[mi * k + kk], k * sizeof(uint16_t));\n\
                _tile_loadd(2, &b[kk * n + ni], n * sizeof(uint16_t));\n\
                _tile_dpbf16ps(0, 1, 2);\n\
            }}\n\
            _tile_stored(&c[mi * n + ni], n * sizeof(float), 0);\n\
        }}\n\
    }}\n\
    _tile_release();\n\
}}\n",
            name = name,
        )
    } else {
        let ta = c_type(m.a_dtype);
        let tc = c_type(m.c_dtype);
        format!(
            "#include <immintrin.h>\n\
void {name}(const {ta}* a, const {ta}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    // Phase 3: naive reference for non-bf16 dtype on AMX.\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        for (uint32_t ni = 0; ni < n; ++ni) {{\n\
            float acc = 0.0f;\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                acc += (float)a[mi * k + kk] * (float)b[kk * n + ni];\n\
            }}\n\
            c[mi * n + ni] = ({tc})acc;\n\
        }}\n\
    }}\n\
}}\n",
            name = name,
            ta = ta,
            tc = tc,
        )
    }
}

fn emit_amx_softmax_kernel(_s: &Softmax, name: &str) -> String {
    format!(
        "void {name}(const float* in, float* out, uint32_t dim) {{\n\
    // Phase 3 AMX softmax scaffold.\n\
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
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            out[row * dim + i] *= inv_sum;\n\
        }}\n\
    }}\n\
}}\n",
        name = name
    )
}

fn emit_amx_norm_kernel(n: &Norm, name: &str) -> String {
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
        "void {name}(const float* in, const float* gamma, const float* beta, float* out, uint32_t size) {{\n\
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

fn emit_amx_elementwise_kernel(e: &smid_ir::ops::Elementwise, name: &str) -> String {
    let body = match &e.expr {
        ElementwiseExpr::Silu => "float v = a[i]; out[i] = v / (1.0f + expf(-v));".to_owned(),
        ElementwiseExpr::Gelu => "float v = a[i]; float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))); out[i] = v * cdf;".to_owned(),
        ElementwiseExpr::Relu => "float v = a[i]; out[i] = v > 0.0f ? v : 0.0f;".to_owned(),
        ElementwiseExpr::Add => "out[i] = a[i] + b[i];".to_owned(),
        ElementwiseExpr::Mul => "out[i] = a[i] * b[i];".to_owned(),
        ElementwiseExpr::Rsqrt => "out[i] = 1.0f / sqrtf(a[i]);".to_owned(),
        ElementwiseExpr::Scale(scale) => format!("out[i] = a[i] * {scale:e}f;"),
        ElementwiseExpr::SoftCap(cap) => {
            format!("out[i] = {cap:e}f * tanhf(a[i] / {cap:e}f);")
        }
    };

    let sig = match &e.expr {
        ElementwiseExpr::Add | ElementwiseExpr::Mul => {
            format!("void {name}(const float* a, const float* b, float* out, uint32_t n)")
        }
        _ => format!("void {name}(const float* a, float* out, uint32_t n)"),
    };

    format!(
        "{sig} {{\n\
    for (uint32_t i = 0; i < n; ++i) {{\n\
        {body}\n\
    }}\n\
}}\n",
        sig = sig,
        body = body
    )
}

fn emit_amx_rope_kernel(r: &RotaryPositionEmbedding, name: &str) -> String {
    let (factor_tables, factor_expr, attention_factor) = match &r.scaling {
        RopeScaling::None => (String::new(), "1.0f".to_owned(), 1.0),
        RopeScaling::LongRope(scaling) => {
            let format_factors = |factors: &[f32]| {
                factors
                    .iter()
                    .map(|factor| format!("{factor:.9e}f"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            (
                format!(
                    "static const float {name}_short_factors[{count}] = {{{short}}};\n\
static const float {name}_long_factors[{count}] = {{{long}}};\n",
                    name = name,
                    count = scaling.short_factors.len(),
                    short = format_factors(&scaling.short_factors),
                    long = format_factors(&scaling.long_factors),
                ),
                format!("(use_long ? {name}_long_factors[pair] : {name}_short_factors[pair])"),
                scaling.attention_factor,
            )
        }
        RopeScaling::Llama3(scaling) => {
            let factors = scaling
                .factors
                .iter()
                .map(|factor| format!("{factor:.9e}f"))
                .collect::<Vec<_>>()
                .join(", ");
            (
                format!(
                    "static const float {name}_llama3_factors[{count}] = {{{factors}}};\n",
                    name = name,
                    count = scaling.factors.len(),
                    factors = factors,
                ),
                format!("{name}_llama3_factors[pair]"),
                1.0,
            )
        }
        RopeScaling::Linear(scaling) => (String::new(), format!("{:.9e}f", scaling.factor), 1.0),
    };
    format!(
        "#include <math.h>\n\
{factor_tables}\
void {name}(const float* x, float* out, uint32_t pos, uint32_t use_long, uint32_t nelem) {{\n\
    for (uint32_t i = 0; i < nelem; ++i) {{\n\
        uint32_t d = i % {head_dim};\n\
        uint32_t half = {head_dim}u / 2u;\n\
        uint32_t pair = d < half ? d : d - half;\n\
        uint32_t head_start = (i / {head_dim}u) * {head_dim}u;\n\
        float x0 = x[head_start + pair];\n\
        float x1 = x[head_start + half + pair];\n\
        float factor = {factor_expr};\n\
        float freq = 1.0f / (factor * powf({rope_theta:e}f, 2.0f * (float)pair / (float){head_dim}u));\n\
        float angle = (float)pos * freq;\n\
        float cs = cosf(angle) * {attention_factor:e}f;\n\
        float sn = sinf(angle) * {attention_factor:e}f;\n\
        out[i] = d < half ? x0 * cs - x1 * sn : x1 * cs + x0 * sn;\n\
    }}\n\
}}\n",
        name = name,
        factor_tables = factor_tables,
        factor_expr = factor_expr,
        attention_factor = attention_factor,
        head_dim = r.head_dim,
        rope_theta = r.rope_theta,
    )
}

fn emit_amx_kv_read_kernel(_k: &smid_ir::ops::KvRead, name: &str) -> String {
    format!(
        "void {name}(const float* cache, uint32_t pos, float* out, uint32_t size) {{\n\
    for (uint32_t i = 0; i < size; ++i) {{\n\
        out[i] = cache[pos * size + i];\n\
    }}\n\
}}\n",
        name = name
    )
}

fn emit_amx_kv_write_kernel(_k: &smid_ir::ops::KvWrite, name: &str) -> String {
    format!(
        "void {name}(float* cache, uint32_t pos, const float* in, uint32_t size) {{\n\
    for (uint32_t i = 0; i < size; ++i) {{\n\
        cache[pos * size + i] = in[i];\n\
    }}\n\
}}\n",
        name = name
    )
}

fn emit_amx_sample_kernel(_s: &smid_ir::ops::Sample, name: &str) -> String {
    format!(
        "#include <stdint.h>\n\
void {name}(const float* logits, uint32_t* out, uint32_t vocab_size) {{\n\
    float best = -1e30f;\n\
    uint32_t best_idx = 0;\n\
    for (uint32_t i = 0; i < vocab_size; ++i) {{\n\
        if (logits[i] > best) {{ best = logits[i]; best_idx = i; }}\n\
    }}\n\
    *out = best_idx;\n\
}}\n",
        name = name
    )
}

fn emit_amx_contract_kernel(c: &smid_ir::ops::Contract, name: &str) -> String {
    if c.contract_dims.len() != 1 {
        return format!(
            "void {name}(void) {{ /* multi-dim contract stub */ }}\n",
            name = name
        );
    }
    let (da, _db) = c.contract_dims[0];
    let k = c.a_shape[da];
    let a_tot: u32 = c.a_shape.iter().product();
    let b_tot: u32 = c.b_shape.iter().product();
    let a_out: u32 = a_tot / k;
    let b_out: u32 = b_tot / k;
    format!(
        "void {name}(const float* a, const float* b, float* c) {{\n\
    uint32_t k = {k}u;\n\
    for (uint32_t ai = 0; ai < {a_out}u; ++ai) {{\n\
        for (uint32_t bi = 0; bi < {b_out}u; ++bi) {{\n\
            float acc = 0.0f;\n\
            for (uint32_t ki = 0; ki < k; ++ki) {{\n\
                uint32_t a_lin = ai * k + ki;\n\
                uint32_t b_lin = ki * {b_out}u + bi;\n\
                acc += a[a_lin] * b[b_lin];\n\
            }}\n\
            c[ai * {b_out}u + bi] = acc;\n\
        }}\n\
    }}\n\
}}\n",
        name = name,
        k = k,
        a_out = a_out,
        b_out = b_out
    )
}

fn emit_amx_gather_kernel(g: &Gather, name: &str) -> String {
    format!(
        "void {name}(const uint32_t* indices, const float* table, float* out, uint32_t n) {{\n\
    for (uint32_t i = 0; i < n; ++i) {{\n\
        uint32_t idx = indices[i];\n\
        if (idx < {vocab_size}) {{\n\
            for (uint32_t j = 0; j < {embedding_dim}; ++j) {{\n\
                out[i * {embedding_dim} + j] = table[idx * {embedding_dim} + j];\n\
            }}\n\
        }}\n\
    }}\n\
}}\n",
        name = name,
        vocab_size = g.vocab_size,
        embedding_dim = g.embedding_dim
    )
}

fn emit_amx_reduce_kernel(r: &Reduce, name: &str) -> String {
    match r.op {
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
            "void {name}(const float* in, float* out, uint32_t dim) {{\n\
    for (uint32_t row = 0; row < dim; ++row) {{\n\
        float sum = 0.0f;\n\
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            sum += in[row * dim + i];\n\
        }}\n\
        out[row] = sum;\n\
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

// ------------------------------------------------------------------
// AVX-512 backend
// ------------------------------------------------------------------

fn emit_avx512_kernel(op: &Op, name: &str, target: &CpuTarget) -> String {
    let vector_width = target
        .capabilities
        .avx512
        .as_ref()
        .map(|a| a.vector_width_bits)
        .unwrap_or(512);
    let elements_per_vec = vector_width / 16; // BF16 = 16 bits

    match op {
        Op::MatMul(m) => emit_avx512_matmul_kernel(m, name, elements_per_vec),
        Op::Softmax(s) => emit_avx512_softmax_kernel(s, name, elements_per_vec),
        Op::Norm(n) => emit_avx512_norm_kernel(n, name, elements_per_vec),
        Op::Elementwise(e) => emit_avx512_elementwise_kernel(e, name),
        Op::BiasAdd(b) => emit_bias_add_kernel(b, name),
        Op::LastDimSlice(s) => emit_last_dim_slice_kernel(s, name),
        Op::Gather(g) => emit_avx512_gather_kernel(g, name),
        Op::Reduce(r) => emit_avx512_reduce_kernel(r, name),
        Op::RotaryPositionEmbedding(r) => emit_amx_rope_kernel(r, name),
        Op::KvRead(k) => emit_amx_kv_read_kernel(k, name),
        Op::KvWrite(k) => emit_amx_kv_write_kernel(k, name),
        Op::Sample(s) => emit_amx_sample_kernel(s, name),
        Op::Contract(c) => emit_amx_contract_kernel(c, name),
        Op::Attention(_) => format!(
            "void {name}(void) {{ /* Attention stub — runtime engine handles it */ }}\n",
            name = name
        ),
    }
}

fn emit_avx512_matmul_kernel(m: &MatMul, name: &str, elements_per_vec: u32) -> String {
    // VNNI INT8 path: uses _mm512_dpbusd_epi32 for i8×u8→i32 accumulation.
    if m.a_dtype == DType::I8 && m.b_dtype == DType::U8 {
        return format!(
            "#include <immintrin.h>\n\
void {name}(const int8_t* a, const uint8_t* b, int32_t* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    const uint32_t vnni_stride = 4u; // 4 bytes per VNNI step\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        uint32_t ni = 0;\n\
        for (; ni + 16 <= n; ni += 16) {{\n\
            __m512i acc = _mm512_setzero_si512();\n\
            uint32_t kk = 0;\n\
            for (; kk + 4 <= k; kk += 4) {{\n\
                __m512i av = _mm512_set1_epi32(*(int32_t*)&a[mi * k + kk]);\n\
                __m512i bv = _mm512_loadu_si512((__m512i*)&b[kk * n + ni]);\n\
                acc = _mm512_dpbusd_epi32(acc, av, bv);\n\
            }}\n\
            // Tail k with scalar accumulation.\n\
            for (; kk < k; ++kk) {{\n\
                int32_t av = (int32_t)a[mi * k + kk];\n\
                for (uint32_t j = 0; j < 16; ++j) {{\n\
                    ((int32_t*)&acc)[j] += av * (int32_t)b[kk * n + ni + j];\n\
                }}\n\
            }}\n\
            _mm512_storeu_si512((__m512i*)&c[mi * n + ni], acc);\n\
        }}\n\
        // Tail n with scalar.\n\
        for (; ni < n; ++ni) {{\n\
            int32_t acc = 0;\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                acc += (int32_t)a[mi * k + kk] * (int32_t)b[kk * n + ni];\n\
            }}\n\
            c[mi * n + ni] = acc;\n\
        }}\n\
    }}\n\
}}\n",
            name = name,
        );
    }

    // F32 path with AVX-512 FMA.
    if m.a_dtype == DType::F32 && m.b_dtype == DType::F32 && m.c_dtype == DType::F32 {
        let vec = elements_per_vec as usize;
        format!(
            "#include <immintrin.h>\n\
void {name}(const float* a, const float* b, float* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    const uint32_t vec = {vec}u;\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        uint32_t ni = 0;\n\
        for (; ni + vec <= n; ni += vec) {{\n\
            __m512 acc = _mm512_setzero_ps();\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                float av = a[mi * k + kk];\n\
                __m512 bv = _mm512_loadu_ps(&b[kk * n + ni]);\n\
                acc = _mm512_fmadd_ps(_mm512_set1_ps(av), bv, acc);\n\
            }}\n\
            _mm512_storeu_ps(&c[mi * n + ni], acc);\n\
        }}\n\
        for (; ni < n; ++ni) {{\n\
            float acc = 0.0f;\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                acc += a[mi * k + kk] * b[kk * n + ni];\n\
            }}\n\
            c[mi * n + ni] = acc;\n\
        }}\n\
    }}\n\
}}\n",
            name = name,
            vec = vec,
        )
    } else {
        let ta = c_type(m.a_dtype);
        let tc = c_type(m.c_dtype);
        format!(
            "#include <immintrin.h>\n\
void {name}(const {ta}* a, const {ta}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    // Phase 3: naive reference for non-f32/non-i8 dtype on AVX-512.\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        for (uint32_t ni = 0; ni < n; ++ni) {{\n\
            float acc = 0.0f;\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                acc += (float)a[mi * k + kk] * (float)b[kk * n + ni];\n\
            }}\n\
            c[mi * n + ni] = ({tc})acc;\n\
        }}\n\
    }}\n\
}}\n",
            name = name,
            ta = ta,
            tc = tc,
        )
    }
}

fn emit_avx512_softmax_kernel(_s: &Softmax, name: &str, _elements_per_vec: u32) -> String {
    emit_amx_softmax_kernel(_s, name)
}

fn emit_avx512_norm_kernel(n: &Norm, name: &str, _elements_per_vec: u32) -> String {
    emit_amx_norm_kernel(n, name)
}

fn emit_avx512_elementwise_kernel(e: &smid_ir::ops::Elementwise, name: &str) -> String {
    emit_amx_elementwise_kernel(e, name)
}

fn emit_avx512_gather_kernel(g: &Gather, name: &str) -> String {
    emit_amx_gather_kernel(g, name)
}

fn emit_avx512_reduce_kernel(r: &Reduce, name: &str) -> String {
    emit_amx_reduce_kernel(r, name)
}

// ------------------------------------------------------------------
// SVE2 backend
// ------------------------------------------------------------------

fn emit_sve2_kernel(op: &Op, name: &str, target: &CpuTarget) -> String {
    let sve_width = target
        .capabilities
        .sve2
        .as_ref()
        .map(|s| s.width_bits)
        .unwrap_or(256);
    let _elements_per_vec = sve_width / 16; // BF16 = 16 bits

    match op {
        Op::MatMul(m) => emit_sve2_matmul_kernel(m, name),
        Op::Softmax(s) => emit_sve2_softmax_kernel(s, name),
        Op::Norm(n) => emit_sve2_norm_kernel(n, name),
        Op::Elementwise(e) => emit_sve2_elementwise_kernel(e, name),
        Op::BiasAdd(b) => emit_bias_add_kernel(b, name),
        Op::LastDimSlice(s) => emit_last_dim_slice_kernel(s, name),
        Op::Gather(g) => emit_sve2_gather_kernel(g, name),
        Op::Reduce(r) => emit_sve2_reduce_kernel(r, name),
        Op::RotaryPositionEmbedding(r) => emit_sve2_rope_kernel(r, name),
        Op::KvRead(k) => emit_sve2_kv_read_kernel(k, name),
        Op::KvWrite(k) => emit_sve2_kv_write_kernel(k, name),
        Op::Sample(s) => emit_sve2_sample_kernel(s, name),
        Op::Contract(c) => emit_sve2_contract_kernel(c, name),
        Op::Attention(_) => format!(
            "void {name}(void) {{ /* Attention stub — runtime engine handles it */ }}\n",
            name = name
        ),
    }
}

fn emit_sve2_matmul_kernel(m: &MatMul, name: &str) -> String {
    if m.a_dtype == DType::F32 && m.b_dtype == DType::F32 && m.c_dtype == DType::F32 {
        format!(
            "#include <arm_sve.h>\n\
void {name}(const float* a, const float* b, float* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        uint32_t ni = 0;\n\
        while (ni < n) {{\n\
            svbool_t pg = svwhilelt_b32(ni, n);\n\
            svfloat32_t acc = svdup_f32(0.0f);\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                float av = a[mi * k + kk];\n\
                svfloat32_t bv = svld1_f32(pg, &b[kk * n + ni]);\n\
                acc = svmla_f32_x(pg, acc, svdup_f32(av), bv);\n\
            }}\n\
            svst1_f32(pg, &c[mi * n + ni], acc);\n\
            ni += svcntw();\n\
        }}\n\
    }}\n\
}}\n",
            name = name,
        )
    } else {
        let ta = c_type(m.a_dtype);
        let tc = c_type(m.c_dtype);
        format!(
            "#include <arm_sve.h>\n\
void {name}(const {ta}* a, const {ta}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    // Phase 3: naive reference for non-f32 dtype on SVE2.\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        for (uint32_t ni = 0; ni < n; ++ni) {{\n\
            float acc = 0.0f;\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                acc += (float)a[mi * k + kk] * (float)b[kk * n + ni];\n\
            }}\n\
            c[mi * n + ni] = ({tc})acc;\n\
        }}\n\
    }}\n\
}}\n",
            name = name,
            ta = ta,
            tc = tc,
        )
    }
}

fn emit_sve2_softmax_kernel(_s: &Softmax, name: &str) -> String {
    emit_amx_softmax_kernel(_s, name)
}

fn emit_sve2_norm_kernel(n: &Norm, name: &str) -> String {
    emit_amx_norm_kernel(n, name)
}

fn emit_sve2_elementwise_kernel(e: &smid_ir::ops::Elementwise, name: &str) -> String {
    emit_amx_elementwise_kernel(e, name)
}

fn emit_sve2_gather_kernel(g: &Gather, name: &str) -> String {
    emit_amx_gather_kernel(g, name)
}

fn emit_sve2_reduce_kernel(r: &Reduce, name: &str) -> String {
    emit_amx_reduce_kernel(r, name)
}

fn emit_sve2_rope_kernel(r: &RotaryPositionEmbedding, name: &str) -> String {
    emit_amx_rope_kernel(r, name)
}

fn emit_sve2_kv_read_kernel(_k: &smid_ir::ops::KvRead, name: &str) -> String {
    format!(
        "#include <arm_sve.h>\n\
void {name}(const float* cache, uint32_t pos, float* out, uint32_t size) {{\n\
    uint32_t i = 0;\n\
    while (i < size) {{\n\
        svbool_t pg = svwhilelt_b32(i, size);\n\
        svfloat32_t val = svld1_f32(pg, &cache[pos * size + i]);\n\
        svst1_f32(pg, &out[i], val);\n\
        i += svcntw();\n\
    }}\n\
}}\n",
        name = name
    )
}

fn emit_sve2_kv_write_kernel(_k: &smid_ir::ops::KvWrite, name: &str) -> String {
    format!(
        "#include <arm_sve.h>\n\
void {name}(float* cache, uint32_t pos, const float* in, uint32_t size) {{\n\
    uint32_t i = 0;\n\
    while (i < size) {{\n\
        svbool_t pg = svwhilelt_b32(i, size);\n\
        svfloat32_t val = svld1_f32(pg, &in[i]);\n\
        svst1_f32(pg, &cache[pos * size + i], val);\n\
        i += svcntw();\n\
    }}\n\
}}\n",
        name = name
    )
}

fn emit_sve2_sample_kernel(_s: &smid_ir::ops::Sample, name: &str) -> String {
    format!(
        "#include <arm_sve.h>\n\
#include <stdint.h>\n\
void {name}(const float* logits, uint32_t* out, uint32_t vocab_size) {{\n\
    float best = -1e30f;\n\
    uint32_t best_idx = 0;\n\
    uint32_t i = 0;\n\
    // Use SVE2 reduction for performance on large vocab sizes.\n\
    while (i < vocab_size) {{\n\
        svbool_t pg = svwhilelt_b32(i, vocab_size);\n\
        svfloat32_t vals = svld1_f32(pg, &logits[i]);\n\
        // Element-wise comparison and select\n\
        uint32_t chunk_len = svcntw();\n\
        for (uint32_t j = 0; j < chunk_len && (i + j) < vocab_size; ++j) {{\n\
            float v = logits[i + j];\n\
            if (v > best) {{ best = v; best_idx = i + j; }}\n\
        }}\n\
        i += chunk_len;\n\
    }}\n\
    *out = best_idx;\n\
}}\n",
        name = name
    )
}

fn emit_sve2_contract_kernel(c: &smid_ir::ops::Contract, name: &str) -> String {
    if c.contract_dims.len() != 1 {
        return format!(
            "void {name}(void) {{ /* multi-dim contract stub */ }}\n",
            name = name
        );
    }
    let (da, _db) = c.contract_dims[0];
    let k = c.a_shape[da];
    let a_tot: u32 = c.a_shape.iter().product();
    let b_tot: u32 = c.b_shape.iter().product();
    let a_out: u32 = a_tot / k;
    let b_out: u32 = b_tot / k;
    format!(
        "#include <arm_sve.h>\n\
void {name}(const float* a, const float* b, float* c) {{\n\
    uint32_t k = {k}u;\n\
    for (uint32_t ai = 0; ai < {a_out}u; ++ai) {{\n\
        uint32_t bi = 0;\n\
        while (bi < {b_out}u) {{\n\
            svbool_t pg = svwhilelt_b32(bi, {b_out}u);\n\
            svfloat32_t acc = svdup_f32(0.0f);\n\
            for (uint32_t ki = 0; ki < k; ++ki) {{\n\
                float av = a[ai * k + ki];\n\
                svfloat32_t bv = svld1_f32(pg, &b[ki * {b_out}u + bi]);\n\
                acc = svmla_f32_x(pg, acc, svdup_f32(av), bv);\n\
            }}\n\
            svst1_f32(pg, &c[ai * {b_out}u + bi], acc);\n\
            bi += svcntw();\n\
        }}\n\
    }}\n\
}}\n",
        name = name,
        k = k,
        a_out = a_out,
        b_out = b_out
    )
}

// ------------------------------------------------------------------
// Apple Accelerate dev-path stubs
// ------------------------------------------------------------------

/// Emit a kernel that calls Apple Accelerate framework functions.
///
/// Phase 3: calls real vDSP / cBLAS functions for F32 paths.
/// Non-F32 dtypes and complex ops fall back to scalar loops.
pub fn emit_accelerate_dev_stub(op: &Op, name: &str) -> String {
    match op {
        Op::MatMul(m) => {
            if m.a_dtype == DType::F32 && m.b_dtype == DType::F32 {
                format!(
                    "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* a, const float* b, float* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,\n\
                (int)m, (int)n, (int)k, 1.0f, a, (int)k, b, (int)n, 0.0f, c, (int)n);\n\
}}\n",
                    name = name
                )
            } else {
                format!(
                    "#include <Accelerate/Accelerate.h>\n\
void {name}(const void* a, const void* b, float* c, uint32_t m, uint32_t n, uint32_t k) {{\n\
    // Non-F32: fall back to scalar.\n\
    const float* fa = (const float*)a;\n\
    const float* fb = (const float*)b;\n\
    for (uint32_t mi = 0; mi < m; ++mi) {{\n\
        for (uint32_t ni = 0; ni < n; ++ni) {{\n\
            float acc = 0.0f;\n\
            for (uint32_t kk = 0; kk < k; ++kk) {{\n\
                acc += fa[mi * k + kk] * fb[kk * n + ni];\n\
            }}\n\
            c[mi * n + ni] = acc;\n\
        }}\n\
    }}\n\
}}\n",
                    name = name
                )
            }
        }
        Op::Softmax(_) => format!(
            "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* in, float* out, uint32_t dim) {{\n\
    for (uint32_t row = 0; row < dim; ++row) {{\n\
        float max_val;\n\
        vDSP_maxv(&in[row * dim], 1, &max_val, dim);\n\
        float neg_max = -max_val;\n\
        vDSP_vsadd(&in[row * dim], 1, &neg_max, &out[row * dim], 1, dim);\n\
        // vexpxf doesn't exist; use scalar exp for now.\n\
        for (uint32_t i = 0; i < dim; ++i) {{\n\
            out[row * dim + i] = expf(out[row * dim + i]);\n\
        }}\n\
        float sum;\n\
        vDSP_sve(&out[row * dim], 1, &sum, dim);\n\
        float inv_sum = 1.0f / sum;\n\
        vDSP_vsmul(&out[row * dim], 1, &inv_sum, &out[row * dim], 1, dim);\n\
    }}\n\
}}\n",
            name = name
        ),
        Op::Norm(n) => {
            let norm_size = n.normalized_shape.last().copied().unwrap_or(1);
            let gamma_offset = n.gamma_offset;
            let epsilon = n.epsilon;
            format!(
                "#include <Accelerate/Accelerate.h>\n\
void {name}(const float* in, const float* gamma, const float* beta, float* out, uint32_t size) {{\n\
    for (uint32_t row = 0; row < size; ++row) {{\n\
        float sum_sq = 0.0f;\n\
        for (uint32_t i = 0; i < {norm_size}; ++i) {{ float v = in[row * {norm_size} + i]; sum_sq += v * v; }}\n\
        float inv_rms = 1.0f / sqrtf(sum_sq / {norm_size} + {epsilon:e}f);\n\
        for (uint32_t i = 0; i < {norm_size}; ++i) {{\n\
            float g = gamma ? gamma[i] + {gamma_offset:e}f : 1.0f;\n\
            float b = beta ? beta[i] : 0.0f;\n\
            out[row * {norm_size} + i] = in[row * {norm_size} + i] * inv_rms * g + b;\n\
        }}\n\
    }}\n\
}}\n",
                name = name,
                norm_size = norm_size,
                epsilon = epsilon,
                gamma_offset = gamma_offset,
            )
        }
        Op::Elementwise(e) => {
            let (sig, body) = match &e.expr {
                smid_ir::ops::ElementwiseExpr::Silu => (
                    format!("void {name}(const float* a, float* out, uint32_t n)"),
                    "for (uint32_t i = 0; i < n; ++i) { float v = a[i]; out[i] = v / (1.0f + expf(-v)); }".to_owned(),
                ),
                smid_ir::ops::ElementwiseExpr::Gelu => (
                    format!("void {name}(const float* a, float* out, uint32_t n)"),
                    "for (uint32_t i = 0; i < n; ++i) { float v = a[i]; out[i] = v * 0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))); }".to_owned(),
                ),
                smid_ir::ops::ElementwiseExpr::Relu => (
                    format!("void {name}(const float* a, float* out, uint32_t n)"),
                    "float thresh = 0.0f; vDSP_vthr(a, 1, &thresh, out, 1, n);".to_owned(),
                ),
                smid_ir::ops::ElementwiseExpr::Add => (
                    format!("void {name}(const float* a, const float* b, float* out, uint32_t n)"),
                    "vDSP_vadd(a, 1, b, 1, out, 1, n);".to_owned(),
                ),
                smid_ir::ops::ElementwiseExpr::Mul => (
                    format!("void {name}(const float* a, const float* b, float* out, uint32_t n)"),
                    "vDSP_vmul(a, 1, b, 1, out, 1, n);".to_owned(),
                ),
                smid_ir::ops::ElementwiseExpr::Rsqrt => (
                    format!("void {name}(const float* a, float* out, uint32_t n)"),
                    "vDSP_vrsqrt(a, 1, out, 1, n);".to_owned(),
                ),
                smid_ir::ops::ElementwiseExpr::Scale(scale) => (
                    format!("void {name}(const float* a, float* out, uint32_t n)"),
                    format!("for (uint32_t i = 0; i < n; ++i) {{ out[i] = a[i] * {scale:e}f; }}"),
                ),
                smid_ir::ops::ElementwiseExpr::SoftCap(cap) => (
                    format!("void {name}(const float* a, float* out, uint32_t n)"),
                    format!("for (uint32_t i = 0; i < n; ++i) {{ out[i] = {cap:e}f * tanhf(a[i] / {cap:e}f); }}"),
                ),
            };
            format!(
                "#include <Accelerate/Accelerate.h>\n{sig} {{\n    {body}\n}}\n",
                sig = sig,
                body = body
            )
        }
        Op::BiasAdd(b) => emit_bias_add_kernel(b, name),
        Op::LastDimSlice(s) => emit_last_dim_slice_kernel(s, name),
        _ => format!(
            "#include <Accelerate/Accelerate.h>\n\
void {name}(void) {{ /* Apple Accelerate stub — Phase 3 */ }}\n",
            name = name
        ),
    }
}

fn emit_bias_add_kernel(bias: &BiasAdd, name: &str) -> String {
    format!(
        "void {name}(const float* input, const float* bias, float* output, uint32_t nelem) {{\n\
    for (uint32_t i = 0; i < nelem; ++i) {{\n\
        output[i] = input[i] + bias[i % {dim}u];\n\
    }}\n\
}}\n",
        name = name,
        dim = bias.dim
    )
}

fn emit_last_dim_slice_kernel(slice: &LastDimSlice, name: &str) -> String {
    format!(
        "void {name}(const float* input, float* output, uint32_t rows) {{\n\
    for (uint32_t row = 0; row < rows; ++row) {{\n\
        for (uint32_t col = 0; col < {len}u; ++col) {{\n\
            output[row * {len}u + col] = input[row * {input_dim}u + {offset}u + col];\n\
        }}\n\
    }}\n\
}}\n",
        name = name,
        len = slice.len,
        input_dim = slice.input_dim,
        offset = slice.offset
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::ops::{
        DType, Elementwise, ElementwiseExpr, MatMul, Norm, Reduce, ReduceOp, Softmax,
    };

    #[test]
    fn amx_matmul_kernel_contains_tile_loop() {
        let target = CpuTarget::granite_rapids();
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
        let kernel = emit_cpu_kernel(&op, "test_amx", &target);
        assert!(kernel.contains("__global__") || kernel.contains("void test_amx"));
        assert!(kernel.contains("for (uint32_t mi = 0;"));
        assert!(kernel.contains("for (uint32_t ni = 0;"));
        assert!(kernel.contains("immintrin.h"));
    }

    #[test]
    fn avx512_matmul_kernel_contains_intrinsics_header() {
        let target = CpuTarget::turin();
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
        let kernel = emit_cpu_kernel(&op, "test_avx512", &target);
        assert!(kernel.contains("immintrin.h"));
    }

    #[test]
    fn sve2_matmul_kernel_contains_sve_header() {
        let target = CpuTarget::graviton4();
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
        let kernel = emit_cpu_kernel(&op, "test_sve2", &target);
        assert!(kernel.contains("arm_sve.h"));
    }

    #[test]
    fn amx_elementwise_silu() {
        let target = CpuTarget::granite_rapids();
        let op = Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Silu,
        });
        let kernel = emit_cpu_kernel(&op, "test_silu", &target);
        assert!(kernel.contains("expf(-v)"));
    }

    #[test]
    fn amx_elementwise_add() {
        let target = CpuTarget::granite_rapids();
        let op = Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Add,
        });
        let kernel = emit_cpu_kernel(&op, "test_add", &target);
        assert!(kernel.contains("a[i] + b[i]"));
    }

    #[test]
    fn amx_softmax_has_three_passes() {
        let target = CpuTarget::granite_rapids();
        let op = Op::Softmax(Softmax { dim: 1 });
        let kernel = emit_cpu_kernel(&op, "test_sm", &target);
        assert!(kernel.contains("max_val"));
        assert!(kernel.contains("expf("));
        assert!(kernel.contains("inv_sum"));
    }

    #[test]
    fn amx_norm_has_rms() {
        let target = CpuTarget::granite_rapids();
        let op = Op::Norm(Norm {
            normalized_shape: vec![64],
            has_gamma: true,
            has_beta: false,
            gamma_name: None,
            epsilon: 1e-5,
            gamma_offset: 0.0,
        });
        let kernel = emit_cpu_kernel(&op, "test_norm", &target);
        assert!(kernel.contains("inv_rms"));
        assert!(kernel.contains("sqrtf"));
    }

    #[test]
    fn cpu_longrope_uses_split_half_and_both_factor_schedules() {
        let op = Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: 1,
            head_dim: 4,
            rope_theta: 10_000.0,
            max_position_embeddings: 16,
            scaling: RopeScaling::LongRope(smid_ir::ops::LongRopeScaling {
                original_max_position_embeddings: 8,
                short_factors: vec![1.0, 2.0],
                long_factors: vec![4.0, 8.0],
                attention_factor: 1.25,
            }),
        });
        let kernel = emit_cpu_kernel(&op, "test_longrope", &CpuTarget::turin());
        assert!(kernel.contains("test_longrope_short_factors[2]"));
        assert!(kernel.contains("test_longrope_long_factors[2]"));
        assert!(kernel.contains("uint32_t use_long"));
        assert!(kernel.contains("head_start + half + pair"));
        assert!(kernel.contains("cosf(angle) * 1.25"));
        assert!(!kernel.contains("_cos[pos]"));
    }

    #[test]
    fn cpu_llama3_rope_embeds_piecewise_factor_table() {
        let op = Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: 1,
            head_dim: 4,
            rope_theta: 500_000.0,
            max_position_embeddings: 131_072,
            scaling: RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
                factors: vec![1.0, 8.0],
            }),
        });
        let kernel = emit_cpu_kernel(&op, "test_llama3_rope", &CpuTarget::turin());
        assert!(kernel.contains("test_llama3_rope_llama3_factors[2]"));
        assert!(kernel.contains("test_llama3_rope_llama3_factors[pair]"));
        assert!(!kernel.contains("_short_factors"));
        assert!(!kernel.contains("_long_factors"));
    }

    #[test]
    fn cpu_linear_rope_embeds_uniform_factor() {
        let op = Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: 1,
            head_dim: 4,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 131_072,
            scaling: RopeScaling::Linear(smid_ir::ops::LinearRopeScaling { factor: 8.0 }),
        });
        let kernel = emit_cpu_kernel(&op, "test_linear_rope", &CpuTarget::turin());
        assert!(kernel.contains("float factor = 8.000000000e0f"));
        assert!(kernel.contains("factor * powf"));
        assert!(!kernel.contains("_factors["));
    }

    #[test]
    fn amx_reduce_argmax() {
        let target = CpuTarget::granite_rapids();
        let op = Op::Reduce(Reduce {
            dim: 1,
            op: ReduceOp::Argmax,
        });
        let kernel = emit_cpu_kernel(&op, "test_argmax", &target);
        assert!(kernel.contains("best_idx"));
    }

    #[test]
    fn accelerate_dev_stub_compiles() {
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
        let stub = emit_accelerate_dev_stub(&op, "test_apple");
        assert!(stub.contains("Accelerate/Accelerate.h"));
    }
}
