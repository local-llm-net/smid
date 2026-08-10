//! CUDA kernel templates for exact operations.
//!
//! Phase 1 emits real but simple kernels — correctness first, optimization later.
//! These are naive reference implementations, not CUTLASS-tuned. They prove the
//! codegen → nvcc → cubin → runtime pipeline end-to-end.

use smid_ir::ops::{
    Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, Gather, KvRead, KvWrite, LastDimSlice,
    MatMul, Norm, Op, Reduce, ReduceOp, RopeScaling, RotaryPositionEmbedding, Sample, Softmax,
};

/// Map a `DType` to its CUDA C type name.
fn cuda_type(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "float",
        DType::F16 => "__half",
        DType::Bf16 => "__nv_bfloat16",
        DType::F8e4m3 => "__nv_fp8_e4m3",
        DType::F8e5m2 => "__nv_fp8_e5m2",
        DType::I32 => "int32_t",
        DType::I8 => "int8_t",
        DType::U8 => "uint8_t",
    }
}

/// Emit the body of a CUDA kernel for an operation.
pub fn emit_kernel_body(op: &Op, name: &str) -> String {
    emit_kernel_body_with_weights(op, name, None)
}

/// Emit the body of a CUDA kernel, optionally with constant-folded weights.
///
/// `weight_data` is the B matrix for `MatMul` when `b_is_weight` is true.
/// If provided, the kernel embeds the weight as a `__constant__` array
/// and only takes A and C as arguments.
pub fn emit_kernel_body_with_weights(op: &Op, name: &str, weight_data: Option<&[f32]>) -> String {
    match op {
        Op::MatMul(m) if m.b_is_weight && weight_data.is_some() => {
            let data = weight_data.unwrap();
            let rows = m.k as usize;
            let cols = m.n as usize;
            emit_constant_folded_matmul_kernel(data, rows, cols, m.a_dtype, m.c_dtype, name)
        }
        Op::MatMul(m) => emit_matmul_kernel(m, name),
        Op::Softmax(s) => emit_softmax_kernel(s, name),
        Op::Norm(n) => emit_norm_kernel(n, name),
        Op::Elementwise(e) => emit_elementwise_kernel(e, name),
        Op::BiasAdd(b) => emit_bias_add_kernel(b, name),
        Op::LastDimSlice(s) => emit_last_dim_slice_kernel(s, name),
        Op::Gather(g) => emit_gather_kernel(g, name),
        Op::Reduce(r) => emit_reduce_kernel(r, name),
        Op::KvRead(k) => emit_kv_read_kernel(k, name),
        Op::KvWrite(k) => emit_kv_write_kernel(k, name),
        Op::Sample(s) => emit_sample_kernel(s, name),
        Op::Contract(c) => emit_contract_kernel(c, name),
        Op::RotaryPositionEmbedding(r) => emit_rope_kernel(r, name),
        Op::Attention(a) => emit_attention_kernel(a, name),
    }
}

fn emit_bias_add_kernel(bias: &BiasAdd, name: &str) -> String {
    format!(
        "__global__ void {name}(const float* input, const float* bias, float* output, uint32_t nelem) {{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nelem) output[i] = input[i] + bias[i % {dim}u];
}}\n",
        name = name,
        dim = bias.dim
    )
}

fn emit_last_dim_slice_kernel(slice: &LastDimSlice, name: &str) -> String {
    format!(
        "__global__ void {name}(const float* input, float* output, uint32_t rows) {{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nelem = rows * {len}u;
    if (i < nelem) {{
        uint32_t row = i / {len}u;
        uint32_t col = i % {len}u;
        output[i] = input[row * {input_dim}u + {offset}u + col];
    }}
}}\n",
        name = name,
        len = slice.len,
        input_dim = slice.input_dim,
        offset = slice.offset
    )
}

/// Minimum dimension for WMMA tensor cores.
const WMMA_TILE: u32 = 16;

/// Output rows computed by one BF16 GEMV block (one warp per output).
pub const BF16_GEMV_WARPS_PER_BLOCK: u32 = 8;
/// Threads in one BF16 GEMV block.
pub const BF16_GEMV_THREADS_PER_BLOCK: u32 = BF16_GEMV_WARPS_PER_BLOCK * 32;
/// Default output-column WMMA tiles packed into one block so they reuse the
/// converted 16x16 activation tile.
pub const BF16_WMMA_DEFAULT_WARPS_PER_BLOCK: u32 = 8;

fn parse_bf16_wmma_warps_per_block(value: Option<&str>) -> u32 {
    value
        .and_then(|raw| raw.parse::<u32>().ok())
        .filter(|warps| matches!(warps, 1 | 2 | 4 | 8))
        .unwrap_or(BF16_WMMA_DEFAULT_WARPS_PER_BLOCK)
}

/// Runtime-selected output-column WMMA tiles per block. Code generation and
/// launch geometry call this same helper, so one portable binary can compile
/// 1/2/4/8-warp occupancy candidates on the target GPU without separate
/// artifacts. Invalid overrides retain the validated eight-warp default.
pub fn bf16_wmma_warps_per_block() -> u32 {
    static SELECTED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SELECTED.get_or_init(|| {
        parse_bf16_wmma_warps_per_block(
            std::env::var("SMID_BF16_WMMA_WARPS_PER_BLOCK")
                .ok()
                .as_deref(),
        )
    })
}
/// F32 activation values staged cooperatively per K iteration.
pub const BF16_GEMV_K_TILE: u32 = BF16_GEMV_THREADS_PER_BLOCK;
/// Output rows/columns computed by one exact-quality BF16 prefill block.
pub const BF16_GEMM_OUTPUT_TILE: u32 = 32;
/// Threads per axis in one exact-quality BF16 prefill block.
pub const BF16_GEMM_THREADS_AXIS: u32 = 16;
/// K values staged per exact-quality BF16 prefill iteration.
pub const BF16_GEMM_K_TILE: u32 = BF16_GEMM_THREADS_AXIS;
/// Experimental exact-quality prefill tile that amortizes each pair of block
/// barriers across twice as much K work.
pub const BF16_GEMM_K_TILE_WIDE: u32 = 32;

/// Check whether a matmul should use the WMMA tensor-core path.
fn use_tensor_cores(m: u32, n: u32, k: u32, dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::Bf16)
        && m >= WMMA_TILE
        && n >= WMMA_TILE
        && k >= WMMA_TILE
        && m % WMMA_TILE == 0
        && n % WMMA_TILE == 0
        && k % WMMA_TILE == 0
}

fn emit_matmul_kernel(m: &MatMul, name: &str) -> String {
    let ta = cuda_type(m.a_dtype);
    let tb = cuda_type(m.b_dtype);
    let tc = cuda_type(m.c_dtype);
    let use_f16 = matches!(m.a_dtype, DType::F16)
        && matches!(m.b_dtype, DType::F16)
        && matches!(m.c_dtype, DType::F16);

    // Bf16-weight path: `(f32 a, bf16 w, f32 c)` — the engine's
    // memory-bandwidth optimisation for the m=1 decode matmul. Has
    // to short-circuit before the tensor-core check because that
    // path assumes `a` is the same dtype as `b`.
    //
    // Every promoted node also gets a `{name}_gemv` companion: one warp
    // cooperatively computes each decode output, making the HF `(n, k)`
    // weight-row reads contiguous instead of striding adjacent threads by
    // `k`. The runtime selects it only for small runtime M; larger prefills
    // retain the tiled fallback below. When n and k are both multiples of 16
    // we additionally emit `{name}_tc` for the opt-in WMMA path.
    if matches!(m.a_dtype, DType::F32)
        && matches!(m.b_dtype, DType::Bf16)
        && matches!(m.c_dtype, DType::F32)
    {
        let mut out = emit_matmul_bf16weight_kernel(m, name);
        let wide_name = format!("{name}_k32");
        out.push_str(&emit_matmul_bf16weight_kernel_with_k_tile(
            m,
            &wide_name,
            BF16_GEMM_K_TILE_WIDE,
        ));
        let gemv_name = format!("{name}_gemv");
        out.push_str(&emit_matmul_bf16weight_gemv_kernel(&gemv_name));
        if m.k % 2 == 0 {
            let packed_gemv_name = format!("{name}_gemv_packed");
            out.push_str(&emit_matmul_bf16weight_gemv_packed_kernel(
                &packed_gemv_name,
            ));
        }
        if m.n % 16 == 0 && m.k % 16 == 0 {
            let tc_name = format!("{name}_tc");
            out.push_str(&emit_matmul_bf16ab_tensorcore_kernel(
                m.m, m.n, m.k, &tc_name,
            ));
        }
        return out;
    }

    // Phase 1: use tensor cores for large, tile-aligned fp16/bf16 shapes.
    if use_tensor_cores(m.m, m.n, m.k, m.a_dtype) {
        return emit_matmul_tensorcore_kernel(m, name);
    }

    // Both branches compute `C = A @ W^T`, with `W` in HuggingFace
    // `(out_dim=n, in_dim=k)` row-major. Matches `run_matmul_xwt_cpu`
    // and the constant-folded path; same fix as the CPU reference,
    // applied here so the GPU kernel doesn't silently transpose
    // every projection.
    if use_f16 {
        format!(
            "__global__ void {name}(const {ta}* a, const {tb}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {{
        float acc = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {{
            float av = __half2float(a[row * k + i]);
            float bv = __half2float(b[col * k + i]);
            acc = fmaf(av, bv, acc);
        }}
        c[row * n + col] = __float2half(acc);
    }}
}}\n",
            name = name,
            ta = ta,
            tb = tb,
            tc = tc
        )
    } else {
        format!(
            "__global__ void {name}(const {ta}* a, const {tb}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {{
        float acc = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {{
            acc += (float)a[row * k + i] * (float)b[col * k + i];
        }}
        c[row * n + col] = ({tc})acc;
    }}
}}\n",
            name = name,
            ta = ta,
            tb = tb,
            tc = tc
        )
    }
}

/// Emit a matmul kernel with bf16 weights and f32 activations.
///
/// Signature: `(const float* a, const __nv_bfloat16* w, float* c, m, n, k)`.
/// Computes `C = A @ W^T` in HuggingFace `(out_dim=n, in_dim=k)` layout
/// (matches `run_matmul_xwt_cpu` and the f32 GPU kernel).
///
/// Why this exists: at decode time `m == 1`, so MatMul is bandwidth-
/// bound — the dominant cost is loading the weight matrix from HBM
/// through SM caches. Storing the weight as bf16 halves the bytes per
/// step at exact-equivalent precision for the projection (Llama-family
/// weights distribute well into bf16 range; observed max-abs ~10).
/// Activations stay f32 for now — converting them to bf16 adds a
/// separate dispatch and only pays off when the GEMM is *compute*
/// bound, which it isn't for `m == 1`.
///
/// For prefill/batches, a 16×16-thread block computes a 32×32 output tile.
/// Every thread owns four outputs while cooperatively staging 32×16 F32
/// activation and BF16 weight tiles. Each operand is reused across 32 outputs
/// instead of being reread independently by scalar threads. Accumulation still
/// visits K in increasing order with one FMA per element, preserving the
/// exact-quality weight-only policy.
pub fn emit_matmul_bf16weight_kernel(m: &MatMul, name: &str) -> String {
    emit_matmul_bf16weight_kernel_with_k_tile(m, name, BF16_GEMM_K_TILE)
}

/// Emit the exact BF16-weight SIMT kernel with a chosen K tile.
///
/// `k_tile` must be a multiple of the 16-thread block axis. Wider tiles load
/// multiple contiguous chunks per thread before each barrier, while the inner
/// loop retains ascending-K FMA order and therefore the weight-only precision
/// contract.
pub fn emit_matmul_bf16weight_kernel_with_k_tile(m: &MatMul, name: &str, k_tile: u32) -> String {
    assert!(
        k_tile >= BF16_GEMM_THREADS_AXIS && k_tile % BF16_GEMM_THREADS_AXIS == 0,
        "BF16 GEMM K tile must be a positive multiple of the thread axis"
    );
    let n = m.n;
    let k = m.k;
    // Decode-sized M uses the separate warp-GEMV companion before this
    // prefill/batched fallback is reached.
    let _ = (n, k);
    // `cuda_bf16.h` is included at the .cu file scope (see
    // `emitter.rs`) — must NOT be re-included inside the
    // `extern "C"` wrapper that surrounds every kernel, or nvcc
    // tries to give the C++ operator overloads C linkage and the
    // build fails.
    format!(
        "__global__ void {name}(const float* a, const __nv_bfloat16* w, float* c, uint32_t m, uint32_t n, uint32_t k) {{
    constexpr uint32_t OUT_TILE = {out_tile}u;
    constexpr uint32_t THREADS = {threads}u;
    constexpr uint32_t K_TILE = {k_tile}u;
    __shared__ float a_tile[OUT_TILE][K_TILE];
    // Padding removes the 4-way bank conflict from column-wise BF16 reads.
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
        uint32_t weight_col0 = blockIdx.x * OUT_TILE + ty;
        uint32_t weight_col1 = weight_col0 + THREADS;
        #pragma unroll
        for (uint32_t load_k = tx; load_k < K_TILE; load_k += THREADS) {{
            uint32_t operand_k = tile_k + load_k;
            a_tile[ty][load_k] = row0 < m && operand_k < k
                ? a[row0 * k + operand_k]
                : 0.0f;
            a_tile[ty + THREADS][load_k] = row1 < m && operand_k < k
                ? a[row1 * k + operand_k]
                : 0.0f;
            w_tile[ty][load_k] = weight_col0 < n && operand_k < k
                ? w[weight_col0 * k + operand_k]
                : __float2bfloat16(0.0f);
            w_tile[ty + THREADS][load_k] = weight_col1 < n && operand_k < k
                ? w[weight_col1 * k + operand_k]
                : __float2bfloat16(0.0f);
        }}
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
    if (row0 < m && col0 < n) {{
        c[row0 * n + col0] = acc00;
    }}
    if (row0 < m && col1 < n) {{
        c[row0 * n + col1] = acc01;
    }}
    if (row1 < m && col0 < n) {{
        c[row1 * n + col0] = acc10;
    }}
    if (row1 < m && col1 < n) {{
        c[row1 * n + col1] = acc11;
    }}
}}\n",
        name = name,
        out_tile = BF16_GEMM_OUTPUT_TILE,
        threads = BF16_GEMM_THREADS_AXIS,
        k_tile = k_tile,
    )
}

/// Emit the small-M BF16-weight GEMV companion used by decode.
///
/// Eight warps share one block. Each warp owns one `(row, output-column)` dot
/// product and reads consecutive BF16 values from its HF weight row. All warps
/// reuse the same 256-value F32 activation tile from shared memory, reducing
/// activation reads and scheduled blocks by 8× versus one block per output.
/// The per-lane K sequence and shuffle reduction are unchanged, preserving the
/// one-warp kernel's accumulation order.
///
/// Signature matches the ordinary BF16-weight MatMul kernel. Runtime launch:
/// `grid=(ceil(n/8),m,1)`, `block=(256,1,1)`.
pub fn emit_matmul_bf16weight_gemv_kernel(name: &str) -> String {
    emit_matmul_bf16weight_gemv_kernel_impl(name, false)
}

/// Emit the opt-in packed-load companion for pair-aligned decode widths.
///
/// This retains F32 activations and accumulation but assigns two adjacent K
/// values to each lane, halving dynamic BF16 weight-load and loop-control
/// instructions. The different lane assignment changes floating-point
/// reduction order, so runtime dispatch keeps it independently gated until
/// cross-SKU numerical and performance confidence passes.
pub fn emit_matmul_bf16weight_gemv_packed_kernel(name: &str) -> String {
    emit_matmul_bf16weight_gemv_kernel_impl(name, true)
}

fn emit_matmul_bf16weight_gemv_kernel_impl(name: &str, packed: bool) -> String {
    let dot_loop = if packed {
        "            for (uint32_t local_pair = lane; local_pair < K_TILE / 2u;
                 local_pair += 32u) {
                uint32_t local_k = local_pair * 2u;
                uint32_t weight_k = tile_k + local_k;
                if (weight_k + 1u < k) {
                    const __nv_bfloat162 packed_weight =
                        *reinterpret_cast<const __nv_bfloat162*>(
                            &w[col * k + weight_k]);
                    acc = fmaf(
                        a_tile[local_k],
                        __bfloat162float(packed_weight.x),
                        acc);
                    acc = fmaf(
                        a_tile[local_k + 1u],
                        __bfloat162float(packed_weight.y),
                        acc);
                }
            }
"
    } else {
        "            for (uint32_t local_k = lane; local_k < K_TILE; local_k += 32u) {
                uint32_t weight_k = tile_k + local_k;
                if (weight_k < k) {
                    float wv = __bfloat162float(w[col * k + weight_k]);
                    acc = fmaf(a_tile[local_k], wv, acc);
                }
            }
"
    };
    format!(
        "__global__ void {name}(const float* a, const __nv_bfloat16* w, float* c, uint32_t m, uint32_t n, uint32_t k) {{
    constexpr uint32_t WARPS_PER_BLOCK = {warps_per_block}u;
    constexpr uint32_t K_TILE = {k_tile}u;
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
        a_tile[tid] = activation_k < k ? a[row * k + activation_k] : 0.0f;
        __syncthreads();

        if (active) {{
{dot_loop}\
        }}
        __syncthreads();
    }}
    for (int offset = 16; offset > 0; offset >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }}
    if (active && lane == 0) {{
        c[row * n + col] = acc;
    }}
}}\n",
        name = name,
        warps_per_block = BF16_GEMV_WARPS_PER_BLOCK,
        k_tile = BF16_GEMV_K_TILE,
        dot_loop = dot_loop,
    )
}

/// Emit a tensor-core matmul that takes f32 activations and bf16
/// weights, returning f32. Computes `C = A @ W^T` where W is in
/// HuggingFace `(out_dim=n, in_dim=k)` row-major layout — same
/// semantics as `run_matmul_xwt_cpu` and the bf16-weight kernel,
/// but with the WMMA hardware path for compute-bound prefill.
///
/// Why the f32-input variant exists: the existing
/// `emit_matmul_tensorcore_kernel` requires both inputs as bf16
/// device pointers, which would need a per-step f32→bf16
/// conversion kernel ahead of every matmul. Instead this kernel
/// folds the conversion in: one warp cooperatively loads the
/// 16×16 A tile from f32 into shared memory with
/// `__float2bfloat16`, then `load_matrix_sync` from shared. Saves
/// the extra global-memory round-trip the conversion kernel would
/// pay.
///
/// W layout trick: HF stores W as `(n, k)` row-major (`w[ni*k+ki]`).
/// WMMA loads B-fragments in either row-major or col-major. Loading
/// W's `(n, k)` row-major pointer AS `matrix_b col_major` is
/// mathematically identical to loading W^T as a row-major matrix —
/// exactly the operand we need for `C = A @ W^T`.
///
/// Constraints: n and k must be multiples of 16. M may be any
/// positive value: the kernel zero-fills the final A tile and masks
/// the final output-tile store to logical rows.
pub fn emit_matmul_bf16ab_tensorcore_kernel(m: u32, n: u32, k: u32, name: &str) -> String {
    let _ = (m, n, k);
    let warps_per_block = bf16_wmma_warps_per_block();
    format!(
        "__global__ void {name}(const float* a, const __nv_bfloat16* w, float* c, uint32_t M, uint32_t N, uint32_t K) {{
    using namespace nvcuda::wmma;

    constexpr int WARPS_PER_BLOCK = {warps_per_block};
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp;
    bool active = tile_m * 16 < (int)M && tile_n * 16 < (int)N;

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag;
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.0f);

    __shared__ __nv_bfloat16 a_tile[16 * 16];
    __shared__ float c_tiles[WARPS_PER_BLOCK][16 * 16];

    for (uint32_t tile_k = 0; tile_k < K; tile_k += 16) {{
        // The whole block converts A once; every selected output-column warp
        // consumes the same tile with distinct weight fragments. Smaller
        // blocks cooperatively cover the 256 values in multiple strides.
        for (int idx = threadIdx.x; idx < 16 * 16; idx += blockDim.x) {{
            int row = idx >> 4;
            int col = idx & 15;
            int a_row = tile_m * 16 + row;
            int a_col = (int)tile_k + col;
            float v = ((uint32_t)a_row < M && (uint32_t)a_col < K)
                ? a[a_row * (int)K + a_col]
                : 0.0f;
            a_tile[idx] = __float2bfloat16(v);
        }}
        __syncthreads();
        if (active) {{
            load_matrix_sync(a_frag, a_tile, 16);
            // W in HF (n, k) row-major; loading as col_major matrix_b
            // yields the W^T view the GEMM needs.
            load_matrix_sync(b_frag, w + tile_n * 16 * (int)K + (int)tile_k, K);
            mma_sync(acc, a_frag, b_frag, acc);
        }}
        __syncthreads();
    }}

    // WMMA stores a complete 16x16 tile. Stage it in shared memory, then
    // commit only logical rows so a decode request with M=1 can allocate
    // exactly N outputs instead of a padded 16*N buffer plus a D2D trim.
    if (active) {{
        store_matrix_sync(c_tiles[warp], acc, 16, mem_row_major);
        __syncwarp();
        for (int i = 0; i < 8; ++i) {{
            int idx = lane * 8 + i;
            int row = idx >> 4;
            int col = idx & 15;
            int c_row = tile_m * 16 + row;
            int c_col = tile_n * 16 + col;
            if ((uint32_t)c_row < M && (uint32_t)c_col < N) {{
                c[c_row * (int)N + c_col] = c_tiles[warp][idx];
            }}
        }}
    }}
}}\n",
        name = name,
        warps_per_block = warps_per_block,
    )
}

/// Emit a WMMA tensor-core GEMM kernel for tile-aligned fp16/bf16 shapes.
///
/// Phase 1: one warp (32 threads) per 16x16 output tile.
/// Each block has 32 threads and computes one tile.
fn emit_matmul_tensorcore_kernel(m: &MatMul, name: &str) -> String {
    let tc = cuda_type(m.c_dtype);
    let elem_type = match m.a_dtype {
        DType::F16 => "__half",
        DType::Bf16 => "__nv_bfloat16",
        _ => unreachable!(),
    };
    let wmma_elem = match m.a_dtype {
        DType::F16 => "__half",
        DType::Bf16 => "__nv_bfloat16",
        _ => unreachable!(),
    };

    // `mma.h` is included at .cu file scope; see the bf16 emitter
    // for the same reasoning around `extern "C"` and C++ headers.
    format!(
        "__global__ void {name}(const {elem_type}* a, const {elem_type}* b, {tc}* c, uint32_t m, uint32_t n, uint32_t k) {{
    using namespace nvcuda::wmma;

    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;

    if (tile_m * 16 >= m || tile_n * 16 >= n) return;

    fragment<accumulator, 16, 16, 16, {wmma_elem}> acc;
    fill_fragment(acc, ({wmma_elem})0.0f);

    for (uint32_t tile_k = 0; tile_k < k; tile_k += 16) {{
        fragment<matrix_a, 16, 16, 16, {wmma_elem}, row_major> a_frag;
        fragment<matrix_b, 16, 16, 16, {wmma_elem}, col_major> b_frag;

        load_matrix_sync(a_frag, a + tile_m * 16 * k + tile_k, k);
        load_matrix_sync(b_frag, b + tile_k * n + tile_n * 16, n);
        mma_sync(acc, a_frag, b_frag, acc);
    }}

    store_matrix_sync(c + tile_m * 16 * n + tile_n * 16, acc, n, mem_row_major);
}}
",
        name = name,
        elem_type = elem_type,
        tc = tc,
        wmma_elem = wmma_elem
    )
}

fn emit_softmax_kernel(_s: &Softmax, name: &str) -> String {
    format!(
        "__global__ void {name}(const float* in, float* out, uint32_t dim) {{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;

    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ float s_partial[256];

    // Step 1: find max
    float local_max = -INFINITY;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {{
        float v = in[row * dim + i];
        if (v > local_max) local_max = v;
    }}
    s_partial[tid] = local_max;
    __syncthreads();
    if (tid == 0) {{
        float best = -INFINITY;
        for (uint32_t i = 0; i < blockDim.x; ++i) {{
            best = fmaxf(best, s_partial[i]);
        }}
        s_max = best;
    }}
    __syncthreads();

    // Step 2: compute exp(x - max) and sum
    float local_sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {{
        float ev = expf(in[row * dim + i] - s_max);
        out[row * dim + i] = ev;
        local_sum += ev;
    }}
    if (tid == 0) s_sum = 0.0f;
    __syncthreads();
    atomicAdd(&s_sum, local_sum);
    __syncthreads();

    // Step 3: normalize
    float inv_sum = 1.0f / s_sum;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {{
        out[row * dim + i] *= inv_sum;
    }}
}}\n",
        name = name
    )
}

fn emit_norm_kernel(n: &Norm, name: &str) -> String {
    // Pure RMSNorm — matches `run_rms_norm_cpu` (engine.rs): no mean subtraction,
    // no beta. `inv_rms = rsqrtf(sum_sq/norm_size + 1e-5)`; `out = v * inv_rms * g`.
    //
    // Parallel reduction: all threads in the block cooperate on the
    // sum-of-squares, then all threads write their slice of the
    // output. The previous version had `if (threadIdx.x == 0)`
    // around the entire body — one thread doing 3584 multiply-adds
    // while 255 sat idle, ~50× slower than a proper reduction.
    let norm_size = n.normalized_shape.last().copied().unwrap_or(1);
    let has_gamma = n.has_gamma;

    let gamma_arg = if has_gamma { "const float* gamma," } else { "" };
    let gamma_load = if has_gamma {
        format!("float g = gamma[i] + {:e}f;", n.gamma_offset)
    } else {
        "float g = 1.0f;".to_owned()
    };

    // Block size: round up to a multiple of 32 (one warp) but cap at 256.
    // The engine launches with `clamp(norm_size, 1, 256)` threads, so
    // we compute the number of warps from blockDim.x at runtime.
    format!(
        "__global__ void {name}(const float* in, {gamma_arg} float* out, uint32_t size) {{
    // Parallel RMSNorm: one block per row, all threads cooperate.
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t N = {norm_size};
    (void)size;

    // Phase 1: each thread computes a partial sum-of-squares over
    // its strided slice of the norm_size elements.
    float partial = 0.0f;
    for (uint32_t i = tid; i < N; i += blockDim.x) {{
        float v = in[row * N + i];
        partial += v * v;
    }}

    // Phase 2: warp-level reduction via shuffle.
    for (int offset = 16; offset > 0; offset >>= 1) {{
        partial += __shfl_down_sync(0xFFFFFFFF, partial, offset);
    }}
    // Now lane 0 of each warp holds the per-warp partial sum.

    // Phase 3: block-level reduction across warps via shared memory.
    extern __shared__ float warp_sums[];
    uint32_t lane = tid & 31;
    uint32_t warp_id = tid >> 5;
    uint32_t num_warps = blockDim.x >> 5;
    if (num_warps == 0) num_warps = 1;  // blockDim.x < 32 edge case
    if (lane == 0) warp_sums[warp_id] = partial;
    __syncthreads();

    // First warp reduces the per-warp sums.
    float total = 0.0f;
    if (warp_id == 0) {{
        total = (tid < num_warps) ? warp_sums[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {{
            total += __shfl_down_sync(0xFFFFFFFF, total, offset);
        }}
        // Broadcast total to shared memory so all threads can read it.
        if (lane == 0) warp_sums[0] = total;
    }}
    __syncthreads();
    float inv_rms = rsqrtf(warp_sums[0] / (float)N + {epsilon:e}f);

    // Phase 4: all threads write their strided slice of the output.
    for (uint32_t i = tid; i < N; i += blockDim.x) {{
        float v = in[row * N + i];
        {gamma_load}
        out[row * N + i] = v * inv_rms * g;
    }}
}}\n",
        name = name,
        norm_size = norm_size,
        gamma_arg = gamma_arg,
        gamma_load = gamma_load,
        epsilon = n.epsilon,
    )
}

fn emit_elementwise_kernel(e: &Elementwise, name: &str) -> String {
    let body = match &e.expr {
        ElementwiseExpr::Silu => "float v = a[i]; out[i] = v / (1.0f + expf(-v));".to_owned(),
        ElementwiseExpr::Gelu => "float v = a[i]; float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))); out[i] = v * cdf;".to_owned(),
        ElementwiseExpr::Relu => "float v = a[i]; out[i] = v > 0.0f ? v : 0.0f;".to_owned(),
        ElementwiseExpr::Add => "out[i] = a[i] + b[i];".to_owned(),
        ElementwiseExpr::Mul => "out[i] = a[i] * b[i];".to_owned(),
        ElementwiseExpr::Rsqrt => "out[i] = rsqrtf(a[i]);".to_owned(),
        ElementwiseExpr::Scale(scale) => format!("out[i] = a[i] * {scale:e}f;"),
        ElementwiseExpr::SoftCap(cap) => {
            format!("out[i] = {cap:e}f * tanhf(a[i] / {cap:e}f);")
        }
    };

    let sig = match &e.expr {
        ElementwiseExpr::Add | ElementwiseExpr::Mul => {
            format!(
                "__global__ void {name}(const float* a, const float* b, float* out, uint32_t n)"
            )
        }
        _ => format!("__global__ void {name}(const float* a, float* out, uint32_t n)"),
    };

    format!(
        "{sig} {{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        {body}
    }}
}}\n",
        sig = sig,
        body = body
    )
}

fn emit_gather_kernel(g: &Gather, name: &str) -> String {
    format!(
        "__global__ void {name}(const uint32_t* indices, const float* table, float* out, uint32_t n) {{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        uint32_t idx = indices[i];
        if (idx < {vocab_size}) {{
            for (uint32_t j = 0; j < {embedding_dim}; ++j) {{
                out[i * {embedding_dim} + j] = table[idx * {embedding_dim} + j];
            }}
        }}
    }}
}}\n",
        name = name,
        vocab_size = g.vocab_size,
        embedding_dim = g.embedding_dim
    )
}

fn emit_reduce_kernel(r: &Reduce, name: &str) -> String {
    match r.op {
        ReduceOp::Argmax => format!(
            "__global__ void {name}(const float* in, float* out, uint32_t row_size, uint32_t row_start, uint32_t rows) {{
    uint32_t out_row = blockIdx.x;
    if (out_row >= rows) return;
    uint32_t row = row_start + out_row;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    float best = -INFINITY;
    uint32_t best_idx = 0;
    for (uint32_t i = tid; i < row_size; i += blockDim.x) {{
        float v = in[row * row_size + i];
        if (v > best) {{ best = v; best_idx = i; }}
    }}

    // Reduce inside each warp without block-wide barriers. The explicit
    // lower-index tie break preserves the CPU reference's first-maximum
    // behavior even when equal candidates originate in different warps.
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {{
        float candidate = __shfl_down_sync(0xffffffffu, best, offset);
        uint32_t candidate_idx =
            __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (candidate > best ||
            (candidate == best && candidate_idx < best_idx)) {{
            best = candidate;
            best_idx = candidate_idx;
        }}
    }}

    // The runtime launches exactly 256 threads (eight warps) per row.
    __shared__ float warp_values[8];
    __shared__ uint32_t warp_indices[8];
    if (lane == 0) {{
        warp_values[warp] = best;
        warp_indices[warp] = best_idx;
    }}
    __syncthreads();

    // The first warp reduces the at-most-32 warp winners. Inactive lanes use
    // the serial implementation's (-inf, 0) identity, which also preserves
    // its all-NaN/all--inf fallback to token zero.
    if (warp == 0) {{
        uint32_t num_warps = (blockDim.x + 31u) >> 5;
        best = lane < num_warps ? warp_values[lane] : -INFINITY;
        best_idx = lane < num_warps ? warp_indices[lane] : 0u;
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {{
            float candidate = __shfl_down_sync(0xffffffffu, best, offset);
            uint32_t candidate_idx =
                __shfl_down_sync(0xffffffffu, best_idx, offset);
            if (candidate > best ||
                (candidate == best && candidate_idx < best_idx)) {{
                best = candidate;
                best_idx = candidate_idx;
            }}
        }}
        if (lane == 0) out[out_row] = static_cast<float>(best_idx);
    }}
}}

// Ragged-prefill companion: one output block per request-selected terminal
// row. This avoids scanning the vocabulary for every prompt row merely to
// discard all non-terminal ArgMax results on the host.
__global__ void {name}_indexed(const float* in, float* out, uint32_t row_size,
                               const uint32_t* row_indices, uint32_t rows) {{
    uint32_t out_row = blockIdx.x;
    if (out_row >= rows) return;
    uint32_t row = row_indices[out_row];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    float best = -INFINITY;
    uint32_t best_idx = 0;
    for (uint32_t i = tid; i < row_size; i += blockDim.x) {{
        float v = in[row * row_size + i];
        if (v > best) {{ best = v; best_idx = i; }}
    }}

    for (uint32_t offset = 16; offset > 0; offset >>= 1) {{
        float candidate = __shfl_down_sync(0xffffffffu, best, offset);
        uint32_t candidate_idx =
            __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (candidate > best ||
            (candidate == best && candidate_idx < best_idx)) {{
            best = candidate;
            best_idx = candidate_idx;
        }}
    }}

    __shared__ float warp_values[8];
    __shared__ uint32_t warp_indices[8];
    if (lane == 0) {{
        warp_values[warp] = best;
        warp_indices[warp] = best_idx;
    }}
    __syncthreads();

    if (warp == 0) {{
        uint32_t num_warps = (blockDim.x + 31u) >> 5;
        best = lane < num_warps ? warp_values[lane] : -INFINITY;
        best_idx = lane < num_warps ? warp_indices[lane] : 0u;
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {{
            float candidate = __shfl_down_sync(0xffffffffu, best, offset);
            uint32_t candidate_idx =
                __shfl_down_sync(0xffffffffu, best_idx, offset);
            if (candidate > best ||
                (candidate == best && candidate_idx < best_idx)) {{
                best = candidate;
                best_idx = candidate_idx;
            }}
        }}
        if (lane == 0) out[out_row] = static_cast<float>(best_idx);
    }}
}}\n",
            name = name
        ),
        ReduceOp::Sum => format!(
            "__global__ void {name}(const float* in, float* out, uint32_t dim) {{
    uint32_t row = blockIdx.x;
    if (row >= dim) return;
    float sum = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {{
        sum += in[row * dim + i];
    }}
    out[row] = sum;
}}\n",
            name = name
        ),
        ReduceOp::Max => format!(
            "__global__ void {name}(const float* in, float* out, uint32_t dim) {{
    uint32_t row = blockIdx.x;
    if (row >= dim) return;
    float best = -INFINITY;
    for (uint32_t i = 0; i < dim; ++i) {{
        float v = in[row * dim + i];
        if (v > best) best = v;
    }}
    out[row] = best;
}}\n",
            name = name
        ),
    }
}

fn emit_kv_read_kernel(_k: &KvRead, name: &str) -> String {
    format!(
        "__global__ void {name}(const float* cache, uint32_t pos, float* out, uint32_t size) {{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {{
        out[i] = cache[pos * size + i];
    }}
}}\n",
        name = name
    )
}

fn emit_kv_write_kernel(_k: &KvWrite, name: &str) -> String {
    format!(
        "__global__ void {name}(float* cache, uint32_t pos, const float* in, uint32_t size) {{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {{
        cache[pos * size + i] = in[i];
    }}
}}\n",
        name = name
    )
}

/// Emit a batched flash-attention kernel for N concurrent decode requests.
///
/// One kernel launch handles all N requests' attention for one layer.
/// Grid: `(num_heads, num_requests)`. Block: `head_dim` threads.
///
/// Each block (request_idx, q_head) computes attention for that
/// request's q_head against that request's KV cache history. The
/// per-request KV cache pointers and sequence lengths are passed in one
/// device-side metadata array so the kernel can index them without N separate
/// launches or dtoh+htod round-trips.
///
/// The caller packs four `uint64_t` words per request on the host
/// (`K pointer`, `V pointer`, `seq_len`, `past_len`), uploads that single
/// buffer, and launches this kernel once per attention layer.
///
/// Kernel signature:
/// ```text
/// __global__ void batched_attn(
///     const float* Q,       // (num_requests, num_heads, head_dim)
///     const float* K_now,   // (num_requests, num_kv_heads, head_dim)
///     const float* V_now,   // (num_requests, num_kv_heads, head_dim)
///     const uint64_t* meta, // 4 words/request: K ptr, V ptr, seq, past
///     float* out,           // (num_requests, num_heads, head_dim)
///     uint32_t num_requests);
/// ```
pub fn emit_batched_attention_kernel(a: &Attention, name: &str) -> String {
    const BC: u32 = 16;
    let softcap = if a.score_softcap > 0.0 {
        format!("s = {0:e}f * tanhf(s / {0:e}f);", a.score_softcap)
    } else {
        String::new()
    };
    format!(
        "__global__ void {name}(const float* Q, const float* K_now, const float* V_now,
                  const uint64_t* meta,
                  float* out, uint32_t num_requests) {{
    // One block per (request, Q head).
    uint32_t req = blockIdx.y;
    uint32_t q_head = blockIdx.x;
    if (req >= num_requests) return;
    uint32_t tid = threadIdx.x;
    const uint32_t head_dim = {head_dim}u;
    const uint32_t num_heads = {num_heads}u;
    const uint32_t num_kv_heads = {num_kv_heads}u;
    const uint32_t Bc = {Bc}u;
    const uint32_t kv_stride = num_kv_heads * head_dim;

    const uint32_t group = num_heads / (num_kv_heads > 0u ? num_kv_heads : 1u);
    const uint32_t kv_h = q_head / group;

    uint32_t meta_base = req * 4u;
    float* K_cache = reinterpret_cast<float*>((uintptr_t)meta[meta_base]);
    float* V_cache = reinterpret_cast<float*>((uintptr_t)meta[meta_base + 1u]);
    uint32_t slen = (uint32_t)meta[meta_base + 2u];
    uint32_t past = (uint32_t)meta[meta_base + 3u];
    uint32_t now_base = (req * num_kv_heads + kv_h) * head_dim;
    if ((q_head % group) == 0u && tid < head_dim) {{
        uint32_t cache_idx = (past * num_kv_heads + kv_h) * head_dim + tid;
        K_cache[cache_idx] = K_now[now_base + tid];
        V_cache[cache_idx] = V_now[now_base + tid];
    }}
    uint32_t allowed = past + 1u;  // decode: m=1, so past+1
    if (allowed > slen) allowed = slen;
    uint32_t first = 0u;
    if ({window_size}u > 0u && allowed > {window_size}u) first = allowed - {window_size}u;

    const float score_scale = {score_scale:e}f;

    __shared__ float q_tile[{head_dim}];
    __shared__ float k_tile[{Bc} * {head_dim}];
    __shared__ float v_tile[{Bc} * {head_dim}];
    __shared__ float s_score[{Bc}];
    __shared__ float s_alpha[{Bc}];
    __shared__ float s_weight[{Bc}];
    __shared__ float s_denom;

    // Load Q for this request + head.
    const float* Q_req = Q + req * num_heads * head_dim;
    if (tid < head_dim) {{
        q_tile[tid] = Q_req[q_head * head_dim + tid];
    }}
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint32_t t0 = first; t0 < allowed; t0 += Bc) {{
        uint32_t tile_end = t0 + Bc;
        if (tile_end > allowed) tile_end = allowed;
        uint32_t tile_n = tile_end - t0;

        for (uint32_t i = tid; i < tile_n * head_dim; i += blockDim.x) {{
            uint32_t t = i / head_dim;
            uint32_t d = i % head_dim;
            uint32_t absolute_row = t0 + t;
            if (absolute_row < past) {{
                uint32_t base = absolute_row * kv_stride + kv_h * head_dim + d;
                k_tile[i] = K_cache[base];
                v_tile[i] = V_cache[base];
            }} else {{
                k_tile[i] = K_now[now_base + d];
                v_tile[i] = V_now[now_base + d];
            }}
        }}
        __syncthreads();

        for (uint32_t t = tid; t < tile_n; t += blockDim.x) {{
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {{
                s += q_tile[d] * k_tile[t * head_dim + d];
            }}
            s *= score_scale;
            {softcap}
            s_score[t] = s;
        }}
        __syncthreads();

        // The online-softmax scalar state is identical for every output
        // dimension. Compute its expensive exponentials once per block,
        // publish the recurrence coefficients, then let each lane update
        // only its independent V accumulator.
        if (tid == 0u) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                float s = s_score[t];
                float m_new = fmaxf(m, s);
                float alpha = expf(m - m_new);
                float pt = expf(s - m_new);
                l = l * alpha + pt;
                s_alpha[t] = alpha;
                s_weight[t] = pt;
                m = m_new;
            }}
            s_denom = l;
        }}
        __syncthreads();
        if (tid < head_dim) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                acc = acc * s_alpha[t] + s_weight[t] * v_tile[t * head_dim + tid];
            }}
        }}
        __syncthreads();
    }}

    if (tid < head_dim) {{
        out[(req * num_heads + q_head) * head_dim + tid] =
            (s_denom > 0.0f) ? (acc / s_denom) : 0.0f;
    }}
}}
",
        name = name,
        head_dim = a.head_dim,
        num_heads = a.num_heads,
        num_kv_heads = a.num_kv_heads,
        window_size = a.window_size,
        score_scale = a.score_scale,
        softcap = softcap,
        Bc = BC,
    )
}

/// Emit ragged multi-request causal attention for prefill.
///
/// Grid: `(num_heads, max_rows_per_request, num_requests)`. Prompt rows are
/// request-major in Q/out. Each block reads the request-local span and applies
/// a causal bound of `past_len + local_row + 1`.
pub fn emit_batched_prefill_attention_kernel(a: &Attention, name: &str) -> String {
    const BC: u32 = 16;
    let softcap = if a.score_softcap > 0.0 {
        format!("s = {0:e}f * tanhf(s / {0:e}f);", a.score_softcap)
    } else {
        String::new()
    };
    format!(
        "__global__ void {name}(const float* Q, const float* K_now, const float* V_now,
                  const uint64_t* meta,
                  float* out, uint32_t num_requests) {{
    uint32_t req = blockIdx.z;
    uint32_t local_row = blockIdx.y;
    uint32_t q_head = blockIdx.x;
    if (req >= num_requests) return;

    uint32_t meta_base = req * 6u;
    uint32_t row_start = (uint32_t)meta[meta_base + 4u];
    uint32_t row_count = (uint32_t)meta[meta_base + 5u];
    if (local_row >= row_count) return;

    uint32_t tid = threadIdx.x;
    const uint32_t head_dim = {head_dim}u;
    const uint32_t num_heads = {num_heads}u;
    const uint32_t num_kv_heads = {num_kv_heads}u;
    const uint32_t Bc = {Bc}u;
    const uint32_t kv_stride = num_kv_heads * head_dim;
    const uint32_t group = num_heads / (num_kv_heads > 0u ? num_kv_heads : 1u);
    const uint32_t kv_h = q_head / group;

    float* K_cache = reinterpret_cast<float*>((uintptr_t)meta[meta_base]);
    float* V_cache = reinterpret_cast<float*>((uintptr_t)meta[meta_base + 1u]);
    uint32_t slen = (uint32_t)meta[meta_base + 2u];
    uint32_t past = (uint32_t)meta[meta_base + 3u];
    uint32_t input_row = row_start + local_row;
    uint32_t now_base = (input_row * num_kv_heads + kv_h) * head_dim;
    if ((q_head % group) == 0u && tid < head_dim) {{
        uint32_t cache_idx =
            ((past + local_row) * num_kv_heads + kv_h) * head_dim + tid;
        K_cache[cache_idx] = K_now[now_base + tid];
        V_cache[cache_idx] = V_now[now_base + tid];
    }}
    uint32_t allowed = past + local_row + 1u;
    if (allowed > slen) allowed = slen;
    uint32_t first = 0u;
    if ({window_size}u > 0u && allowed > {window_size}u) first = allowed - {window_size}u;

    const float score_scale = {score_scale:e}f;
    __shared__ float q_tile[{head_dim}];
    __shared__ float k_tile[{Bc} * {head_dim}];
    __shared__ float v_tile[{Bc} * {head_dim}];
    __shared__ float s_score[{Bc}];
    __shared__ float s_alpha[{Bc}];
    __shared__ float s_weight[{Bc}];
    __shared__ float s_denom;

    const float* Q_row = Q + input_row * num_heads * head_dim;
    if (tid < head_dim) {{
        q_tile[tid] = Q_row[q_head * head_dim + tid];
    }}
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint32_t t0 = first; t0 < allowed; t0 += Bc) {{
        uint32_t tile_end = t0 + Bc;
        if (tile_end > allowed) tile_end = allowed;
        uint32_t tile_n = tile_end - t0;

        for (uint32_t i = tid; i < tile_n * head_dim; i += blockDim.x) {{
            uint32_t t = i / head_dim;
            uint32_t d = i % head_dim;
            uint32_t absolute_row = t0 + t;
            if (absolute_row < past) {{
                uint32_t base = absolute_row * kv_stride + kv_h * head_dim + d;
                k_tile[i] = K_cache[base];
                v_tile[i] = V_cache[base];
            }} else {{
                uint32_t current_row = absolute_row - past;
                uint32_t current_input_row = row_start + current_row;
                uint32_t base =
                    (current_input_row * num_kv_heads + kv_h) * head_dim + d;
                k_tile[i] = K_now[base];
                v_tile[i] = V_now[base];
            }}
        }}
        __syncthreads();

        for (uint32_t t = tid; t < tile_n; t += blockDim.x) {{
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {{
                s += q_tile[d] * k_tile[t * head_dim + d];
            }}
            s *= score_scale;
            {softcap}
            s_score[t] = s;
        }}
        __syncthreads();

        if (tid == 0u) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                float s = s_score[t];
                float m_new = fmaxf(m, s);
                float alpha = expf(m - m_new);
                float pt = expf(s - m_new);
                l = l * alpha + pt;
                s_alpha[t] = alpha;
                s_weight[t] = pt;
                m = m_new;
            }}
            s_denom = l;
        }}
        __syncthreads();
        if (tid < head_dim) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                acc = acc * s_alpha[t] + s_weight[t] * v_tile[t * head_dim + tid];
            }}
        }}
        __syncthreads();
    }}

    if (tid < head_dim) {{
        out[(input_row * num_heads + q_head) * head_dim + tid] =
            (s_denom > 0.0f) ? (acc / s_denom) : 0.0f;
    }}
}}
",
        name = name,
        head_dim = a.head_dim,
        num_heads = a.num_heads,
        num_kv_heads = a.num_kv_heads,
        window_size = a.window_size,
        score_scale = a.score_scale,
        softcap = softcap,
        Bc = BC,
    )
}

fn emit_sample_kernel(_s: &Sample, name: &str) -> String {
    // Greedy argmax sample.
    format!(
        "__global__ void {name}(const float* logits, uint32_t* out, uint32_t vocab_size) {{
    // Single-thread greedy argmax for Phase 1
    float best = -INFINITY;
    uint32_t best_idx = 0;
    for (uint32_t i = 0; i < vocab_size; ++i) {{
        float v = logits[i];
        if (v > best) {{ best = v; best_idx = i; }}
    }}
    *out = best_idx;
}}\n",
        name = name
    )
}

/// Emit a matmul kernel with the B matrix baked in as a `__constant__` array.
///
/// Computes `C = A @ W^T` where W has HuggingFace `(out_dim=n, in_dim=k)`
/// row-major layout — i.e. the same convention as PyTorch's `nn.Linear`
/// and as `run_matmul_xwt_cpu` in the runtime engine. The previous
/// version of this kernel indexed `W[ki * n + ni]` which interpreted
/// the buffer as `(k, n)` row-major; for HF weights that's a silent
/// transpose and produced the same gibberish output that the CPU
/// reference did before the parallel fix landed.
///
/// Phase 1: uses float32 constants regardless of original dtype.
fn emit_constant_folded_matmul_kernel(
    data: &[f32],
    rows: usize,
    cols: usize,
    a_dtype: DType,
    c_dtype: DType,
    name: &str,
) -> String {
    let ta = cuda_type(a_dtype);
    let tc = cuda_type(c_dtype);
    let total_elems = rows * cols;

    // Build the constant array initializer.
    let mut init = String::with_capacity(data.len() * 12);
    for (i, v) in data.iter().enumerate() {
        if i > 0 {
            init.push_str(", ");
        }
        if i % 8 == 0 {
            init.push('\n');
        }
        init.push_str(&format!("{:.6e}f", v));
    }

    format!(
        "__constant__ float {name}_b_weight[{total_elems}] = {{{init}
}};

__global__ void {name}(const {ta}* a, {tc}* c, uint32_t m) {{
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = {rows};
    uint32_t n = {cols};
    if (row < m && col < n) {{
        float acc = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {{
            float av = (float)a[row * k + i];
            // HF `(out=n, in=k)` row-major: W[col, i] lives at
            // flat offset `col * k + i`. The C = A @ W^T axis
            // interpretation (PyTorch nn.Linear convention).
            float bv = {name}_b_weight[col * k + i];
            acc = fmaf(av, bv, acc);
        }}
        c[row * n + col] = ({tc})acc;
    }}
}}
",
        name = name,
        ta = ta,
        tc = tc,
        total_elems = total_elems,
        rows = rows,
        cols = cols,
        init = init
    )
}

fn emit_rope_kernel(r: &RotaryPositionEmbedding, name: &str) -> String {
    emit_rope_kernel_impl(
        r,
        name,
        "uint32_t base_pos, uint32_t position_stride",
        "base_pos + row * position_stride",
    )
}

/// Emit RoPE for row-packed requests with unrelated absolute positions.
///
/// The caller uploads one `uint32_t` position per row and reuses that buffer
/// for every RoPE node in the module.
pub fn emit_rope_positions_kernel(r: &RotaryPositionEmbedding, name: &str) -> String {
    emit_rope_kernel_impl(r, name, "const uint32_t* positions", "positions[row]")
}

fn emit_rope_kernel_impl(
    r: &RotaryPositionEmbedding,
    name: &str,
    position_args: &str,
    position_expr: &str,
) -> String {
    // HuggingFace Llama uses the split-half RoPE convention: for each
    // head's `(head_dim,)` slice, rotate `(x[j], x[j + head_dim/2])`
    // for `j in 0..head_dim/2`. (SmolLM2's `rope_interleaved: false`
    // selects this path.) Previously this kernel rotated adjacent
    // pairs `(x[2j], x[2j+1])` — the GPT-NeoX / OPT convention — which
    // silently broke positional encoding for every Llama-family model.
    // Mirrored from the CPU fix in `engine.rs::run_rope_cpu`.
    //
    // The earlier version of this kernel also used `__constant__`
    // cos/sin lookup tables that (a) overflowed the 64 KB per-kernel
    // budget at `max_position_embeddings ≥ 4096` and (b) were never
    // populated by host-side code. The inline `powf` + `cosf`/`sinf`
    // path below is correct and bounded by FLOPs, not memory.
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
                    "__device__ const float {name}_short_factors[{count}] = {{{short}}};\n\
__device__ const float {name}_long_factors[{count}] = {{{long}}};\n\n",
                    name = name,
                    count = scaling.short_factors.len(),
                    short = format_factors(&scaling.short_factors),
                    long = format_factors(&scaling.long_factors),
                ),
                format!(
                    "(use_long ? {name}_long_factors[pair_idx] : \
                     {name}_short_factors[pair_idx])"
                ),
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
                    "__device__ const float {name}_llama3_factors[{count}] = {{{factors}}};\n\n",
                    name = name,
                    count = scaling.factors.len(),
                    factors = factors,
                ),
                format!("{name}_llama3_factors[pair_idx]"),
                1.0,
            )
        }
        RopeScaling::Linear(scaling) => (String::new(), format!("{:.9e}f", scaling.factor), 1.0),
    };
    format!(
        "#include <math.h>\n\
\n\
{factor_tables}\
__global__ void {name}(const float* x, float* out, {position_args}, uint32_t use_long, uint32_t nelem, uint32_t row_size) {{\n\
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n\
    if (i >= nelem) return;\n\
    uint32_t row = i / row_size;\n\
    uint32_t head_start = (i / {head_dim}u) * {head_dim}u;\n\
    uint32_t j = i - head_start;\n\
    uint32_t half = {head_dim}u / 2u;\n\
    uint32_t pair_idx = (j < half) ? j : (j - half);\n\
    float x0 = x[head_start + pair_idx];\n\
    float x1 = x[head_start + half + pair_idx];\n\
    float factor = {factor_expr};\n\
    float freq = powf({rope_theta:e}f, -2.0f * (float)pair_idx / (float){head_dim}u) / factor;\n\
    float angle = (float)({position_expr}) * freq;\n\
    float cs = cosf(angle) * {attention_factor:e}f;\n\
    float sn = sinf(angle) * {attention_factor:e}f;\n\
    if (j < half) {{\n\
        out[i] = x0 * cs - x1 * sn;\n\
    }} else {{\n\
        out[i] = x1 * cs + x0 * sn;\n\
    }}\n\
}}\n",
        name = name,
        position_args = position_args,
        position_expr = position_expr,
        factor_tables = factor_tables,
        factor_expr = factor_expr,
        attention_factor = attention_factor,
        head_dim = r.head_dim,
        rope_theta = r.rope_theta,
    )
}

fn emit_fused_rope_frequency_scaling(scaling: &RopeScaling, kernel_name: &str) -> (String, String) {
    match scaling {
        RopeScaling::None => (String::new(), String::new()),
        RopeScaling::Linear(scaling) => (String::new(), format!(" / {:.9e}f", scaling.factor)),
        RopeScaling::Llama3(scaling) => {
            let factors = scaling
                .factors
                .iter()
                .map(|factor| format!("{factor:.9e}f"))
                .collect::<Vec<_>>()
                .join(", ");
            (
                format!(
                    "__device__ const float {kernel_name}_llama3_factors[{count}] = {{{factors}}};\n\n",
                    count = scaling.factors.len(),
                ),
                format!(" / {kernel_name}_llama3_factors[pair]"),
            )
        }
        RopeScaling::LongRope(_) => {
            panic!("fused RoPE-attention does not support dynamic LongRoPE schedules")
        }
    }
}

/// Emit standard, linear, or static per-pair Llama 3 split-half RoPE folded
/// into device attention.
///
/// Q is rotated into shared memory, current K is rotated both when read for
/// this invocation and when persisted to cache, and historical K is already
/// cache-rotated. This removes both standalone RoPE launches without changing
/// cache layout or requiring a grid-wide barrier.
pub fn emit_standard_rope_attention_kernel(
    q_rope: &RotaryPositionEmbedding,
    a: &Attention,
    name: &str,
) -> String {
    const BC: u32 = 16;
    let softcap = if a.score_softcap > 0.0 {
        format!("s = {0:e}f * tanhf(s / {0:e}f);", a.score_softcap)
    } else {
        String::new()
    };
    let (rope_factor_tables, rope_frequency_divisor) =
        emit_fused_rope_frequency_scaling(&q_rope.scaling, name);
    format!(
        "{rope_factor_tables}__global__ void {name}(const float* Q_raw, const float* K_raw, const float* V_now,
                  float* K_cache, float* V_cache, float* out,
                  uint32_t num_rows, uint32_t seq_len, uint32_t past_len) {{
    uint32_t q_row = blockIdx.y;
    uint32_t q_head = blockIdx.x;
    if (q_row >= num_rows) return;
    uint32_t tid = threadIdx.x;
    const uint32_t head_dim = {head_dim}u;
    const uint32_t half = head_dim / 2u;
    const uint32_t num_heads = {num_heads}u;
    const uint32_t num_kv_heads = {num_kv_heads}u;
    const uint32_t Bc = {Bc}u;
    const uint32_t kv_stride = num_kv_heads * head_dim;
    const uint32_t group = num_heads / (num_kv_heads > 0u ? num_kv_heads : 1u);
    const uint32_t kv_h = q_head / group;
    uint32_t position = past_len + q_row;

    // One Q-head block per KV head rotates and persists current K/V.
    if ((q_head % group) == 0u && tid < head_dim) {{
        uint32_t pair = tid < half ? tid : tid - half;
        uint32_t raw_base = (q_row * num_kv_heads + kv_h) * head_dim;
        float k0 = K_raw[raw_base + pair];
        float k1 = K_raw[raw_base + half + pair];
        float freq = powf({rope_theta:e}f, -2.0f * (float)pair / (float)head_dim){rope_frequency_divisor};
        float angle = (float)position * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float rotated = tid < half ? k0 * cs - k1 * sn : k1 * cs + k0 * sn;
        uint32_t cache_idx =
            ((past_len + q_row) * num_kv_heads + kv_h) * head_dim + tid;
        K_cache[cache_idx] = rotated;
        V_cache[cache_idx] = V_now[raw_base + tid];
    }}

    uint32_t allowed = past_len + q_row + 1u;
    if (allowed > seq_len) allowed = seq_len;
    uint32_t first = 0u;
    if ({window_size}u > 0u && allowed > {window_size}u) first = allowed - {window_size}u;
    const float score_scale = {score_scale:e}f;

    __shared__ float q_tile[{head_dim}];
    __shared__ float k_tile[{Bc} * {head_dim}];
    __shared__ float v_tile[{Bc} * {head_dim}];
    __shared__ float s_score[{Bc}];
    __shared__ float s_alpha[{Bc}];
    __shared__ float s_weight[{Bc}];
    __shared__ float s_denom;

    // Rotate Q while loading it into the attention tile.
    if (tid < head_dim) {{
        uint32_t pair = tid < half ? tid : tid - half;
        uint32_t raw_base = (q_row * num_heads + q_head) * head_dim;
        float q0 = Q_raw[raw_base + pair];
        float q1 = Q_raw[raw_base + half + pair];
        float freq = powf({rope_theta:e}f, -2.0f * (float)pair / (float)head_dim){rope_frequency_divisor};
        float angle = (float)position * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        q_tile[tid] = tid < half ? q0 * cs - q1 * sn : q1 * cs + q0 * sn;
    }}
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint32_t t0 = first; t0 < allowed; t0 += Bc) {{
        uint32_t tile_end = t0 + Bc;
        if (tile_end > allowed) tile_end = allowed;
        uint32_t tile_n = tile_end - t0;

        for (uint32_t i = tid; i < tile_n * head_dim; i += blockDim.x) {{
            uint32_t t = i / head_dim;
            uint32_t d = i % head_dim;
            uint32_t absolute_row = t0 + t;
            if (absolute_row < past_len) {{
                uint32_t base = absolute_row * kv_stride + kv_h * head_dim + d;
                k_tile[i] = K_cache[base];
                v_tile[i] = V_cache[base];
            }} else {{
                uint32_t current_row = absolute_row - past_len;
                uint32_t pair = d < half ? d : d - half;
                uint32_t raw_base = (current_row * num_kv_heads + kv_h) * head_dim;
                float k0 = K_raw[raw_base + pair];
                float k1 = K_raw[raw_base + half + pair];
                float freq =
                    powf({rope_theta:e}f, -2.0f * (float)pair / (float)head_dim){rope_frequency_divisor};
                float angle = (float)(past_len + current_row) * freq;
                float cs = cosf(angle);
                float sn = sinf(angle);
                k_tile[i] = d < half ? k0 * cs - k1 * sn : k1 * cs + k0 * sn;
                v_tile[i] = V_now[raw_base + d];
            }}
        }}
        __syncthreads();

        for (uint32_t t = tid; t < tile_n; t += blockDim.x) {{
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {{
                s += q_tile[d] * k_tile[t * head_dim + d];
            }}
            s *= score_scale;
            {softcap}
            s_score[t] = s;
        }}
        __syncthreads();

        if (tid == 0u) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                float s = s_score[t];
                float m_new = fmaxf(m, s);
                float alpha = expf(m - m_new);
                float pt = expf(s - m_new);
                l = l * alpha + pt;
                s_alpha[t] = alpha;
                s_weight[t] = pt;
                m = m_new;
            }}
            s_denom = l;
        }}
        __syncthreads();
        if (tid < head_dim) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                acc = acc * s_alpha[t] + s_weight[t] * v_tile[t * head_dim + tid];
            }}
        }}
        __syncthreads();
    }}

    if (tid < head_dim) {{
        out[(q_row * num_heads + q_head) * head_dim + tid] =
            (s_denom > 0.0f) ? (acc / s_denom) : 0.0f;
    }}
}}
",
        name = name,
        head_dim = a.head_dim,
        num_heads = a.num_heads,
        num_kv_heads = a.num_kv_heads,
        rope_theta = q_rope.rope_theta,
        rope_factor_tables = rope_factor_tables,
        rope_frequency_divisor = rope_frequency_divisor,
        window_size = a.window_size,
        score_scale = a.score_scale,
        softcap = softcap,
        Bc = BC,
    )
}

/// Emit a single-token BF16 Q/K/V projection → standard, linear, or Llama 3
/// static per-pair RoPE → attention megakernel.
///
/// One block owns one KV head and all Q heads that share it. The input
/// activation tile is therefore reused across those Q projections while K/V
/// are projected exactly once. Rotated K and V are persisted before the same
/// block consumes the complete cache, avoiding Q/K/V output allocations and
/// every launch between the input projection and attention output.
#[allow(clippy::too_many_arguments)]
pub fn emit_decode_qkv_rope_attention_kernel(
    q: &MatMul,
    k: &MatMul,
    v: &MatMul,
    q_rope: &RotaryPositionEmbedding,
    a: &Attention,
    biased: bool,
    qk_norms: Option<(&Norm, &Norm)>,
    name: &str,
) -> String {
    let mut source = emit_decode_qkv_rope_attention_kernel_variant(
        q, k, v, q_rope, a, biased, qk_norms, name, false,
    );
    source.push_str(&emit_decode_qkv_rope_attention_kernel_variant(
        q,
        k,
        v,
        q_rope,
        a,
        biased,
        qk_norms,
        &format!("{name}_batched"),
        true,
    ));
    source
}

#[allow(clippy::too_many_arguments)]
fn emit_decode_qkv_rope_attention_kernel_variant(
    _q: &MatMul,
    _k: &MatMul,
    _v: &MatMul,
    q_rope: &RotaryPositionEmbedding,
    a: &Attention,
    biased: bool,
    qk_norms: Option<(&Norm, &Norm)>,
    name: &str,
    batched: bool,
) -> String {
    const K_TILE: u32 = 256;
    const CACHE_TILE: u32 = 16;
    const MAX_PROJECTION_OUTPUTS_PER_WARP: u32 = 4;
    let bias_args = if biased {
        ", const float* Q_bias, const float* K_bias, const float* V_bias"
    } else {
        ""
    };
    let (rope_factor_tables, rope_frequency_divisor) =
        emit_fused_rope_frequency_scaling(&q_rope.scaling, name);
    let rope_frequency_divisor = rope_frequency_divisor.replace("[pair]", "[dim]");
    let norm_args = if qk_norms.is_some() {
        ", const float* Q_norm_gamma, const float* K_norm_gamma"
    } else {
        ""
    };
    let norm_shared = if qk_norms.is_some() {
        format!(
            "    constexpr uint32_t NORM_WARPS = head_dim / 32u;
    __shared__ float q_norm_sums[{q_per_kv}][NORM_WARPS];
    __shared__ float k_norm_sums[NORM_WARPS];
    __shared__ float q_inv_rms[{q_per_kv}];
    __shared__ float k_inv_rms;
",
            q_per_kv = a.num_heads / a.num_kv_heads,
        )
    } else {
        String::new()
    };
    let norm_body = if let Some((q_norm, k_norm)) = qk_norms {
        format!(
            "
    // Per-head Q/K RMSNorm (Qwen 3 / Gemma 3). head_dim is a
    // warp-aligned blockDim.x, so each q_local row uses the same reduction
    // order as the standalone one-block-per-head Norm kernel.
    uint32_t norm_lane = dim & 31u;
    uint32_t norm_warp = dim >> 5;
    float q_square = q_projected[q_local * head_dim + dim];
    q_square *= q_square;
    for (int offset = 16; offset > 0; offset >>= 1) {{
        q_square += __shfl_down_sync(0xFFFFFFFFu, q_square, offset);
    }}
    if (norm_lane == 0u) q_norm_sums[q_local][norm_warp] = q_square;

    if (q_local == 0u) {{
        float k_square = k_projected[dim];
        k_square *= k_square;
        for (int offset = 16; offset > 0; offset >>= 1) {{
            k_square += __shfl_down_sync(0xFFFFFFFFu, k_square, offset);
        }}
        if (norm_lane == 0u) k_norm_sums[norm_warp] = k_square;
    }}
    __syncthreads();

    if (norm_warp == 0u) {{
        float q_total = dim < NORM_WARPS ? q_norm_sums[q_local][dim] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {{
            q_total += __shfl_down_sync(0xFFFFFFFFu, q_total, offset);
        }}
        if (norm_lane == 0u) {{
            q_inv_rms[q_local] =
                rsqrtf(q_total / (float)head_dim + {q_epsilon:e}f);
        }}
        if (q_local == 0u) {{
            float k_total = dim < NORM_WARPS ? k_norm_sums[dim] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {{
                k_total += __shfl_down_sync(0xFFFFFFFFu, k_total, offset);
            }}
            if (norm_lane == 0u) {{
                k_inv_rms = rsqrtf(k_total / (float)head_dim + {k_epsilon:e}f);
            }}
        }}
    }}
    __syncthreads();
    q_projected[q_local * head_dim + dim] *= q_inv_rms[q_local] * Q_norm_gamma[dim];
    if (q_local == 0u) {{
        k_projected[dim] *= k_inv_rms * K_norm_gamma[dim];
    }}
    __syncthreads();
",
            q_epsilon = q_norm.epsilon,
            k_epsilon = k_norm.epsilon,
        )
    } else {
        String::new()
    };
    let softcap = if a.score_softcap > 0.0 {
        format!("score = {0:e}f * tanhf(score / {0:e}f);", a.score_softcap)
    } else {
        String::new()
    };
    let cooperative_softcap = if a.score_softcap > 0.0 {
        format!("score = {0:e}f * tanhf(score / {0:e}f);", a.score_softcap)
    } else {
        String::new()
    };
    let (score_shared, score_body, score_finalize) = if a.head_dim >= 32 && a.head_dim % 32 == 0 {
        (
            format!(
                "    __shared__ float score_warp_sums[{}][{}][{}];\n",
                a.num_heads / a.num_kv_heads,
                CACHE_TILE,
                a.head_dim / 32,
            ),
            "            // Every head row reduces its score cooperatively. Warp-aligned
            // head dimensions keep each warp within one q_local row.
            uint32_t score_lane = dim & 31u;
            uint32_t score_warp = dim >> 5;
            float score_partial = q_projected[q_base + dim] *
                k_tile[tile_row * head_dim + dim];
            for (int offset = 16; offset > 0; offset >>= 1) {
                score_partial += __shfl_down_sync(
                    0xFFFFFFFFu, score_partial, offset);
            }
            if (score_lane == 0u) {
                score_warp_sums[q_local][tile_row][score_warp] = score_partial;
            }
"
            .to_owned(),
            format!(
                "        // One warp per Q head finishes every score in the cache tile,
        // then its first lane advances the exact sequential online-softmax
        // state and stages coefficients for all value lanes.
        uint32_t score_lane = dim & 31u;
        uint32_t score_warp = dim >> 5;
        if (score_warp == 0u) {{
            for (uint32_t tile_row = 0; tile_row < tile_n; ++tile_row) {{
                float score = score_lane < {score_warps}u
                    ? score_warp_sums[q_local][tile_row][score_lane]
                    : 0.0f;
                for (int offset = 16; offset > 0; offset >>= 1) {{
                    score += __shfl_down_sync(0xFFFFFFFFu, score, offset);
                }}
                if (score_lane == 0u) {{
                    score *= {score_scale:e}f;
                {softcap}
                    float next_max = fmaxf(
                        softmax_running_max[q_local], score);
                    softmax_alpha[q_local][tile_row] = expf(
                        softmax_running_max[q_local] - next_max);
                    softmax_probability[q_local][tile_row] = expf(
                        score - next_max);
                    softmax_running_max[q_local] = next_max;
                    softmax_denominator[q_local] =
                        softmax_denominator[q_local] *
                            softmax_alpha[q_local][tile_row] +
                        softmax_probability[q_local][tile_row];
                }}
            }}
        }}
",
                score_warps = a.head_dim / 32,
                score_scale = a.score_scale,
                softcap = cooperative_softcap,
            ),
        )
    } else {
        (
            format!(
                "    __shared__ float score_tile[{}][{}];\n",
                a.num_heads / a.num_kv_heads,
                CACHE_TILE,
            ),
            format!(
                "            // Unusual sub-warp or non-warp-aligned heads retain the
            // scalar score path rather than mixing dimensions across heads.
            if (dim == 0u) {{
                float score = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) {{
                    score = fmaf(
                        q_projected[q_base + d],
                        k_tile[tile_row * head_dim + d],
                        score);
                }}
                score *= {score_scale:e}f;
                {softcap}
                score_tile[q_local][tile_row] = score;
            }}
",
                score_scale = a.score_scale,
                softcap = softcap,
            ),
            "        if (dim == 0u) {
            for (uint32_t tile_row = 0; tile_row < tile_n; ++tile_row) {
                float score = score_tile[q_local][tile_row];
                float next_max = fmaxf(
                    softmax_running_max[q_local], score);
                softmax_alpha[q_local][tile_row] = expf(
                    softmax_running_max[q_local] - next_max);
                softmax_probability[q_local][tile_row] = expf(
                    score - next_max);
                softmax_running_max[q_local] = next_max;
                softmax_denominator[q_local] =
                    softmax_denominator[q_local] *
                        softmax_alpha[q_local][tile_row] +
                    softmax_probability[q_local][tile_row];
            }
        }
"
            .to_owned(),
        )
    };
    let projection_slot = |slot: u32, body: String| {
        if slot < 2 {
            body
        } else {
            format!("#if __CUDA_ARCH__ < 900\n{body}#endif\n")
        }
    };
    let projection_init = (0..MAX_PROJECTION_OUTPUTS_PER_WARP)
        .map(|slot| {
            projection_slot(
                slot,
                format!(
                    "        uint32_t projection_col_{slot} =
            round_base + projection_warp * PROJECTION_OUTPUTS_PER_WARP + {slot}u;
        const __nv_bfloat16* projection_weight_{slot} = Q_weight;
        uint32_t projection_weight_col_{slot} =
            kv_head * q_group_width + projection_col_{slot};
        if (projection_col_{slot} >= q_group_width + head_dim) {{
            projection_weight_{slot} = V_weight;
            projection_weight_col_{slot} =
                kv_head * head_dim + projection_col_{slot} - q_group_width - head_dim;
        }} else if (projection_col_{slot} >= q_group_width) {{
            projection_weight_{slot} = K_weight;
            projection_weight_col_{slot} =
                kv_head * head_dim + projection_col_{slot} - q_group_width;
        }}
        float projection_acc_{slot} = 0.0f;
"
                ),
            )
        })
        .collect::<String>();
    let projection_accumulate = (0..MAX_PROJECTION_OUTPUTS_PER_WARP)
        .map(|slot| {
            projection_slot(
                slot,
                format!(
                    "                if (projection_col_{slot} < projection_cols) {{
                    projection_acc_{slot} = fmaf(
                        activation,
                        __bfloat162float(projection_weight_{slot}[
                            projection_weight_col_{slot} * hidden_size + weight_k]),
                        projection_acc_{slot});
                }}
"
                ),
            )
        })
        .collect::<String>();
    let projection_accumulate_pair = (0..MAX_PROJECTION_OUTPUTS_PER_WARP)
        .map(|slot| {
            projection_slot(
                slot,
                format!(
                    "                if (projection_col_{slot} < projection_cols) {{
                    const __nv_bfloat162 packed_weight_{slot} =
                        *reinterpret_cast<const __nv_bfloat162*>(
                            &projection_weight_{slot}[
                                projection_weight_col_{slot} * hidden_size + weight_k]);
                    projection_acc_{slot} = fmaf(
                        activation_0,
                        __bfloat162float(packed_weight_{slot}.x),
                        projection_acc_{slot});
                    projection_acc_{slot} = fmaf(
                        activation_1,
                        __bfloat162float(packed_weight_{slot}.y),
                        projection_acc_{slot});
                }}
"
                ),
            )
        })
        .collect::<String>();
    let projection_k_loop = if _q.k % 2 == 0 {
        format!(
            "            // Major decoder widths are pair-aligned. Each lane loads one
            // packed BF16 pair per output row, halving weight-load and loop
            // instructions while retaining F32 activation/accumulation.
            for (uint32_t local_pair = projection_lane;
                 local_pair < tile_n / 2u;
                 local_pair += projection_warp_width) {{
                uint32_t local_k = local_pair * 2u;
                uint32_t weight_k = tile_k + local_k;
                float activation_0 = activation_tile[local_k];
                float activation_1 = activation_tile[local_k + 1u];
{projection_accumulate_pair}\
            }}
"
        )
    } else {
        format!(
            "            for (uint32_t local_k = projection_lane; local_k < tile_n;
                 local_k += projection_warp_width) {{
                uint32_t weight_k = tile_k + local_k;
                float activation = activation_tile[local_k];
{projection_accumulate}\
            }}
"
        )
    };
    let projection_shuffle = (0..MAX_PROJECTION_OUTPUTS_PER_WARP)
        .map(|slot| {
            projection_slot(
                slot,
                format!(
                    "            float projection_other_{slot} = __shfl_down_sync(
                projection_mask, projection_acc_{slot}, offset);
"
                ),
            )
        })
        .collect::<String>();
    let projection_reduce = (0..MAX_PROJECTION_OUTPUTS_PER_WARP)
        .map(|slot| {
            projection_slot(
                slot,
                format!("                projection_acc_{slot} += projection_other_{slot};\n"),
            )
        })
        .collect::<String>();
    let projection_store = (0..MAX_PROJECTION_OUTPUTS_PER_WARP)
        .map(|slot| {
            let (q_index, q_bias) = if biased {
                (
                    format!(
                        "                uint32_t projection_q_col_{slot} =
                    kv_head * q_group_width + projection_col_{slot};
"
                    ),
                    format!(" + Q_bias[projection_q_col_{slot}]"),
                )
            } else {
                (String::new(), String::new())
            };
            let (k_index, k_bias) = if biased {
                (
                    format!(
                        "                uint32_t projection_kv_col_{slot} =
                    kv_head * head_dim + projection_col_{slot} - q_group_width;
"
                    ),
                    format!(" + K_bias[projection_kv_col_{slot}]"),
                )
            } else {
                (String::new(), String::new())
            };
            let (v_index, v_bias) = if biased {
                (
                    format!(
                        "                uint32_t projection_kv_col_{slot} =
                    kv_head * head_dim + projection_col_{slot} - q_group_width - head_dim;
"
                    ),
                    format!(" + V_bias[projection_kv_col_{slot}]"),
                )
            } else {
                (String::new(), String::new())
            };
            projection_slot(
                slot,
                format!(
                    "            if (projection_col_{slot} < q_group_width) {{
{q_index}\
                q_projected[projection_col_{slot}] = projection_acc_{slot}{q_bias};
            }} else if (projection_col_{slot} < q_group_width + head_dim) {{
{k_index}\
                k_projected[projection_col_{slot} - q_group_width] =
                    projection_acc_{slot}{k_bias};
            }} else if (projection_col_{slot} < projection_cols) {{
{v_index}\
                v_projected[projection_col_{slot} - q_group_width - head_dim] =
                    projection_acc_{slot}{v_bias};
            }}
"
                ),
            )
        })
        .collect::<String>();
    let (cache_args, runtime_args, request_setup) = if batched {
        (
            "    const uint64_t* request_meta",
            ",\n    uint32_t num_requests",
            "    const uint32_t request = blockIdx.y;
    if (request >= num_requests) return;
    const uint32_t meta_base = request * 4u;
    float* K_cache = reinterpret_cast<float*>((uintptr_t)request_meta[meta_base]);
    float* V_cache = reinterpret_cast<float*>((uintptr_t)request_meta[meta_base + 1u]);
    const uint32_t seq_len = (uint32_t)request_meta[meta_base + 2u];
    const uint32_t past_len = (uint32_t)request_meta[meta_base + 3u];
    const float* request_input = input + request * hidden_size;
    float* request_out = out + request * num_heads * head_dim;
",
        )
    } else {
        (
            "    float* K_cache,\n    float* V_cache",
            ",\n    uint32_t seq_len,\n    uint32_t past_len",
            "    const float* request_input = input;
    float* request_out = out;
",
        )
    };
    format!(
        "{rope_factor_tables}__global__ void {name}(
    const float* input,
    const __nv_bfloat16* Q_weight,
    const __nv_bfloat16* K_weight,
    const __nv_bfloat16* V_weight{bias_args}{norm_args},
{cache_args},
    float* out,
    uint32_t hidden_size{runtime_args}) {{
    const uint32_t head_dim = {head_dim}u;
    const uint32_t half = head_dim / 2u;
    const uint32_t num_heads = {num_heads}u;
    const uint32_t num_kv_heads = {num_kv_heads}u;
    const uint32_t q_per_kv = num_heads / num_kv_heads;
    const uint32_t q_group_width = q_per_kv * head_dim;
    const uint32_t projection_cols = q_group_width + 2u * head_dim;
    const uint32_t kv_head = blockIdx.x;
    const uint32_t dim = threadIdx.x;
    const uint32_t q_local = threadIdx.y;
    const uint32_t q_head = kv_head * q_per_kv + q_local;
    const uint32_t linear_tid = q_local * head_dim + dim;
    const uint32_t block_threads = head_dim * q_per_kv;
    const uint32_t kv_stride = num_kv_heads * head_dim;
    const uint32_t q_col = q_head * head_dim + dim;
    const uint32_t kv_col = kv_head * head_dim + dim;
{request_setup}

    __shared__ float activation_tile[{K_TILE}];
    __shared__ float q_projected[{q_shared}];
    __shared__ float k_projected[{head_dim}];
    __shared__ float v_projected[{head_dim}];
    __shared__ float rope_cos[{half}];
    __shared__ float rope_sin[{half}];
    __shared__ float k_tile[{CACHE_TILE} * {head_dim}];
    __shared__ float v_tile[{CACHE_TILE} * {head_dim}];
    __shared__ float softmax_running_max[{q_per_kv}];
    __shared__ float softmax_alpha[{q_per_kv}][{CACHE_TILE}];
    __shared__ float softmax_probability[{q_per_kv}][{CACHE_TILE}];
    __shared__ float softmax_denominator[{q_per_kv}];
{score_shared}\
{norm_shared}

    // Ada uses four output rows per warp to amortize each activation-tile
    // load without changing shared-memory-limited occupancy. Hopper keeps two
    // rows because its lower register tier admits more resident blocks.
#if __CUDA_ARCH__ >= 900
    constexpr uint32_t PROJECTION_OUTPUTS_PER_WARP = 2u;
#else
    constexpr uint32_t PROJECTION_OUTPUTS_PER_WARP = 4u;
#endif
    const uint32_t projection_warp = linear_tid >> 5;
    const uint32_t projection_lane = linear_tid & 31u;
    const uint32_t projection_warps = (block_threads + 31u) / 32u;
    const uint32_t projection_warp_width =
        block_threads - projection_warp * 32u < 32u
            ? block_threads - projection_warp * 32u
            : 32u;
    const uint32_t projection_mask = __activemask();
    const uint32_t projection_round_width =
        projection_warps * PROJECTION_OUTPUTS_PER_WARP;
    for (uint32_t round_base = 0; round_base < projection_cols;
         round_base += projection_round_width) {{
{projection_init}
        for (uint32_t tile_k = 0; tile_k < hidden_size; tile_k += {K_TILE}u) {{
            for (uint32_t load = linear_tid; load < {K_TILE}u; load += block_threads) {{
                uint32_t source_k = tile_k + load;
                activation_tile[load] = source_k < hidden_size ? request_input[source_k] : 0.0f;
            }}
            __syncthreads();
            uint32_t tile_n = hidden_size - tile_k;
            if (tile_n > {K_TILE}u) tile_n = {K_TILE}u;
{projection_k_loop}\
            __syncthreads();
        }}

        for (int offset = 16; offset > 0; offset >>= 1) {{
{projection_shuffle}
            if (projection_lane + (uint32_t)offset < projection_warp_width) {{
{projection_reduce}
            }}
        }}
        if (projection_lane == 0u) {{
{projection_store}
        }}
    }}
    __syncthreads();
{norm_body}

    // RoPE angles depend only on the pair and position, not the Q head.
    // Compute each pair once instead of repeating both halves for every Q
    // head in this KV-owned block.
    if (q_local == 0u && dim < half) {{
        float freq = powf({rope_theta:e}f, -2.0f * (float)dim / (float)head_dim){rope_frequency_divisor};
        float angle = (float)past_len * freq;
        rope_cos[dim] = cosf(angle);
        rope_sin[dim] = sinf(angle);
    }}
    __syncthreads();
    uint32_t pair = dim < half ? dim : dim - half;
    uint32_t q_base = q_local * head_dim;
    // One thread owns both halves of a pair, so projected Q/K can be rotated
    // in place without a shared-memory read/write race.
    if (dim < half) {{
        float cs = rope_cos[dim];
        float sn = rope_sin[dim];
        float q0 = q_projected[q_base + dim];
        float q1 = q_projected[q_base + half + dim];
        q_projected[q_base + dim] = q0 * cs - q1 * sn;
        q_projected[q_base + half + dim] = q1 * cs + q0 * sn;
    }}
    if (q_local == 0u && dim < half) {{
        float cs = rope_cos[dim];
        float sn = rope_sin[dim];
        float k0 = k_projected[pair];
        float k1 = k_projected[half + pair];
        k_projected[dim] = k0 * cs - k1 * sn;
        k_projected[half + dim] = k1 * cs + k0 * sn;
    }}
    __syncthreads();

    if (q_local == 0u) {{
        uint32_t cache_index = past_len * kv_stride + kv_col;
        K_cache[cache_index] = k_projected[dim];
        V_cache[cache_index] = v_projected[dim];
    }}
    __syncthreads();

    uint32_t first = 0u;
    if ({window_size}u > 0u && seq_len > {window_size}u) first = seq_len - {window_size}u;
    if (dim == 0u) {{
        softmax_running_max[q_local] = -INFINITY;
        softmax_denominator[q_local] = 0.0f;
    }}
    __syncthreads();
    float accumulator = 0.0f;
    for (uint32_t tile_start = first; tile_start < seq_len; tile_start += {CACHE_TILE}u) {{
        uint32_t tile_n = seq_len - tile_start;
        if (tile_n > {CACHE_TILE}u) tile_n = {CACHE_TILE}u;
        uint32_t tile_values = tile_n * head_dim;
        for (uint32_t load = linear_tid; load < tile_values; load += block_threads) {{
            uint32_t cache_row = tile_start + load / head_dim;
            uint32_t cache_dim = load % head_dim;
            uint32_t cache_index = cache_row * kv_stride + kv_head * head_dim + cache_dim;
            k_tile[load] = K_cache[cache_index];
            v_tile[load] = V_cache[cache_index];
        }}
        __syncthreads();

        for (uint32_t tile_row = 0; tile_row < tile_n; ++tile_row) {{
{score_body}
        }}
        __syncthreads();
{score_finalize}
        __syncthreads();
        // Coefficients retain the token order of the scalar online-softmax
        // recurrence, while every value lane consumes the complete tile.
        for (uint32_t tile_row = 0; tile_row < tile_n; ++tile_row) {{
            accumulator =
                accumulator * softmax_alpha[q_local][tile_row] +
                softmax_probability[q_local][tile_row] *
                    v_tile[tile_row * head_dim + dim];
        }}
        // Protect the shared K/V tile until every value lane has consumed it.
        __syncthreads();
    }}
    float denominator = softmax_denominator[q_local];
    request_out[q_col] = denominator > 0.0f ? accumulator / denominator : 0.0f;
}}
",
        name = name,
        bias_args = bias_args,
        norm_args = norm_args,
        head_dim = a.head_dim,
        half = a.head_dim / 2,
        num_heads = a.num_heads,
        num_kv_heads = a.num_kv_heads,
        q_per_kv = a.num_heads / a.num_kv_heads,
        q_shared = a.num_heads / a.num_kv_heads * a.head_dim,
        rope_theta = q_rope.rope_theta,
        rope_factor_tables = rope_factor_tables,
        rope_frequency_divisor = rope_frequency_divisor,
        window_size = a.window_size,
        score_shared = score_shared,
        score_body = score_body,
        score_finalize = score_finalize,
        norm_shared = norm_shared,
        norm_body = norm_body,
        projection_init = projection_init,
        projection_k_loop = projection_k_loop,
        projection_shuffle = projection_shuffle,
        projection_reduce = projection_reduce,
        projection_store = projection_store,
        cache_args = cache_args,
        runtime_args = runtime_args,
        request_setup = request_setup,
        K_TILE = K_TILE,
        CACHE_TILE = CACHE_TILE,
    )
}

/// Emit a flash-attention-style tiled CUDA kernel for `Op::Attention`.
///
/// One thread block per (query row, Q head); launch with
/// `blockDim.x = head_dim` (one thread per output dim). K and V are
/// loaded once per K-tile from global memory into shared memory; the
/// Q tile lives in shared memory too. Online-softmax (running max +
/// running sum + rescaled accumulator) avoids materializing the full
/// `(seq_len,)` score row, matching the numerically-stable softmax in
/// the CPU reference.
///
/// Semantics mirror `run_attention_multi_token_with_cache` in
/// `crates/smid-runtime/src/engine.rs:1907` (and the single-token
/// `run_attention_with_cache` at `:1832`):
///   - RoPE is already applied to Q and K upstream — this kernel does
///     NOT re-apply RoPE.
///   - Historical K and V come from the KV cache. Current rows are read
///     directly from K_now/V_now and appended to the cache by the same
///     launch, avoiding two cache-copy launches without requiring a
///     cross-block barrier.
///   - Causal mask: query row `r` (absolute position `past_len + r`)
///     attends through itself, starting at zero for global attention or
///     at the configured sliding-window boundary.
///   - GQA: Q head `h` maps to KV head `h / (num_heads / num_kv_heads)`.
///   - Scaling and optional tanh softcap are baked from the attention op.
///   - Output: `(num_rows, num_heads * head_dim)` flat, feeding o_proj.
///
/// Kernel signature (the engine dispatch — registering + launching
/// this kernel from `engine.rs` — is a deliberate follow-up owned by
/// a separate workstream):
/// ```text
/// __global__ void <name>(
///     const float* Q,         // (num_rows, num_heads, head_dim)
///     const float* K_now,     // (num_rows, num_kv_heads, head_dim)
///     const float* V_now,     // (num_rows, num_kv_heads, head_dim)
///     float* K_cache,         // (capacity, num_kv_heads, head_dim)
///     float* V_cache,         // (capacity, num_kv_heads, head_dim)
///     float* out,             // (num_rows, num_heads, head_dim)
///     uint32_t num_rows,
///     uint32_t seq_len,       // post-append cache length
///     uint32_t past_len);     // pre-append cache length (causal offset)
/// ```
///
/// First cut: correct, real flash-attention structure. The per-K-tile
/// score computation is distributed across the first `Bc` threads of
/// the block (one K col each); the redundant dot-product loop is
/// `head_dim` wide per thread but only `Bc` threads run it. L1 silicon
/// verification and fusion with the upstream QKV matmul group are
/// follow-ups.
fn emit_attention_kernel(a: &Attention, name: &str) -> String {
    /// K/V tile columns per shared-memory tile. Must be `<= head_dim`
    /// for the score-distribution scheme below (threads `0..Bc-1` each
    /// own one K col). Holds for every real Llama-family head dim
    /// (64, 80, 96, 128, 256).
    const BC: u32 = 16;
    let softcap = if a.score_softcap > 0.0 {
        format!("s = {0:e}f * tanhf(s / {0:e}f);", a.score_softcap)
    } else {
        String::new()
    };

    format!(
        "__global__ void {name}(const float* Q, const float* K_now, const float* V_now,
                  float* K_cache, float* V_cache, float* out,
                  uint32_t num_rows, uint32_t seq_len, uint32_t past_len) {{
    // One block per (query row, Q head). Launch with blockDim.x = head_dim.
    uint32_t q_row = blockIdx.y;
    uint32_t q_head = blockIdx.x;
    if (q_row >= num_rows) return;
    uint32_t tid = threadIdx.x;
    const uint32_t head_dim = {head_dim}u;
    const uint32_t num_heads = {num_heads}u;
    const uint32_t num_kv_heads = {num_kv_heads}u;
    const uint32_t Bc = {Bc}u;
    const uint32_t kv_stride = num_kv_heads * head_dim;

    // GQA repeat: each KV head is shared across `group` Q heads.
    const uint32_t group = num_heads / (num_kv_heads > 0u ? num_kv_heads : 1u);
    const uint32_t kv_h = q_head / group;

    // Exactly one Q-head block per KV head persists this row. Attention
    // reads current rows from K_now/V_now below, so sibling blocks never
    // need a grid-wide barrier before scoring. Kernel completion makes the
    // append visible to the next layer invocation.
    if ((q_head % group) == 0u && tid < head_dim) {{
        uint32_t cache_idx =
            ((past_len + q_row) * num_kv_heads + kv_h) * head_dim + tid;
        uint32_t now_idx = (q_row * num_kv_heads + kv_h) * head_dim + tid;
        K_cache[cache_idx] = K_now[now_idx];
        V_cache[cache_idx] = V_now[now_idx];
    }}

    // Causal mask: query at absolute position (past_len + q_row)
    // attends to keys [0, past_len + q_row] inclusive.
    uint32_t allowed = past_len + q_row + 1u;
    if (allowed > seq_len) allowed = seq_len;
    uint32_t first = 0u;
    if ({window_size}u > 0u && allowed > {window_size}u) first = allowed - {window_size}u;

    const float score_scale = {score_scale:e}f;

    // Q tile in shared memory (this block owns one Q row, one Q head).
    // K/V tiles loaded once per K-tile from global memory.
    __shared__ float q_tile[{head_dim}];
    __shared__ float k_tile[{Bc} * {head_dim}];
    __shared__ float v_tile[{Bc} * {head_dim}];
    __shared__ float s_score[{Bc}];
    __shared__ float s_alpha[{Bc}];
    __shared__ float s_weight[{Bc}];
    __shared__ float s_denom;

    if (tid < head_dim) {{
        q_tile[tid] = Q[(q_row * num_heads + q_head) * head_dim + tid];
    }}
    __syncthreads();

    // Online-softmax state: running max m, running sum l, rescaled
    // accumulator acc (one per output dim owned by this thread).
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint32_t t0 = first; t0 < allowed; t0 += Bc) {{
        uint32_t tile_end = t0 + Bc;
        if (tile_end > allowed) tile_end = allowed;
        uint32_t tile_n = tile_end - t0;

        // Cooperative load of K and V tiles for KV head kv_h. Historical
        // rows come from cache; rows in this invocation come directly from
        // K_now/V_now, so no block waits on the cache append above.
        for (uint32_t i = tid; i < tile_n * head_dim; i += blockDim.x) {{
            uint32_t t = i / head_dim;
            uint32_t d = i % head_dim;
            uint32_t absolute_row = t0 + t;
            if (absolute_row < past_len) {{
                uint32_t base = absolute_row * kv_stride + kv_h * head_dim + d;
                k_tile[i] = K_cache[base];
                v_tile[i] = V_cache[base];
            }} else {{
                uint32_t current_row = absolute_row - past_len;
                uint32_t base = current_row * kv_stride + kv_h * head_dim + d;
                k_tile[i] = K_now[base];
                v_tile[i] = V_now[base];
            }}
        }}
        __syncthreads();

        // Score the K tile: one K col per thread (threads 0..tile_n-1).
        for (uint32_t t = tid; t < tile_n; t += blockDim.x) {{
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {{
                s += q_tile[d] * k_tile[t * head_dim + d];
            }}
            s *= score_scale;
            {softcap}
            s_score[t] = s;
        }}
        __syncthreads();

        // One lane owns the shared online-softmax scalar recurrence. The
        // remaining lanes consume its coefficients for their independent V
        // dimensions instead of redundantly evaluating every exponential.
        if (tid == 0u) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                float s = s_score[t];
                float m_new = fmaxf(m, s);
                float alpha = expf(m - m_new);
                float pt = expf(s - m_new);
                l = l * alpha + pt;
                s_alpha[t] = alpha;
                s_weight[t] = pt;
                m = m_new;
            }}
            s_denom = l;
        }}
        __syncthreads();
        if (tid < head_dim) {{
            for (uint32_t t = 0; t < tile_n; ++t) {{
                acc = acc * s_alpha[t] + s_weight[t] * v_tile[t * head_dim + tid];
            }}
        }}
        __syncthreads();
    }}

    // Normalize by the running sum and write this thread's output dim.
    if (tid < head_dim) {{
        out[(q_row * num_heads + q_head) * head_dim + tid] =
            (s_denom > 0.0f) ? (acc / s_denom) : 0.0f;
    }}
}}
",
        name = name,
        head_dim = a.head_dim,
        num_heads = a.num_heads,
        num_kv_heads = a.num_kv_heads,
        window_size = a.window_size,
        score_scale = a.score_scale,
        softcap = softcap,
        Bc = BC,
    )
}

/// Emit a Contract CUDA kernel for tensor contraction.
///
/// Phase 1: handles single-dimension contraction (generalized matmul).
/// Multi-dimension contractions fall back to the stub.
fn emit_contract_kernel(contract: &smid_ir::ops::Contract, name: &str) -> String {
    if contract.contract_dims.len() != 1 {
        return emit_contract_stub(name);
    }

    let (da, db) = contract.contract_dims[0];
    let k = contract.a_shape[da] as usize;

    // Compute strides for A and B to map from flat index.
    let a_strides: Vec<usize> = contract
        .a_shape
        .iter()
        .rev()
        .scan(1usize, |s, &dim| {
            let cur = *s;
            *s *= dim as usize;
            Some(cur)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let b_strides: Vec<usize> = contract
        .b_shape
        .iter()
        .rev()
        .scan(1usize, |s, &dim| {
            let cur = *s;
            *s *= dim as usize;
            Some(cur)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    // Output size = product of uncontracted dims of A * uncontracted dims of B
    let a_free_nelem: usize = contract
        .a_shape
        .iter()
        .enumerate()
        .filter(|&(d, _)| d != da)
        .map(|(_, &s)| s as usize)
        .product();
    let b_free_nelem: usize = contract
        .b_shape
        .iter()
        .enumerate()
        .filter(|&(d, _)| d != db)
        .map(|(_, &s)| s as usize)
        .product();
    let out_nelem = a_free_nelem * b_free_nelem;

    // Build index-decoding logic.
    // a_free_dims: list of (size, stride) for A's uncontracted dims (in order)
    let a_free_dims: Vec<(usize, usize)> = contract
        .a_shape
        .iter()
        .enumerate()
        .filter(|&(d, _)| d != da)
        .map(|(d, &sz)| (sz as usize, a_strides[d]))
        .collect();
    let b_free_dims: Vec<(usize, usize)> = contract
        .b_shape
        .iter()
        .enumerate()
        .filter(|&(d, _)| d != db)
        .map(|(d, &sz)| (sz as usize, b_strides[d]))
        .collect();

    let a_cont_stride = a_strides[da];
    let b_cont_stride = b_strides[db];

    let a_free_count = a_free_dims.len();
    let b_free_count = b_free_dims.len();

    // Build C string for decoding A flat index from tid.
    let mut a_decode = String::new();
    if a_free_count > 0 {
        a_decode.push_str(&format!("uint32_t a_free = tid % {}u;\n", a_free_nelem));
        a_decode.push_str("uint32_t a_flat = 0;\n");
        a_decode.push_str("uint32_t tmp = a_free;\n");
        for (i, (_sz, stride)) in a_free_dims.iter().enumerate().rev() {
            if i == 0 {
                a_decode.push_str(&format!("a_flat += tmp * {}u;\n", stride));
            } else {
                let divisor: usize = a_free_dims[..i].iter().map(|(s, _)| s).product();
                a_decode.push_str(&format!("a_flat += (tmp / {}u) * {}u;\n", divisor, stride));
                a_decode.push_str(&format!("tmp %= {}u;\n", divisor));
            }
        }
    } else {
        a_decode.push_str("uint32_t a_flat = 0;\n");
    }

    let mut b_decode = String::new();
    if b_free_count > 0 {
        b_decode.push_str(&format!(
            "uint32_t b_free = (tid / {}u) % {}u;\n",
            a_free_nelem, b_free_nelem
        ));
        b_decode.push_str("uint32_t b_flat = 0;\n");
        b_decode.push_str("uint32_t tmp = b_free;\n");
        for (i, (_sz, stride)) in b_free_dims.iter().enumerate().rev() {
            if i == 0 {
                b_decode.push_str(&format!("b_flat += tmp * {}u;\n", stride));
            } else {
                let divisor: usize = b_free_dims[..i].iter().map(|(s, _)| s).product();
                b_decode.push_str(&format!("b_flat += (tmp / {}u) * {}u;\n", divisor, stride));
                b_decode.push_str(&format!("tmp %= {}u;\n", divisor));
            }
        }
    } else {
        b_decode.push_str("uint32_t b_flat = 0;\n");
    }

    format!(
        "#include <stdint.h>\n\
__global__ void {name}(const float* a, const float* b, float* c) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= {out_nelem}u) return;

    {a_decode}
    {b_decode}

    float acc = 0.0f;
    for (uint32_t ci = 0; ci < {k}u; ++ci) {{
        uint32_t a_lin = a_flat + ci * {a_cont_stride}u;
        uint32_t b_lin = b_flat + ci * {b_cont_stride}u;
        acc += a[a_lin] * b[b_lin];
    }}
    c[tid] = acc;
}}\n",
        name = name,
        k = k,
        out_nelem = out_nelem,
        a_cont_stride = a_cont_stride,
        b_cont_stride = b_cont_stride,
        a_decode = a_decode,
        b_decode = b_decode,
    )
}

fn emit_contract_stub(name: &str) -> String {
    format!(
        "__global__ void {name}(const void* a, const void* b, void* c) {{
    // Contract stub — Phase 1: not yet implemented
}}\n",
        name = name
    )
}

/// Emit a Maddness-style LUT matmul kernel (gather + add pattern).
///
/// Phase 2: simplified scaffold.  The weight matrix is product-quantized
/// into `num_subspaces` subspaces, each with `num_centroids` centroids.
/// `codes` holds the per-row centroid index for each subspace.
/// `lut` holds precomputed partial products: lut[subspace][centroid][col].
/// The kernel gathers the appropriate LUT entry per subspace and accumulates.
pub fn emit_lut_matmul_kernel(
    _m: u32,
    _n: u32,
    num_subspaces: u32,
    num_centroids: u32,
    name: &str,
) -> String {
    format!(
        "__global__ void {name}(const float* a, const uint8_t* codes, const float* lut, float* c, uint32_t m, uint32_t n, uint32_t k) {{
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {{
        float acc = 0.0f;
        uint32_t subspace_size = k / {num_subspaces};
        for (uint32_t s = 0; s < {num_subspaces}; ++s) {{
            uint32_t code = codes[row * {num_subspaces} + s];
            float lut_val = lut[(s * {num_centroids} + code) * n + col];
            acc += lut_val;
        }}
        c[row * n + col] = acc;
    }}
}}
",
        name = name,
        num_subspaces = num_subspaces,
        num_centroids = num_centroids,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::ops::{DType, MatMul, RotaryPositionEmbedding};

    #[test]
    fn wmma_warp_override_accepts_bounded_power_of_two_candidates() {
        for warps in [1, 2, 4, 8] {
            let raw = warps.to_string();
            assert_eq!(parse_bf16_wmma_warps_per_block(Some(&raw)), warps);
        }
        for invalid in [None, Some("0"), Some("3"), Some("16"), Some("invalid")] {
            assert_eq!(
                parse_bf16_wmma_warps_per_block(invalid),
                BF16_WMMA_DEFAULT_WARPS_PER_BLOCK
            );
        }
    }

    #[test]
    fn softmax_kernel_does_not_confuse_row_count_with_width() {
        let kernel = emit_softmax_kernel(&Softmax { dim: 16 }, "test_softmax");
        assert!(kernel.contains("uint32_t row = blockIdx.x;"));
        assert!(!kernel.contains("row >= dim"));
        assert!(kernel.contains("out[row * dim + i] = ev;"));
        assert!(kernel.contains("s_partial[tid] = local_max;"));
        assert!(!kernel.contains("atomicMax"));
    }

    #[test]
    fn rope_kernel_uses_absolute_position_per_prefill_row() {
        let kernel = emit_rope_kernel(
            &RotaryPositionEmbedding {
                num_heads: 28,
                head_dim: 128,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 32_768,
                scaling: RopeScaling::None,
            },
            "test_rope",
        );
        assert!(kernel.contains(
            "uint32_t base_pos, uint32_t position_stride, uint32_t use_long, uint32_t nelem, uint32_t row_size"
        ));
        assert!(kernel.contains("uint32_t row = i / row_size;"));
        assert!(kernel.contains("(float)(base_pos + row * position_stride) * freq"));
        assert!(!kernel.contains("(float)pos * freq"));

        let explicit = emit_rope_positions_kernel(
            &RotaryPositionEmbedding {
                num_heads: 28,
                head_dim: 128,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 32_768,
                scaling: RopeScaling::None,
            },
            "test_rope_positions",
        );
        assert!(explicit.contains("const uint32_t* positions"));
        assert!(explicit.contains("(float)(positions[row]) * freq"));
        assert!(!explicit.contains("base_pos + row * position_stride"));
    }

    #[test]
    fn longrope_kernel_embeds_both_factor_schedules_and_attention_scale() {
        let kernel = emit_rope_kernel(
            &RotaryPositionEmbedding {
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
            },
            "test_longrope",
        );
        assert!(kernel.contains("test_longrope_short_factors[2]"));
        assert!(kernel.contains("test_longrope_long_factors[2]"));
        assert!(kernel.contains("use_long ? test_longrope_long_factors[pair_idx]"));
        assert!(kernel.contains("/ factor"));
        assert!(kernel.contains("cosf(angle) * 1.25"));
        assert!(kernel.contains("sinf(angle) * 1.25"));
    }

    #[test]
    fn llama3_rope_kernel_embeds_piecewise_factors_without_attention_scale() {
        let kernel = emit_rope_kernel(
            &RotaryPositionEmbedding {
                num_heads: 1,
                head_dim: 4,
                rope_theta: 500_000.0,
                max_position_embeddings: 131_072,
                scaling: RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
                    factors: vec![1.0, 8.0],
                }),
            },
            "test_llama3_rope",
        );
        assert!(kernel.contains("test_llama3_rope_llama3_factors[2]"));
        assert!(kernel.contains("test_llama3_rope_llama3_factors[pair_idx]"));
        assert!(!kernel.contains("_short_factors"));
        assert!(!kernel.contains("_long_factors"));
        assert!(kernel.contains("cosf(angle) * 1e0f"));
    }

    #[test]
    fn linear_rope_kernel_embeds_uniform_factor() {
        let kernel = emit_rope_kernel(
            &RotaryPositionEmbedding {
                num_heads: 1,
                head_dim: 4,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 131_072,
                scaling: RopeScaling::Linear(smid_ir::ops::LinearRopeScaling { factor: 8.0 }),
            },
            "test_linear_rope",
        );
        assert!(kernel.contains("float factor = 8.000000000e0f"));
        assert!(kernel.contains("/ factor"));
        assert!(!kernel.contains("_factors["));
    }

    #[test]
    fn tensorcore_kernel_emitted_for_aligned_fp16() {
        let m = MatMul {
            m: 128,
            n: 128,
            k: 128,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        };
        let kernel = emit_matmul_kernel(&m, "test_tc");
        // `mma.h` is now included at .cu file scope by the emitter
        // (it has overloaded C++ operators that can't live inside
        // the kernel's `extern "C"` wrapper).
        assert!(!kernel.contains("#include <mma.h>"));
        assert!(kernel.contains("nvcuda::wmma"));
        assert!(kernel.contains("load_matrix_sync"));
        assert!(kernel.contains("mma_sync"));
        assert!(kernel.contains("store_matrix_sync"));
        assert!(kernel.contains("fragment<accumulator"));
        // Should use __half for fp16.
        assert!(kernel.contains("const __half* a"));
    }

    #[test]
    fn tensorcore_kernel_emitted_for_aligned_bf16() {
        let m = MatMul {
            m: 64,
            n: 64,
            k: 64,
            a_dtype: DType::Bf16,
            b_dtype: DType::Bf16,
            c_dtype: DType::Bf16,
            b_is_weight: false,
            weight_name: None,
        };
        let kernel = emit_matmul_kernel(&m, "test_tc_bf16");
        assert!(!kernel.contains("#include <mma.h>"));
        assert!(kernel.contains("__nv_bfloat16"));
    }

    #[test]
    fn naive_kernel_for_small_shapes() {
        let m = MatMul {
            m: 7,
            n: 13,
            k: 29,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        };
        let kernel = emit_matmul_kernel(&m, "test_small");
        assert!(!kernel.contains("wmma"));
        assert!(kernel.contains("__half2float"));
    }

    #[test]
    fn naive_kernel_for_unaligned_shapes() {
        let m = MatMul {
            m: 32,
            n: 33,
            k: 64,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        };
        let kernel = emit_matmul_kernel(&m, "test_unaligned");
        assert!(!kernel.contains("wmma"));
        assert!(kernel.contains("__half2float"));
    }

    #[test]
    fn naive_kernel_for_f32() {
        let m = MatMul {
            m: 128,
            n: 128,
            k: 128,
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
            b_is_weight: false,
            weight_name: None,
        };
        let kernel = emit_matmul_kernel(&m, "test_f32");
        assert!(!kernel.contains("wmma"));
        assert!(kernel.contains("float* a"));
    }

    #[test]
    fn lut_matmul_kernel_emitted() {
        let kernel = emit_lut_matmul_kernel(32, 64, 16, 256, "test_lut");
        assert!(kernel.contains("__global__ void test_lut"));
        assert!(kernel.contains("const uint8_t* codes"));
        assert!(kernel.contains("const float* lut"));
        // Gather + add pattern.
        assert!(kernel.contains("float lut_val = lut["));
        assert!(kernel.contains("acc += lut_val;"));
    }

    #[test]
    fn bf16_weight_matmul_kernel_emitted() {
        let mm = MatMul {
            m: 1,
            n: 576,
            k: 576,
            a_dtype: DType::F32,
            b_dtype: DType::Bf16,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some("layer_0.q_proj.weight".to_string()),
        };
        let kernel = emit_matmul_bf16weight_kernel(&mm, "smid_kernel_bf16");
        assert!(kernel.contains("__global__ void smid_kernel_bf16"));
        // f32 activation in, bf16 weight in, f32 output.
        assert!(kernel.contains("const float* a"));
        assert!(kernel.contains("const __nv_bfloat16* w"));
        assert!(kernel.contains("float* c"));
        // A and W are cooperatively tiled. The transposed shared-memory lookup
        // gives output column `tx` its HF weight row while global loads remain
        // contiguous across thread x.
        assert!(kernel.contains("constexpr uint32_t OUT_TILE = 32u"));
        assert!(kernel.contains("constexpr uint32_t THREADS = 16u"));
        assert!(kernel.contains("constexpr uint32_t K_TILE = 16u"));
        assert!(kernel.contains("__shared__ float a_tile[OUT_TILE][K_TILE]"));
        assert!(kernel.contains("__shared__ __nv_bfloat16 w_tile[OUT_TILE][K_TILE + 1]"));
        assert!(kernel.contains("a[row0 * k + operand_k]"));
        assert!(kernel.contains("a[row1 * k + operand_k]"));
        assert!(kernel.contains("w[weight_col0 * k + operand_k]"));
        assert!(kernel.contains("w[weight_col1 * k + operand_k]"));
        assert!(kernel.contains("for (uint32_t load_k = tx; load_k < K_TILE; load_k += THREADS)"));
        assert!(kernel.contains("__bfloat162float(w_tile[tx][local_k])"));
        assert!(kernel.contains("__bfloat162float(w_tile[tx + THREADS][local_k])"));
        assert!(kernel.contains("acc11 = fmaf(a1, w1, acc11)"));
        assert_eq!(kernel.matches("__syncthreads()").count(), 2);
        // bf16 → f32 uses the dedicated intrinsic.
        assert!(kernel.contains("__bfloat162float"));
        assert!(kernel.contains("#pragma unroll"));
        assert_eq!(kernel.matches(" < m && col").count(), 4);
    }

    #[test]
    fn bf16_weight_matmul_wide_k_tile_preserves_ordered_inner_loop() {
        let mm = MatMul {
            m: 1,
            n: 576,
            k: 576,
            a_dtype: DType::F32,
            b_dtype: DType::Bf16,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some("layer_0.q_proj.weight".to_string()),
        };
        let kernel = emit_matmul_bf16weight_kernel_with_k_tile(&mm, "smid_kernel_bf16_k32", 32);
        assert!(kernel.contains("__global__ void smid_kernel_bf16_k32"));
        assert!(kernel.contains("constexpr uint32_t K_TILE = 32u"));
        assert!(kernel.contains("load_k += THREADS"));
        assert!(kernel.contains("for (uint32_t local_k = 0; local_k < K_TILE; ++local_k)"));
        assert_eq!(kernel.matches("__syncthreads()").count(), 2);
    }

    #[test]
    fn bf16_weight_gemv_shares_activations_across_output_warps() {
        let kernel = emit_matmul_bf16weight_gemv_kernel("smid_kernel_bf16_gemv");
        assert!(kernel.contains("__global__ void smid_kernel_bf16_gemv"));
        assert!(kernel.contains("constexpr uint32_t WARPS_PER_BLOCK = 8u"));
        assert!(kernel.contains("constexpr uint32_t K_TILE = 256u"));
        assert!(kernel.contains("__shared__ float a_tile[K_TILE]"));
        assert!(kernel.contains("uint32_t warp = tid >> 5"));
        assert!(kernel.contains("uint32_t lane = tid & 31u"));
        assert!(kernel.contains("uint32_t col = blockIdx.x * WARPS_PER_BLOCK + warp"));
        assert!(kernel.contains("uint32_t row = blockIdx.y"));
        assert!(kernel.contains("a_tile[tid] = activation_k < k"));
        assert!(kernel.contains("for (uint32_t local_k = lane; local_k < K_TILE; local_k += 32u)"));
        assert!(kernel.contains("w[col * k + weight_k]"));
        assert_eq!(kernel.matches("__syncthreads()").count(), 2);
        assert!(kernel.contains("__shfl_down_sync(0xFFFFFFFFu, acc, offset)"));
        assert!(kernel.contains("if (active && lane == 0)"));

        let packed = emit_matmul_bf16weight_gemv_packed_kernel("smid_kernel_bf16_gemv_packed");
        assert!(packed.contains("__global__ void smid_kernel_bf16_gemv_packed"));
        assert!(packed.contains("local_pair = lane"));
        assert!(packed.contains("const __nv_bfloat162 packed_weight"));
        assert!(packed.contains("__bfloat162float(packed_weight.x)"));
        assert!(packed.contains("__bfloat162float(packed_weight.y)"));
        assert!(!packed.contains("float wv ="));
    }

    #[test]
    fn bf16_matmul_emits_dual_kernel_when_tile_aligned() {
        // Every promoted matmul carries the decode GEMV companion. Because
        // 576 is also a multiple of 16, the WMMA companion is present too.
        let mm = MatMul {
            m: 1,
            n: 576,
            k: 576,
            a_dtype: DType::F32,
            b_dtype: DType::Bf16,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some("layer_0.q_proj.weight".to_string()),
        };
        let kernel = emit_matmul_kernel(&mm, "smid_kernel_7");
        assert!(kernel.contains("__global__ void smid_kernel_7("));
        assert!(kernel.contains("__global__ void smid_kernel_7_k32("));
        assert!(kernel.contains("__global__ void smid_kernel_7_gemv("));
        assert!(kernel.contains("__global__ void smid_kernel_7_gemv_packed("));
        assert!(kernel.contains("__global__ void smid_kernel_7_tc("));
    }

    #[test]
    fn bf16_matmul_only_naive_when_not_aligned() {
        // 49152 is a multiple of 16, but if k were 7 (intentionally
        // odd here for the test, even though real Llama-family
        // checkpoints never produce this), only the naive kernel
        // should appear — WMMA needs k%16==0.
        let mm = MatMul {
            m: 1,
            n: 49152,
            k: 7,
            a_dtype: DType::F32,
            b_dtype: DType::Bf16,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: None,
        };
        let kernel = emit_matmul_kernel(&mm, "smid_kernel_42");
        assert!(kernel.contains("__global__ void smid_kernel_42("));
        assert!(kernel.contains("__global__ void smid_kernel_42_k32("));
        assert!(kernel.contains("__global__ void smid_kernel_42_gemv("));
        assert!(!kernel.contains("__global__ void smid_kernel_42_gemv_packed("));
        assert!(!kernel.contains("__global__ void smid_kernel_42_tc("));
    }

    #[test]
    fn decode_megakernel_folds_per_head_qk_rmsnorm() {
        let projection = MatMul {
            m: 1,
            n: 128,
            k: 64,
            a_dtype: DType::F32,
            b_dtype: DType::Bf16,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some("W".into()),
        };
        let rope = RotaryPositionEmbedding {
            num_heads: 4,
            head_dim: 32,
            rope_theta: 10_000.0,
            max_position_embeddings: 4096,
            scaling: RopeScaling::None,
        };
        let attention = Attention {
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            cache_id: 0,
            window_size: 0,
            score_scale: 32.0f32.sqrt().recip(),
            score_softcap: 0.0,
        };
        let norm = Norm {
            normalized_shape: vec![32],
            has_gamma: true,
            has_beta: false,
            gamma_name: Some("QNorm".into()),
            epsilon: 1e-6,
            gamma_offset: 0.0,
        };
        let kernel = emit_decode_qkv_rope_attention_kernel(
            &projection,
            &projection,
            &projection,
            &rope,
            &attention,
            false,
            Some((&norm, &norm)),
            "smid_fused_qwen3",
        );
        let single = kernel
            .split("__global__ void smid_fused_qwen3_batched")
            .next()
            .expect("single-request megakernel source");
        assert!(kernel.contains("__global__ void smid_fused_qwen3_batched("));
        assert!(kernel.contains("const uint64_t* request_meta"));
        assert!(kernel.contains("const uint32_t request = blockIdx.y"));
        assert!(kernel.contains("request_meta[meta_base + 3u]"));
        assert!(kernel.contains("input + request * hidden_size"));
        assert!(kernel.contains("out + request * num_heads * head_dim"));
        assert!(kernel.contains("const float* Q_norm_gamma, const float* K_norm_gamma"));
        assert!(kernel.contains("__shared__ float q_norm_sums[2][NORM_WARPS]"));
        assert!(kernel.contains("__shared__ float k_norm_sums[NORM_WARPS]"));
        assert!(kernel.contains("q_inv_rms[q_local]"));
        assert!(kernel.contains("Q_norm_gamma[dim]"));
        assert!(kernel.contains("K_norm_gamma[dim]"));
        assert!(kernel.contains("rsqrtf(q_total / (float)head_dim + 1e-6f)"));
        assert!(kernel.contains("Ada uses four output rows per warp"));
        assert!(kernel.contains("local_pair = projection_lane"));
        assert!(kernel.contains("const __nv_bfloat162 packed_weight_0"));
        assert!(kernel.contains("__bfloat162float(packed_weight_0.x)"));
        assert!(kernel.contains("__bfloat162float(packed_weight_0.y)"));
        assert!(kernel.contains("projection_acc_1"));
        assert!(kernel.contains("projection_acc_3"));
        assert!(kernel.contains("#if __CUDA_ARCH__ >= 900"));
        assert!(kernel.contains("PROJECTION_OUTPUTS_PER_WARP = 2u"));
        assert!(kernel.contains("PROJECTION_OUTPUTS_PER_WARP = 4u"));
        assert!(kernel.contains("#if __CUDA_ARCH__ < 900"));
        assert!(kernel.contains("__shared__ float rope_cos[16]"));
        assert!(kernel.contains("q_local == 0u && dim < half"));
        assert!(!kernel.contains("q_rotated"));
        assert!(!kernel.contains("k_rotated"));
        assert!(kernel.contains("q_projected[q_base + half + dim] = q1 * cs + q0 * sn"));
        assert!(kernel.contains("k_projected[half + dim] = k1 * cs + k0 * sn"));
        assert_eq!(single.matches("cosf(angle)").count(), 1);
        assert_eq!(single.matches("sinf(angle)").count(), 1);
        assert!(kernel.contains("score_warp_sums[2][16][1]"));
        assert!(kernel.contains("score_warp_sums[q_local][tile_row][score_warp]"));
        assert!(kernel.contains("score_warp == 0u"));
        assert!(kernel.contains("softmax_alpha[q_local][tile_row] = expf("));
        assert!(kernel.contains("softmax_probability[q_local][tile_row] = expf("));
        assert!(kernel.contains("softmax_alpha[q_local][tile_row] +"));
        assert!(kernel.contains("softmax_running_max[q_local] = next_max"));
        assert!(kernel.contains("stages coefficients for all value lanes"));
        assert!(kernel.contains("every value lane consumes the complete tile"));
        let cache_loop = single
            .split("for (uint32_t tile_start = first;")
            .nth(1)
            .unwrap()
            .split("float denominator =")
            .next()
            .unwrap();
        assert_eq!(
            cache_loop.matches("__syncthreads()").count(),
            4,
            "one cache tile needs only load, score, coefficient, and reuse barriers"
        );
        assert!(!kernel.contains("float running_max = -INFINITY"));
        assert_eq!(single.matches("expf(").count(), 2);
        assert!(!kernel.contains("for (uint32_t d = 0; d < head_dim; ++d)"));
        assert!(!kernel.contains("float q_acc"));

        let mut odd_projection = projection.clone();
        odd_projection.k = 63;
        let odd_kernel = emit_decode_qkv_rope_attention_kernel(
            &odd_projection,
            &odd_projection,
            &odd_projection,
            &rope,
            &attention,
            false,
            None,
            "smid_fused_odd_hidden",
        );
        assert!(odd_kernel.contains("local_k = projection_lane"));
        assert!(!odd_kernel.contains("__nv_bfloat162 packed_weight_0"));

        let mut softcap_attention = attention.clone();
        softcap_attention.score_softcap = 30.0;
        let softcap_kernel = emit_decode_qkv_rope_attention_kernel(
            &projection,
            &projection,
            &projection,
            &rope,
            &softcap_attention,
            false,
            Some((&norm, &norm)),
            "smid_fused_softcap",
        );
        assert!(softcap_kernel.contains("score = 3e1f * tanhf(score / 3e1f);"));

        let mut linear_rope = rope.clone();
        linear_rope.scaling = RopeScaling::Linear(smid_ir::ops::LinearRopeScaling { factor: 8.0 });
        let kernel = emit_decode_qkv_rope_attention_kernel(
            &projection,
            &projection,
            &projection,
            &linear_rope,
            &attention,
            false,
            Some((&norm, &norm)),
            "smid_fused_gemma3",
        );
        assert!(
            kernel.contains("powf(1e4f, -2.0f * (float)dim / (float)head_dim) / 8.000000000e0f")
        );

        let mut llama3_rope = rope;
        llama3_rope.scaling = RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
            factors: (0..16).map(|pair| 1.0 + pair as f32 * 0.25).collect(),
        });
        let kernel = emit_decode_qkv_rope_attention_kernel(
            &projection,
            &projection,
            &projection,
            &llama3_rope,
            &attention,
            false,
            None,
            "smid_fused_llama3",
        );
        assert!(kernel.contains("__device__ const float smid_fused_llama3_llama3_factors[16]"));
        assert!(kernel.contains("/ smid_fused_llama3_llama3_factors[dim]"));

        let kernel = emit_decode_qkv_rope_attention_kernel(
            &projection,
            &projection,
            &projection,
            &llama3_rope,
            &attention,
            true,
            None,
            "smid_fused_qwen2",
        );
        assert!(kernel.contains("Q_bias[projection_q_col_0]"));
        assert!(kernel.contains("K_bias[projection_kv_col_0]"));
        assert!(kernel.contains("V_bias[projection_kv_col_0]"));
        assert!(kernel.contains("projection_warp_width"));

        let mut unusual_rope = llama3_rope;
        unusual_rope.head_dim = 20;
        unusual_rope.scaling = RopeScaling::None;
        let mut unusual_attention = attention;
        unusual_attention.head_dim = 20;
        unusual_attention.score_scale = 20.0f32.sqrt().recip();
        let scalar_kernel = emit_decode_qkv_rope_attention_kernel(
            &projection,
            &projection,
            &projection,
            &unusual_rope,
            &unusual_attention,
            false,
            None,
            "smid_fused_unusual_head",
        );
        assert!(scalar_kernel.contains("score_tile[2][16]"));
        assert!(!scalar_kernel.contains("score_warp_sums"));
        assert!(scalar_kernel.contains("score_tile[q_local][tile_row] = score"));
    }

    #[test]
    fn tiled_online_softmax_coefficients_preserve_scalar_recurrence_bits() {
        let scores = [
            -2.0f32, 0.25, -0.5, 3.0, 2.75, -8.0, 1.0, 1.0, -1.5, 4.0, 0.0, 0.75, -3.5, 2.0, 5.0,
            -0.25, 4.5, -6.0, 1.25, 3.25, 0.5, -2.25, 2.5, 1.75, -4.0, 3.5, -1.0, 0.125, 2.125,
            -7.0, 4.25,
        ];
        let values = scores
            .iter()
            .enumerate()
            .map(|(index, score)| {
                [
                    *score * 0.5 + index as f32 * 0.01,
                    -*score * 0.25 + index as f32 * 0.02,
                    (index as f32 - 7.0) * 0.125,
                ]
            })
            .collect::<Vec<_>>();

        let mut scalar_max = f32::NEG_INFINITY;
        let mut scalar_denominator = 0.0f32;
        let mut scalar_accumulator = [0.0f32; 3];
        for (&score, value) in scores.iter().zip(&values) {
            let next_max = scalar_max.max(score);
            let alpha = (scalar_max - next_max).exp();
            let probability = (score - next_max).exp();
            scalar_max = next_max;
            scalar_denominator = scalar_denominator * alpha + probability;
            for dim in 0..3 {
                scalar_accumulator[dim] =
                    scalar_accumulator[dim] * alpha + probability * value[dim];
            }
        }

        let mut tiled_max = f32::NEG_INFINITY;
        let mut tiled_denominator = 0.0f32;
        let mut tiled_accumulator = [0.0f32; 3];
        for (score_tile, value_tile) in scores.chunks(16).zip(values.chunks(16)) {
            let mut alphas = Vec::with_capacity(score_tile.len());
            let mut probabilities = Vec::with_capacity(score_tile.len());
            for &score in score_tile {
                let next_max = tiled_max.max(score);
                let alpha = (tiled_max - next_max).exp();
                let probability = (score - next_max).exp();
                tiled_max = next_max;
                tiled_denominator = tiled_denominator * alpha + probability;
                alphas.push(alpha);
                probabilities.push(probability);
            }
            for ((&alpha, &probability), value) in alphas.iter().zip(&probabilities).zip(value_tile)
            {
                for dim in 0..3 {
                    tiled_accumulator[dim] =
                        tiled_accumulator[dim] * alpha + probability * value[dim];
                }
            }
        }

        assert_eq!(tiled_max.to_bits(), scalar_max.to_bits());
        assert_eq!(tiled_denominator.to_bits(), scalar_denominator.to_bits());
        for (tiled, scalar) in tiled_accumulator.iter().zip(scalar_accumulator) {
            assert_eq!(tiled.to_bits(), scalar.to_bits());
        }
    }

    #[test]
    fn attention_kernel_emits_flash_attention_structure() {
        use smid_ir::ops::Attention;
        let a = Attention {
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            cache_id: 0,
            window_size: 4096,
            score_scale: 128.0f32.sqrt().recip(),
            score_softcap: 0.0,
        };
        let kernel = emit_attention_kernel(&a, "smid_kernel_attn");
        // Real __global__ kernel, not the no-op stub.
        assert!(kernel.contains("__global__ void smid_kernel_attn("));
        assert!(!kernel.contains("Attention is handled by the runtime engine"));
        // Shared-memory K/V load (loaded once per K-tile from global).
        assert!(kernel.contains("__shared__ float q_tile"));
        assert!(kernel.contains("__shared__ float k_tile"));
        assert!(kernel.contains("__shared__ float v_tile"));
        // Online-softmax: one scalar owner publishes recurrence coefficients
        // that every output-dimension lane consumes.
        assert!(kernel.contains("float m = -INFINITY"));
        assert!(kernel.contains("float l = 0.0f"));
        assert!(kernel.contains("m_new = fmaxf(m, s)"));
        assert!(kernel.contains("alpha = expf(m - m_new)"));
        assert!(kernel.contains("l = l * alpha + pt"));
        assert!(kernel.contains("if (tid == 0u)"));
        assert!(kernel.contains("s_alpha[t] = alpha"));
        assert!(kernel.contains("acc = acc * s_alpha[t]"));
        assert!(kernel.contains("acc / s_denom"));
        // Causal mask and local-window lower bound.
        assert!(kernel.contains("past_len + q_row + 1u"));
        assert!(kernel.contains("allowed > 4096u"));
        assert!(kernel.contains("first = allowed - 4096u"));
        assert!(kernel.contains("for (uint32_t t0 = first;"));
        // GQA repeat: Q head -> KV head mapping.
        assert!(kernel.contains("group = num_heads /"));
        assert!(kernel.contains("kv_h = q_head / group"));
        // The attention launch owns K/V persistence. One Q-head block per
        // KV head appends, while every block reads current rows directly.
        assert!(kernel.contains("(q_head % group) == 0u"));
        assert!(kernel.contains("K_cache[cache_idx] = K_now[now_idx]"));
        assert!(kernel.contains("V_cache[cache_idx] = V_now[now_idx]"));
        assert!(kernel.contains("if (absolute_row < past_len)"));
        assert!(kernel.contains("k_tile[i] = K_now[base]"));
        assert!(kernel.contains("v_tile[i] = V_now[base]"));
        // Attention scaling is checkpoint-defined and baked into the kernel.
        assert!(kernel.contains("const float score_scale"));
        // Output layout: (num_rows, num_heads, head_dim) flat.
        assert!(kernel.contains("(q_row * num_heads + q_head) * head_dim + tid"));
    }

    #[test]
    fn batched_attention_kernel_bounds_decode_to_local_window() {
        use smid_ir::ops::Attention;
        let attention = Attention {
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            cache_id: 0,
            window_size: 4096,
            score_scale: 128.0f32.sqrt().recip(),
            score_softcap: 0.0,
        };
        let kernel = emit_batched_attention_kernel(&attention, "smid_kernel_batched_attn");
        assert!(kernel.contains("const uint64_t* meta"));
        assert!(kernel.contains("uint32_t meta_base = req * 4u"));
        assert!(kernel.contains("(uintptr_t)meta[meta_base]"));
        assert!(kernel.contains("(uintptr_t)meta[meta_base + 1u]"));
        assert!(kernel.contains("(uint32_t)meta[meta_base + 2u]"));
        assert!(kernel.contains("(uint32_t)meta[meta_base + 3u]"));
        assert!(!kernel.contains("K_ptrs"));
        assert!(!kernel.contains("seq_lens"));
        assert!(kernel.contains("allowed > 4096u"));
        assert!(kernel.contains("first = allowed - 4096u"));
        assert!(kernel.contains("for (uint32_t t0 = first;"));
        assert!(kernel.contains("K_cache[cache_idx] = K_now[now_base + tid]"));
        assert!(kernel.contains("V_cache[cache_idx] = V_now[now_base + tid]"));
        assert!(kernel.contains("if (absolute_row < past)"));
        assert_eq!(kernel.matches("alpha = expf(").count(), 1);
        assert!(kernel.contains("if (tid == 0u)"));
        assert!(kernel.contains("acc = acc * s_alpha[t]"));
    }

    #[test]
    fn ragged_prefill_attention_fuses_append_and_uses_request_row_spans() {
        use smid_ir::ops::Attention;
        let attention = Attention {
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            cache_id: 0,
            window_size: 4096,
            score_scale: 128.0f32.sqrt().recip(),
            score_softcap: 50.0,
        };
        let attention =
            emit_batched_prefill_attention_kernel(&attention, "smid_batched_prefill_attn_7");
        assert!(attention.contains("uint32_t req = blockIdx.z"));
        assert!(attention.contains("uint32_t local_row = blockIdx.y"));
        assert!(attention.contains("uint32_t meta_base = req * 6u"));
        assert!(attention.contains("allowed = past + local_row + 1u"));
        assert!(attention.contains("first = allowed - 4096u"));
        assert!(attention.contains("tanhf"));
        assert!(attention.contains("input_row * num_heads"));
        assert!(attention.contains("K_cache[cache_idx] = K_now[now_base + tid]"));
        assert!(attention.contains("V_cache[cache_idx] = V_now[now_base + tid]"));
        assert!(attention.contains("current_input_row = row_start + current_row"));
        assert_eq!(attention.matches("alpha = expf(").count(), 1);
        assert!(attention.contains("if (tid == 0u)"));
        assert!(attention.contains("acc = acc * s_alpha[t]"));
    }

    #[test]
    fn fused_rope_attention_has_one_online_softmax_scalar_owner() {
        let rope = RotaryPositionEmbedding {
            num_heads: 32,
            head_dim: 128,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 32_768,
            scaling: RopeScaling::None,
        };
        let attention = Attention {
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            cache_id: 0,
            window_size: 0,
            score_scale: 128.0f32.sqrt().recip(),
            score_softcap: 0.0,
        };
        let kernel =
            emit_standard_rope_attention_kernel(&rope, &attention, "smid_fused_rope_attention");
        assert_eq!(kernel.matches("alpha = expf(").count(), 1);
        assert!(kernel.contains("if (tid == 0u)"));
        assert!(kernel.contains("acc = acc * s_alpha[t]"));
        assert!(kernel.contains("acc / s_denom"));
    }

    #[test]
    fn bias_add_kernel_broadcasts_last_dimension() {
        let kernel = emit_bias_add_kernel(
            &BiasAdd {
                dim: 128,
                bias_name: "q_proj.bias".into(),
            },
            "smid_kernel_bias",
        );
        assert!(kernel.contains("input[i] + bias[i % 128u]"));
        assert!(kernel.contains("if (i < nelem)"));
    }

    #[test]
    fn last_dim_slice_kernel_preserves_leading_rows() {
        let kernel = emit_last_dim_slice_kernel(
            &LastDimSlice {
                input_dim: 128,
                offset: 64,
                len: 32,
            },
            "smid_kernel_slice",
        );
        assert!(kernel.contains("row * 128u + 64u + col"));
        assert!(kernel.contains("rows * 32u"));
    }

    #[test]
    fn bf16ab_tensorcore_kernel_emitted() {
        let kernel = emit_matmul_bf16ab_tensorcore_kernel(64, 64, 64, "smid_kernel_tc");
        // Same f32 in / bf16 weight / f32 out signature as the
        // naive kernel — the engine can swap between them without
        // changing the host-side launch arguments.
        assert!(kernel.contains("__global__ void smid_kernel_tc"));
        assert!(kernel.contains("const float* a"));
        assert!(kernel.contains("const __nv_bfloat16* w"));
        assert!(kernel.contains("float* c"));
        // The f32→bf16 conversion happens in shared memory before
        // the WMMA load; no per-step pre-conversion kernel.
        assert!(kernel.contains("__shared__ __nv_bfloat16 a_tile"));
        assert!(kernel.contains("__float2bfloat16"));
        assert!(kernel.contains("for (int idx = threadIdx.x; idx < 16 * 16; idx += blockDim.x)"));
        assert!(kernel.contains("__syncwarp"));
        // WMMA primitives the kernel must use.
        assert!(kernel.contains("nvcuda::wmma"));
        assert!(kernel.contains("load_matrix_sync(a_frag"));
        assert!(kernel.contains("load_matrix_sync(b_frag"));
        assert!(kernel.contains("mma_sync(acc, a_frag, b_frag, acc)"));
        // The accumulator is staged in a compact shared-memory tile so
        // partial M tiles can write directly into an exact-size output.
        assert!(kernel.contains("constexpr int WARPS_PER_BLOCK = 8"));
        assert!(kernel.contains("blockIdx.x * WARPS_PER_BLOCK + warp"));
        assert!(kernel.contains("__shared__ float c_tiles[WARPS_PER_BLOCK][16 * 16]"));
        assert!(kernel.contains("store_matrix_sync(c_tiles[warp], acc, 16, mem_row_major)"));
        assert!(kernel.contains("(uint32_t)c_row < M"));
        assert!(kernel.contains("c[c_row * (int)N + c_col] = c_tiles[warp][idx]"));
        assert!(!kernel.contains("store_matrix_sync(c +"));
        // Accumulator must be f32 — that's what makes bf16 inputs
        // numerically safe (the accumulate-and-truncate sequence).
        assert!(kernel.contains("fragment<accumulator, 16, 16, 16, float>"));
        // W layout: load HF (n, k) row-major as col_major matrix_b
        // — equivalent to W^T, which is the operand we want.
        assert!(kernel.contains("matrix_b, 16, 16, 16, __nv_bfloat16, col_major"));
        // The kernel should NOT re-include cuda_bf16.h or mma.h —
        // those live at .cu file scope, hoisted out of `extern "C"`.
        assert!(!kernel.contains("#include <cuda_bf16.h>"));
        assert!(!kernel.contains("#include <mma.h>"));
    }

    #[test]
    fn norm_kernel_is_pure_rmsnorm() {
        // Must match `run_rms_norm_cpu` (engine.rs) / `reference::rms_norm_f32`:
        // out = v * rsqrtf(mean(x^2) + 1e-5) * gamma. No mean subtraction,
        // no beta — the old LayerNorm form `(v - mean) * inv_rms * g + b`
        // silently diverged from the CPU reference.
        use smid_ir::ops::Norm;
        let kernel = emit_norm_kernel(
            &Norm {
                normalized_shape: vec![4],
                has_gamma: true,
                has_beta: true, // must be ignored
                gamma_name: Some("g".into()),
                epsilon: 1e-5,
                gamma_offset: 0.0,
            },
            "smid_kernel_n",
        );
        // The parallel reduction accumulates `partial += v * v` per
        // thread, then reduces across warps. The final inv_rms
        // computation is the same formula as the CPU reference.
        assert!(kernel.contains("partial += v * v;"));
        assert!(kernel.contains("rsqrtf(warp_sums[0] / (float)N + 1e-5f)"));
        assert!(kernel.contains("out[row * N + i] = v * inv_rms * g;"));
        assert!(!kernel.contains("(v - mean)"));
        assert!(!kernel.contains("+ b"));
        assert!(!kernel.contains("const float* beta"));
    }

    #[test]
    fn norm_kernel_uses_parallel_reduction_not_single_thread() {
        // The kernel must use a parallel reduction (warp shuffles +
        // shared memory) across all threads in the block, not the
        // old single-thread `if (threadIdx.x == 0)` loop. The
        // parallel form is ~50× faster for norm_size=3584 and
        // produces the same result within fp tolerance (the
        // reduction is associative in practice for sum-of-squares).
        use smid_ir::ops::Norm;
        let kernel = emit_norm_kernel(
            &Norm {
                normalized_shape: vec![8],
                has_gamma: true,
                has_beta: false,
                gamma_name: Some("g".into()),
                epsilon: 1e-5,
                gamma_offset: 0.0,
            },
            "smid_kernel_n",
        );
        // Must use warp-level shuffle reduction.
        assert!(
            kernel.contains("__shfl_down_sync"),
            "norm kernel must use warp shuffle reduction; got:\n{kernel}"
        );
        // Must use shared memory for cross-warp reduction.
        assert!(
            kernel.contains("extern __shared__"),
            "norm kernel must use shared memory for cross-warp reduction; got:\n{kernel}"
        );
        // Must NOT have the old single-thread gate.
        assert!(
            !kernel.contains("if (threadIdx.x == 0)"),
            "norm kernel must not use single-thread form; got:\n{kernel}"
        );
        // Must have the parallel strided load.
        assert!(
            kernel.contains("i += blockDim.x"),
            "norm kernel must use strided load across threads; got:\n{kernel}"
        );
    }
}
