# 08 — Runtime

The Smid runtime is a thin Rust process that loads a `.smid` binary, exposes an OpenAI-compatible HTTP API, manages a paged KV cache, handles continuous batching, and streams tokens to clients. Intentional design choice: **all optimization decisions happened at compile time**; the runtime's job is dispatch, batching, observability.

## Stack

- [`axum`](https://github.com/tokio-rs/axum) for the HTTP server and routing.
- [`tokio`](https://tokio.rs/) for async I/O and the request scheduler.
- [`tower`](https://github.com/tower-rs/tower) for middleware (logging, tracing, rate limiting, auth).
- [`hyper`](https://hyper.rs/) under axum.
- [`tracing`](https://tracing.rs/) for structured logging.
- [`metrics`](https://crates.io/crates/metrics) + `metrics-exporter-prometheus` for `/metrics`.
- [`memmap2`](https://crates.io/crates/memmap2) for the binary load.
- For CUDA: `cudarc` to load and dispatch the precompiled cubins.
- For CPU: dynamic-load the `.so` containing precompiled kernels, or call them directly if statically linked.

## Lifecycle

1. **Boot.** Memory-map the `.smid` file. Parse the rkyv header. Validate the magic + schema version. Spawn:
   - Expand packaged BF16 weights for initialization, upload every CUDA-backed
     projection once, then discard its redundant host F32 copy. Retain only
     CPU-boundary/fallback tensors (embedding table, norm scales, biases, and
     any projection without a device buffer).
   - Tokenizer worker(s).
   - KV cache allocator.
   - Per-request scheduler.
   - Metrics + tracing exporters.
   - HTTP listener.
2. **Warmup.** Optional pre-allocation: trigger one forward pass on a synthetic prompt at the configured max batch size to ensure all kernels are JIT-ready (for paths that include any runtime compilation; v1 doesn't, so this is mostly memory faulting).
3. **Serve.** Accept HTTP requests at `/v1/completions` and `/v1/chat/completions`; queue, batch, dispatch, stream tokens.
4. **Drain on shutdown.** SIGTERM → stop accepting new requests, finish in-flight, exit cleanly.

## OpenAI-compatible API surface

| Endpoint | Behaviour |
|---|---|
| `GET  /v1/models` | List the loaded model (the binary contains exactly one). |
| `POST /v1/completions` | Text completion. Streams via SSE if `stream: true`. |
| `POST /v1/chat/completions` | Chat completion. Streams via SSE. |
| `POST /v1/embeddings` | Phase 5 if the binary supports embedding extraction; otherwise 501. |
| `GET  /healthz` | Liveness check. |
| `GET  /readyz` | Readiness — returns 200 once warmup is done. |
| `GET  /metrics` | Prometheus metrics. |
| `GET  /smid/info` | Smid-specific: shows binary metadata, fingerprint, target SKU, compile timestamp. |
| `POST /smid/validate-fingerprint` | Runs the embedded calibration set, compares to fingerprint; returns pass / fail with divergence stats. |

The `/smid/*` routes are off the main API and exist for operability. Production deployments scrape `/metrics` and call `/smid/validate-fingerprint` on a schedule (daily for production-critical deployments).

## Continuous batching

vLLM-style. Requests are queued; the scheduler dispatches a batch each step. Within a batch:

- New prefill requests join when there's headroom.
- Decode-step requests across active sessions are batched together.
- Sequences finishing on this step exit the batch; the freed slot is filled from the prefill queue.

Batch composition is done per-step (~milliseconds), not per-request. This is the throughput multiplier that makes inference at scale feasible.

## Paged KV cache

Allocator divides the KV-cache memory pool into fixed-size pages (typically 16 tokens × num-layers × num-kv-heads × head-dim worth of cache per page). Each request gets a list of page indices forming its conceptual KV history. New tokens write to the request's last (or a freshly-allocated) page.

Benefits over per-request contiguous allocation:

- **No fragmentation.** Pages are uniform; alloc/free is constant-time.
- **Memory efficiency.** Pages are recycled across requests.
- **Fits sliding-window / sparse-attention algorithms naturally.** A sliding-window attention only needs the last K pages; older pages can be freed.

The compile-time scheduler in [07-compilation.md](07-compilation.md) emits the kernel that gather-loads from the page table; the runtime maintains the table.

## Streaming

SSE. Tokens are emitted as they're sampled; each emission is one SSE event in OpenAI's expected format. Backpressure: if the client is slow, the per-request token buffer fills; we cap it at N tokens (configurable) and drop the connection cleanly if full. The slot in the running batch is freed.

## Observability

- **Metrics** (Prometheus): TTFT (time-to-first-token), inter-token latency p50/p95/p99, batch occupancy, KV-cache utilization, per-route request rate, queue depth, fingerprint-validation pass/fail.
- **Health metadata:** `/health` reports retained host-weight bytes/tensors,
  execution target, CUDA architecture, fusion/launch counters, and transient
  device-output-pool utilization.
- **Tracing** (OpenTelemetry over OTLP if configured): per-request spans through prefill / decode / sampling. We use `tracing::instrument` on the request handlers.
- **Structured logs** (JSON via `tracing-subscriber`): per-request summary at completion (input length, output length, latency, sampling params, success/error).

## Quality fingerprint

Every Smid binary embeds a quality fingerprint: the calibration set used at compile time + expected outputs. The runtime can re-run the calibration on demand (`POST /smid/validate-fingerprint`) and compare. If divergence exceeds a threshold, the runtime emits a warning to logs and a metric.

This is **mandatory in production**: drift between a binary's compile-time quality and its runtime quality (caused by hardware changes, driver updates, numerical noise) is a real failure mode. We want it discoverable, not silent.

## Multi-GPU runtime (Phase 5)

For tensor-parallel deployments, the runtime spans N processes, one per GPU, communicating via NCCL collectives. The `.smid` binary contains pre-compiled NCCL-aware kernels (the compiler scheduled the collectives at compile time). At runtime, the processes coordinate via a small leader-election protocol on startup; the leader handles HTTP, the followers run the per-GPU kernels.

## Hybrid CPU+GPU runtime (Phase 5)

Embedding lookup + sampling on CPU; transformer body on GPU. The `.smid` binary contains both code sections; the runtime dispatches each op to its target. KV cache lives in HBM on the GPU side; the CPU side never sees it.

## What we deliberately don't do

- **Re-compile at runtime.** Smid is AOT. If the model needs a change, recompile and ship a new binary.
- **Hot-swap models without restart.** v1 deployments are one-binary-per-process. Multi-model serving is a customer's orchestration concern.
- **Authentication / authorization.** The binary speaks plain HTTP. Auth is the deployment's responsibility (sidecar, mTLS at the load balancer, etc.).
- **Multi-tenancy isolation beyond what the OS provides.** One Smid per customer per workload.
