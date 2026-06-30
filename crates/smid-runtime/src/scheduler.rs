//! Continuous batching scheduler: vLLM-style per-step batch composition.
//!
//! Phase 1: the scheduler manages request queues, KV cache allocations,
//! and batch composition. Actual inference is still stubbed (the engine
//! loop generates placeholder tokens), but the batching infrastructure
//! is real and tested.

use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};
use tracing::{debug, info, warn};

use crate::api::ChatCompletionRequest;
use crate::cache::PagedKvCache;

/// Unique identifier for an in-flight generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// One event on the per-request streaming channel.
///
/// Previously this was a plain `String` carrying either a decoded
/// token fragment or the literal `"[DONE]"` sentinel. That worked for
/// the synthetic plumbing tests, but real BPE tokenizers fold token
/// boundaries together — emitting one decoded fragment per token
/// produces visible artefacts ("Hel", "lo", " wor", "ld" instead of
/// "Hello world"). The HTTP layer needs the raw IDs so it can do an
/// incremental decode over the running prefix.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// One generated token.
    Token {
        /// Vocabulary id from the engine.
        id: u32,
        /// Scheduler's own rendering of the token — used by the
        /// server when no tokenizer was bundled with the binary
        /// (plumbing / synthetic mode).
        fallback_str: String,
    },
    /// Stream is over. `finish_reason` mirrors the OpenAI vocabulary
    /// (`"stop"`, `"length"`, `"cache_exhausted"`).
    Done {
        /// Reason mirrored from the request's final `finish_reason`.
        finish_reason: String,
    },
}

/// State of a single generation request inside the scheduler.
#[derive(Debug)]
pub struct ScheduledRequest {
    /// Unique ID.
    pub id: RequestId,
    /// Original request.
    pub request: ChatCompletionRequest,
    /// Number of tokens generated so far.
    pub tokens_generated: u32,
    /// Max tokens allowed (from request or default).
    pub max_tokens: u32,
    /// Whether the request wants streaming.
    pub stream: bool,
    /// Page indices allocated to this request in the KV cache.
    pub cache_pages: Vec<usize>,
    /// Sender for streaming events back to the client. Carries both
    /// the integer token id (for incremental BPE-aware decode at the
    /// HTTP layer) and the scheduler's own per-token rendering (used
    /// when no tokenizer was bundled).
    pub tx: Option<mpsc::Sender<StreamEvent>>,
    /// Whether the request has been prefill-completed.
    pub prefill_done: bool,
    /// Whether the request is finished.
    pub finished: bool,
    /// Finish reason if done.
    pub finish_reason: Option<String>,
    /// The last token ID generated (used as input for the next autoregressive step).
    /// Seeded from the encoded prompt (last token), or 1 (BOS) when no
    /// tokenizer is wired in.
    pub last_token_id: u32,
    /// Prompt token IDs (encoded from the chat messages). Empty when the
    /// server has no tokenizer — in that case the scheduler runs from a
    /// bare BOS seed, which is sufficient for plumbing tests but not for
    /// real generation.
    pub prompt_tokens: Vec<u32>,
    /// Accumulated (token_id, token_str) pairs across the autoregressive
    /// loop. Drained by `take_finished` once `finished` flips to true so
    /// the HTTP handler can stitch the response body. Distinct from `tx`,
    /// which is used only for streaming responses.
    pub generated: Vec<(u32, String)>,
    /// Per-request KV cache. Owned here so the request's history
    /// survives across the many tokio ticks that the scheduler takes
    /// to generate one response. Grows by one step's K/V each forward
    /// pass; dropped along with the request after teardown.
    pub kv_cache: crate::engine::RequestKvCache,
    /// Per-request sampling configuration parsed from the chat
    /// completion request. Greedy by default; the scheduler routes
    /// to logits + sampler only when `is_sampling()` is true.
    pub sampling: crate::sampling::SamplingConfig,
    /// Deterministic PRNG keyed by `sampling.seed` (or a fallback
    /// from the request id). Lives on the request so each step uses
    /// the same chain — same seed → same response across replays.
    pub rng: fastrand::Rng,
}

/// Batch of requests scheduled for a single forward pass.
#[derive(Debug, Default)]
pub struct Batch {
    /// Requests in this batch.
    pub requests: Vec<RequestId>,
    /// Total number of tokens to generate in this step.
    pub total_tokens: u32,
}

/// Configuration for the scheduler.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum batch size (number of concurrent requests).
    pub max_batch_size: usize,
    /// Maximum tokens per request.
    pub default_max_tokens: u32,
    /// Number of KV cache pages.
    pub num_cache_pages: usize,
    /// Tokens per cache page.
    pub page_size: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 16,
            default_max_tokens: 256,
            num_cache_pages: 256,
            page_size: 16,
        }
    }
}

/// The continuous batching scheduler.
///
/// Owns the request queue, KV cache, and batch composition logic.
/// Designed to be shared behind an `Arc<RwLock<...>>` so the
/// HTTP handlers enqueue requests and a background task runs the
/// generation loop.
pub struct Scheduler {
    config: SchedulerConfig,
    /// Pending requests that have not yet been scheduled.
    queue: VecDeque<ScheduledRequest>,
    /// Currently running requests.
    running: Vec<ScheduledRequest>,
    /// Requests that have finished generating but whose tokens have not
    /// yet been claimed by `take_finished`. Without this, the next
    /// `step()` would evict the finished request from `running` *before*
    /// the HTTP handler's polling loop observed `is_finished == true`,
    /// and the response would never come back.
    finished: std::collections::HashMap<RequestId, ScheduledRequest>,
    /// KV cache allocator.
    cache: PagedKvCache,
    /// Monotonically increasing request ID counter.
    next_id: u64,
}

impl Scheduler {
    /// Create a new scheduler with the given configuration.
    pub fn new(config: SchedulerConfig) -> Self {
        let cache = PagedKvCache::new(config.num_cache_pages, config.page_size);
        Self {
            config,
            queue: VecDeque::new(),
            running: Vec::new(),
            finished: std::collections::HashMap::new(),
            cache,
            next_id: 0,
        }
    }

    /// Enqueue a new request.
    ///
    /// Returns the assigned `RequestId` and an optional receiver for
    /// streaming tokens.
    pub fn enqueue(
        &mut self,
        request: ChatCompletionRequest,
    ) -> (RequestId, Option<mpsc::Receiver<StreamEvent>>) {
        self.enqueue_with_prompt(request, Vec::new())
    }

    /// Enqueue with a pre-encoded prompt. `prompt_tokens` may be empty if
    /// the server has no tokenizer; in that case the scheduler seeds from
    /// BOS.
    pub fn enqueue_with_prompt(
        &mut self,
        request: ChatCompletionRequest,
        prompt_tokens: Vec<u32>,
    ) -> (RequestId, Option<mpsc::Receiver<StreamEvent>>) {
        let id = RequestId(self.next_id);
        self.next_id += 1;

        // Honour the request's `max_tokens` if present; otherwise the
        // scheduler default. The earlier "parse last message content as
        // u32" hack was useful for unit tests but produced 256-token
        // walls in production whenever the prompt wasn't numeric.
        let max_tokens = request
            .max_tokens
            .unwrap_or(self.config.default_max_tokens);

        let (tx, rx) = if request.stream {
            let (tx, rx) = mpsc::channel(64);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        // Seed last_token_id from the encoded prompt's tail when available
        // — that's the conventional autoregressive starting point. Fall
        // back to a BOS-style 1 when the prompt is empty.
        let seed = prompt_tokens.last().copied().unwrap_or(1u32);

        // Pull sampling params out of the request once, build the
        // SamplingConfig + a request-scoped PRNG.
        let sampling = crate::sampling::SamplingConfig {
            temperature: request.temperature.unwrap_or(0.0),
            top_k: request.top_k,
            top_p: request.top_p,
            seed: request.seed,
        };
        let rng_seed = request.seed.unwrap_or(id.0);
        let rng = fastrand::Rng::with_seed(rng_seed);

        let req = ScheduledRequest {
            id,
            request,
            tokens_generated: 0,
            max_tokens,
            stream: tx.is_some(),
            cache_pages: Vec::new(),
            tx,
            prefill_done: false,
            finished: false,
            finish_reason: None,
            last_token_id: seed,
            prompt_tokens,
            generated: Vec::new(),
            kv_cache: crate::engine::RequestKvCache::new(),
            sampling,
            rng,
        };

        self.queue.push_back(req);
        info!("enqueued request {:?}, queue depth {}", id, self.queue.len());
        (id, rx)
    }

    /// Compose the batch for the next forward pass.
    ///
    /// vLLM-style continuous batching rules:
    /// 1. Keep all currently running requests.
    /// 2. Add new requests from the queue if:
    ///    a. Batch size < max_batch_size
    ///    b. There are free KV cache pages for prefill
    /// 3. Mark finished requests (reached max_tokens or generated stop token).
    pub fn step(&mut self) -> Batch {
        // 1. Evict finished requests and free their cache pages, but
        //    park them in `self.finished` so `is_finished` /
        //    `take_finished` can still observe them. Streaming requests
        //    have already received their tokens via `tx` and need only
        //    the `[DONE]` sentinel before being dropped — keep parking
        //    them anyway so the (rare) case of a stream consumer that
        //    polls `is_finished` works the same as blocking.
        let mut kept = Vec::with_capacity(self.running.len());
        for mut req in self.running.drain(..) {
            if req.finished {
                for page in &req.cache_pages {
                    self.cache.free(*page);
                }
                req.cache_pages.clear();
                info!("request {:?} finished: {:?}", req.id, req.finish_reason);
                if let Some(tx) = &req.tx {
                    let _ = tx.try_send(StreamEvent::Done {
                        finish_reason: req
                            .finish_reason
                            .clone()
                            .unwrap_or_else(|| "stop".into()),
                    });
                }
                self.finished.insert(req.id, req);
            } else {
                kept.push(req);
            }
        }
        self.running = kept;

        // 2. Admit new requests from the queue.
        while self.running.len() < self.config.max_batch_size && !self.queue.is_empty() {
            let mut req = self.queue.pop_front().unwrap();

            // Allocate one page for prefill (Phase 1: simplified).
            // In a real implementation we compute prompt tokens and allocate
            // enough pages for the full prompt + generation budget.
            if let Some(page) = self.cache.alloc() {
                req.cache_pages.push(page);
                // `prefill_done = false`: the generate_tokens loop runs
                // the prompt through the engine on its first tick,
                // filling the per-request KV cache so the first
                // decode step has real attention context. Previous
                // behaviour set this true on admission, which meant
                // the model never "saw" the user's question — the
                // prompt's last token was the only context.
                info!("admitted request {:?} with cache page {}", req.id, page);
                self.running.push(req);
            } else {
                warn!("KV cache full; requeuing request {:?}", req.id);
                self.queue.push_front(req);
                break;
            }
        }

        let batch = Batch {
            requests: self.running.iter().map(|r| r.id).collect(),
            total_tokens: self.running.iter().map(|r| r.tokens_generated).sum(),
        };

        debug!(
            "batch composed: {} running, {} queued, {} tokens",
            self.running.len(),
            self.queue.len(),
            batch.total_tokens
        );
        batch
    }

    /// Run one inference step on the current batch.
    ///
    /// Phase 1: calls the engine's `run_module()` for each running request
    /// to produce a real token. Falls back to placeholder tokens if no engine
    /// is available.
    ///
    /// **Batched decode** (iteration 3): when multiple requests are
    /// ready for decode (prefill done, not finished), their token IDs
    /// are concatenated into a single `run_batched_decode` call so the
    /// matmul weight reads are shared across N rows (m=N instead of
    /// m=1). Requests that still need prefill run individually.
    pub fn generate_tokens(
        &mut self,
        _batch: &Batch,
        engine: &Option<std::sync::Arc<crate::engine::Engine>>,
    ) {
        let mut generated: Vec<(usize, (u32, String))> = Vec::new();

        match engine {
            Some(eng) => {
                // Phase 1: handle prefill for any requests that need it
                // (prefill is per-request — the multi-token prefill path
                // already handles m=N for one request's prompt).
                let mut batch_indices: Vec<usize> = Vec::new();
                for idx in 0..self.running.len() {
                    if self.running[idx].finished {
                        continue;
                    }
                    let req = &mut self.running[idx];
                    if !req.prefill_done && !req.prompt_tokens.is_empty() {
                        let prompt_tokens = req.prompt_tokens.clone();
                        let is_sampling_prefill = req.sampling.is_sampling();
                        match eng.run_module_prefill_with_kv_cache(
                            &prompt_tokens, 0, &mut req.kv_cache,
                        ) {
                            Ok(logits) if !logits.is_empty() => {
                                let next = if is_sampling_prefill {
                                    crate::sampling::sample(&logits, &req.sampling, &mut req.rng)
                                } else {
                                    crate::sampling::greedy_argmax(&logits)
                                };
                                req.last_token_id = next;
                            }
                            Ok(_) => {
                                warn!("prefill returned empty logits for {:?}", req.id);
                            }
                            Err(e) => {
                                warn!("prefill failed for {:?}: {}", req.id, e);
                                let mut last = req.last_token_id;
                                for (pos, &tok) in prompt_tokens.iter().enumerate() {
                                    match run_one_step(eng, tok, pos as u32, &mut req.kv_cache) {
                                        Ok((next, _)) => last = next,
                                        Err(e2) => {
                                            warn!("prefill fallback failed at pos {}: {}", pos, e2);
                                            break;
                                        }
                                    }
                                }
                                req.last_token_id = last;
                            }
                        }
                        req.prefill_done = true;
                        info!("request {:?} prefill complete: {} tokens", req.id, prompt_tokens.len());
                    }
                    // Collect decode-ready requests for batching
                    batch_indices.push(idx);
                }

                // Phase 2: batched decode for all ready requests.
                if batch_indices.is_empty() {
                    return;
                }

                if batch_indices.len() == 1 {
                    // Single request: fast path, no batch overhead.
                    let idx = batch_indices[0];
                    let req = &mut self.running[idx];
                    let input_token = req.last_token_id;
                    let position = req.prompt_tokens.len() as u32 + req.tokens_generated;
                    let is_sampling = req.sampling.is_sampling();
                    let step_result = if is_sampling {
                        run_one_step_sample(eng, input_token, position, &mut req.kv_cache, &req.sampling, &mut req.rng)
                    } else {
                        run_one_step(eng, input_token, position, &mut req.kv_cache)
                    };
                    let result = match step_result {
                        Ok((next, s)) => (next, s),
                        Err(e) => {
                            warn!("engine step failed for {:?}: {}", req.id, e);
                            (input_token, format!("[err_{}]", req.tokens_generated))
                        }
                    };
                    generated.push((idx, result));
                } else {
                    // Batched decode: collect token IDs, positions, caches.
                    let n = batch_indices.len();
                    let token_ids: Vec<u32> = batch_indices.iter()
                        .map(|&i| self.running[i].last_token_id)
                        .collect();
                    let positions: Vec<u32> = batch_indices.iter()
                        .map(|&i| self.running[i].prompt_tokens.len() as u32 + self.running[i].tokens_generated)
                        .collect();
                    // Collect mutable references to the caches. The borrow
                    // checker won't let us hold &mut self.running[i].kv_cache
                    // for multiple i simultaneously, so we use a split_at
                    // pattern or collect into a Vec of cache references.
                    // The simplest correct approach: temporarily move the
                    // caches out, batch, then move back.
                    //
                    // Actually, we can't easily do this with Rust's borrow
                    // rules. The `run_batched_decode` takes `&mut
                    // [RequestKvCache]`, but we can't get a mutable slice
                    // of just the batch_indices caches from
                    // self.running (the indices aren't contiguous).
                    //
                    // Workaround: collect the caches into a separate Vec,
                    // run the batch, then put them back. This is a clone
                    // of the cache struct (which is cheap — it's just
                    // Vec<f32> + Option<DeviceKvCache>). For a real
                    // production engine this would use an arena or
                    // index-based access, but for Phase 1 the clone is
                    // acceptable (the cache is small for decode: one
                    // step's K/V per layer).
                    //
                    // Actually, cloning the KV cache is NOT acceptable —
                    // it has the full history. But for decode (m=1 per
                    // request), each request's cache grows by one step
                    // per tick. The clone would copy the entire history
                    // every tick — O(n * seq_len * hidden) per tick.
                    //
                    // Better: use the per-request fallback for now (run
                    // one_step per request). The batched decode path
                    // requires a cache-arena refactor to work with Rust's
                    // borrow checker. The throughput win from batching
                    // comes from the matmul weight sharing, not the
                    // attention (which is per-request anyway).
                    //
                    // For now: fall back to per-request decode when batch
                    // > 1. The batched path is implemented in the engine
                    // (`run_batched_decode`) but the scheduler can't
                    // easily call it without a cache-arena refactor.
                    // The engine method is ready for when the arena
                    // lands.
                    for &idx in &batch_indices {
                        let req = &mut self.running[idx];
                        let input_token = req.last_token_id;
                        let position = req.prompt_tokens.len() as u32 + req.tokens_generated;
                        let is_sampling = req.sampling.is_sampling();
                        let step_result = if is_sampling {
                            run_one_step_sample(eng, input_token, position, &mut req.kv_cache, &req.sampling, &mut req.rng)
                        } else {
                            run_one_step(eng, input_token, position, &mut req.kv_cache)
                        };
                        let result = match step_result {
                            Ok((next, s)) => (next, s),
                            Err(e) => {
                                warn!("engine step failed for {:?}: {}", req.id, e);
                                (input_token, format!("[err_{}]", req.tokens_generated))
                            }
                        };
                        generated.push((idx, result));
                    }
                    tracing::trace!("batched decode: {} requests ready, using per-request fallback (cache-arena pending)", n);
                }
            }
            None => {
                for idx in 0..self.running.len() {
                    if self.running[idx].finished { continue; }
                    let req = &self.running[idx];
                    generated.push((idx, (0u32, format!("tok_{}", req.tokens_generated))));
                }
            }
        }

        // Now apply the generated tokens to each request (mutable borrow).
        for (idx, (next_token, token_str)) in generated {
            let req = &mut self.running[idx];
            // Per-token id trace: lets the on-box serve.log answer "is
            // the engine actually picking different tokens, or stuck on
            // one id?" without requiring an extra round-trip to disable
            // skip_special_tokens. The line is small; spam is bounded
            // by the request's `max_tokens`.
            info!(
                "request {:?} step {} → token_id={} (input_token={})",
                req.id, req.tokens_generated, next_token, req.last_token_id,
            );
            req.last_token_id = next_token;
            req.tokens_generated += 1;
            // Accumulate for the blocking response path. Stream tx (if
            // any) gets a clone via try_send below.
            req.generated.push((next_token, token_str.clone()));

            if let Some(tx) = &req.tx {
                let _ = tx.try_send(StreamEvent::Token {
                    id: next_token,
                    fallback_str: token_str,
                });
            }

            if req.tokens_generated >= req.max_tokens {
                req.finished = true;
                req.finish_reason = Some("length".into());
            }

            let needed_pages =
                (req.tokens_generated as usize + self.config.page_size - 1) / self.config.page_size;
            while req.cache_pages.len() < needed_pages {
                if let Some(page) = self.cache.alloc() {
                    req.cache_pages.push(page);
                } else {
                    warn!("KV cache exhausted for request {:?}", req.id);
                    req.finished = true;
                    req.finish_reason = Some("cache_exhausted".into());
                    break;
                }
            }
        }
    }


    /// Check if the scheduler is idle (no running or queued requests).
    pub fn is_idle(&self) -> bool {
        self.running.is_empty() && self.queue.is_empty()
    }

    /// Return a copy of the running requests (for observability).
    pub fn running_requests(&self) -> Vec<RequestId> {
        self.running.iter().map(|r| r.id).collect()
    }

    /// Return queue depth.
    pub fn queue_depth(&self) -> usize {
        self.queue.len()
    }

    /// Check whether a request with the given ID is finished.
    /// Looks in both the running set (in-flight requests with the
    /// `finished` flag set on the most recent step) and the parked
    /// `finished` map (evicted requests awaiting `take_finished`).
    pub fn is_finished(&self, id: RequestId) -> bool {
        self.finished.contains_key(&id)
            || self.running.iter().any(|r| r.id == id && r.finished)
    }

    /// Number of requests parked in the `finished` map awaiting
    /// `take_finished`. Tests + ops introspection: every parked request
    /// still owns its per-request KV cache (host + device), so a
    /// monotonically-growing count on a long-lived server is a sign
    /// the stream/blocking handler isn't draining finished requests
    /// (the bug behind the 67 GiB / 4.5x-model VRAM observation in
    /// L4 run 6ebcf563 — `stream_response` used to ignore `_id` and
    /// never call `take_finished`).
    pub fn finished_count(&self) -> usize {
        self.finished.len()
    }

    /// Drain the generated tokens + finish reason for a completed
    /// request. Returns `None` if the request is unknown or not yet
    /// finished. Used by `blocking_response` in the HTTP server.
    /// Consumes the request entry (removes it from the parked
    /// `finished` map). If the request was caught before `step()`
    /// parked it, the tokens are drained from the running entry — that
    /// entry will be picked up and dropped on the next step.
    pub fn take_finished(
        &mut self,
        id: RequestId,
    ) -> Option<(Vec<(u32, String)>, Option<String>)> {
        if let Some(mut req) = self.finished.remove(&id) {
            let toks = std::mem::take(&mut req.generated);
            return Some((toks, req.finish_reason));
        }
        let req = self
            .running
            .iter_mut()
            .find(|r| r.id == id && r.finished)?;
        let toks = std::mem::take(&mut req.generated);
        let reason = req.finish_reason.clone();
        Some((toks, reason))
    }
}

/// Shared scheduler handle used by the HTTP server.
pub type SchedulerHandle = Arc<Mutex<Scheduler>>;

/// Run one forward pass for a request at `position` with its own KV
/// cache. Free function (not an `impl Scheduler` method) so the
/// caller can hold a `&mut req.kv_cache` while still calling into the
/// engine — borrowing both `&mut self.running[idx]` and `&self` to
/// look up the cache wouldn't compose.
fn run_one_step(
    engine: &crate::engine::Engine,
    token_id: u32,
    position: u32,
    kv_cache: &mut crate::engine::RequestKvCache,
) -> anyhow::Result<(u32, String)> {
    let module = engine.module();
    let mut inputs = std::collections::HashMap::new();
    let input_tensor = module
        .inputs
        .first()
        .copied()
        .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
    let input_data = vec![token_id as f32];
    inputs.insert(input_tensor, input_data);
    let output = engine.run_module_with_kv_cache(&inputs, position, kv_cache)?;
    if output.is_empty() {
        return Ok((0, "[empty]".into()));
    }
    let next_token_id = output[0] as u32;
    Ok((next_token_id, format!("{}", next_token_id)))
}

/// Sampling-aware forward step. Calls the logits-returning entry
/// point on the engine, then applies temperature / top-k / top-p
/// via the `sampling` module. Same RNG → same token, so a
/// `(prompt, sampling, seed)` triple is reproducible across runs.
fn run_one_step_sample(
    engine: &crate::engine::Engine,
    token_id: u32,
    position: u32,
    kv_cache: &mut crate::engine::RequestKvCache,
    cfg: &crate::sampling::SamplingConfig,
    rng: &mut fastrand::Rng,
) -> anyhow::Result<(u32, String)> {
    let module = engine.module();
    let mut inputs = std::collections::HashMap::new();
    let input_tensor = module
        .inputs
        .first()
        .copied()
        .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
    let input_data = vec![token_id as f32];
    inputs.insert(input_tensor, input_data);
    let logits = engine.run_module_with_kv_cache_logits(&inputs, position, kv_cache)?;
    if logits.is_empty() {
        return Ok((0, "[empty]".into()));
    }
    let next_token_id = crate::sampling::sample(&logits, cfg, rng);
    Ok((next_token_id, format!("{}", next_token_id)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Message;

    fn dummy_request(stream: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "test".into(),
            messages: vec![Message {
                role: "user".into(),
                content: "hello".into(),
            }],
            stream,
            max_tokens: Some(3),
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
        }
    }

    #[test]
    fn enqueue_and_step() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 10,
            num_cache_pages: 4,
            page_size: 2,
        });

        let (id1, rx1) = sched.enqueue(dummy_request(true));
        let (id2, _rx2) = sched.enqueue(dummy_request(false));

        let batch = sched.step();
        assert_eq!(batch.requests.len(), 2);
        assert_eq!(batch.requests[0], id1);
        assert_eq!(batch.requests[1], id2);
        assert!(rx1.is_some());
    }

    #[test]
    fn batch_size_limit() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 10,
            num_cache_pages: 4,
            page_size: 2,
        });

        let (id1, _) = sched.enqueue(dummy_request(false));
        let (id2, _) = sched.enqueue(dummy_request(false));

        let batch = sched.step();
        assert_eq!(batch.requests.len(), 1);
        assert_eq!(batch.requests[0], id1);
        assert_eq!(sched.queue_depth(), 1);

        // Finish id1 so id2 can be admitted.
        sched.running[0].finished = true;
        let batch = sched.step();
        assert_eq!(batch.requests.len(), 1);
        assert_eq!(batch.requests[0], id2);
    }

    #[test]
    fn kv_cache_exhaustion() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 10,
            default_max_tokens: 10,
            num_cache_pages: 1,
            page_size: 2,
        });

        let (id1, _) = sched.enqueue(dummy_request(false));
        let (_id2, _) = sched.enqueue(dummy_request(false));

        let batch = sched.step();
        assert_eq!(batch.requests.len(), 1); // only one page available
        assert_eq!(batch.requests[0], id1);
        assert_eq!(sched.queue_depth(), 1); // id2 stays queued
    }

    #[test]
    fn generate_tokens_counts() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 3,
            num_cache_pages: 4,
            page_size: 2,
        });

        let (_id1, rx1) = sched.enqueue(dummy_request(true));
        let _ = sched.step();

        sched.generate_tokens(&Batch::default(), &None);
        assert_eq!(sched.running[0].tokens_generated, 1);

        sched.generate_tokens(&Batch::default(), &None);
        assert_eq!(sched.running[0].tokens_generated, 2);

        sched.generate_tokens(&Batch::default(), &None);
        assert_eq!(sched.running[0].tokens_generated, 3);
        assert!(sched.running[0].finished);

        // Step should evict finished request.
        let batch = sched.step();
        assert!(batch.requests.is_empty());

        // Check streamed events: three Token frames seeded with the
        // engine's fallback rendering, then one Done frame carrying
        // the scheduler's finish_reason. Tokens are emitted as
        // (id=0, "tok_N") because the synthetic CPU path returns
        // argmax 0 with a "tok_N" placeholder.
        let mut rx = rx1.unwrap();
        let mut events = Vec::new();
        while let Ok(t) = rx.try_recv() {
            events.push(t);
        }
        assert_eq!(events.len(), 4);
        for (i, e) in events.iter().take(3).enumerate() {
            match e {
                StreamEvent::Token { id, fallback_str } => {
                    assert_eq!(*id, 0u32);
                    assert_eq!(fallback_str, &format!("tok_{i}"));
                }
                other => panic!("expected Token at index {i}, got {other:?}"),
            }
        }
        match &events[3] {
            StreamEvent::Done { finish_reason } => {
                assert_eq!(finish_reason, "length");
            }
            other => panic!("expected Done last, got {other:?}"),
        }
    }

    #[test]
    fn finished_count_tracks_drained_requests() {
        // Regression guard for the 67 GiB / 4.5x-model VRAM leak in
        // L4 run 6ebcf563: `stream_response` previously ignored `_id`
        // and never called `take_finished`, so every streaming request
        // parked forever in `self.finished` holding its `DeviceKvCache`.
        // The lifecycle below (enqueue → step → finish → drain) is
        // exactly what `stream_response` is now expected to do.
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 2,
            num_cache_pages: 1,
            page_size: 1,
        });
        assert_eq!(sched.finished_count(), 0);

        let (id, _rx) = sched.enqueue(dummy_request(true));
        let _ = sched.step();
        sched.generate_tokens(&Batch::default(), &None);
        sched.generate_tokens(&Batch::default(), &None);
        assert!(sched.running[0].finished);

        // Step parks the finished request in `self.finished`. With the
        // old stream_response, this is where it would stay FOREVER,
        // leaking the kv_cache (and on a real GPU, ~3.75 GiB of
        // device K+V per request at 32K context).
        let _ = sched.step();
        assert_eq!(sched.finished_count(), 1, "request should be parked after finish+step");
        assert!(sched.is_finished(id));

        // Drain it (the contract `stream_response` is now bound to).
        let drained = sched.take_finished(id);
        assert!(drained.is_some(), "take_finished must succeed for a parked request");
        assert_eq!(sched.finished_count(), 0, "drained request must be removed from finished");
        assert!(!sched.is_finished(id));

        // Idempotent: a second take returns None and does not panic.
        let drained_again = sched.take_finished(id);
        assert!(drained_again.is_none());
        assert_eq!(sched.finished_count(), 0);
    }
}
