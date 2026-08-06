//! Continuous batching scheduler: vLLM-style per-step batch composition.
//!
//! Phase 1: the scheduler manages request queues, KV cache allocations,
//! and batch composition. Actual inference is still stubbed (the engine
//! loop generates placeholder tokens), but the batching infrastructure
//! is real and tested.

use anyhow::Context;
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};
use tracing::{debug, info, trace, warn};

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
        /// Exact number of model tokens generated for this request.
        completion_tokens: u32,
        /// Encoded prompt length.
        prompt_tokens: u32,
    },
    /// Inference failed. This is terminal and must not be represented as
    /// generated model text.
    Error {
        /// Diagnostic safe to return to the API caller and logs.
        message: String,
    },
}

type GeneratedStep = Result<(u32, String), String>;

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
    pub tx: Option<mpsc::UnboundedSender<StreamEvent>>,
    /// Whether the request has been prefill-completed.
    pub prefill_done: bool,
    /// Whether the request is finished.
    pub finished: bool,
    /// Finish reason if done.
    pub finish_reason: Option<String>,
    /// Terminal inference error, when generation could not continue.
    pub error: Option<String>,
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
    /// Per-request sampling configuration parsed from the chat
    /// completion request. Greedy by default; the scheduler routes
    /// to logits + sampler only when `is_sampling()` is true.
    pub sampling: crate::sampling::SamplingConfig,
    /// Deterministic PRNG keyed by `sampling.seed` (or a fallback
    /// from the request id). Lives on the request so each step uses
    /// the same chain — same seed → same response across replays.
    pub rng: fastrand::Rng,
    /// Token-ID sequences that terminate generation with
    /// `finish_reason=stop`. Includes model EOS and request-level stops.
    pub stop_sequences: Vec<Vec<u32>>,
    /// Generated tokens withheld until they can no longer be a prefix of
    /// a multi-token stop sequence. This prevents SSE from emitting text
    /// that would need to be retracted after a later token completes a stop.
    pub pending: Vec<(u32, String)>,
    /// Number of later cache-fitting requests admitted while this request
    /// waited at the queue head.
    pub admission_bypasses: usize,
}

/// Batch of requests scheduled for a single forward pass.
#[derive(Debug, Default)]
pub struct Batch {
    /// Requests in this batch.
    pub requests: Vec<RequestId>,
    /// Total number of tokens to generate in this step.
    pub total_tokens: u32,
}

/// Point-in-time scheduler pressure counters for health and telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Requests waiting for admission.
    pub queued_requests: usize,
    /// Encoded prompt tokens retained by requests waiting for admission.
    pub queued_prompt_tokens: usize,
    /// Requests occupying a batch slot, including terminal requests awaiting
    /// the next eviction/drain pass.
    pub running_requests: usize,
    /// Completed outputs parked until their HTTP handler drains them.
    pub finished_requests: usize,
    /// Logical KV pages currently allocated.
    pub cache_pages_used: usize,
    /// Configured logical KV page capacity.
    pub cache_pages_total: usize,
    /// Tokens represented by each logical page.
    pub cache_page_size: usize,
    /// Maximum concurrent request slots.
    pub max_batch_size: usize,
    /// Completion limit applied when a request does not provide one.
    pub default_max_tokens: u32,
    /// Aggregate prompt rows allowed in one prefill model pass.
    pub max_prefill_tokens_per_pass: usize,
    /// Maximum requests allowed to wait for an execution slot.
    pub max_queued_requests: usize,
    /// Requests rejected because the admission queue was full.
    pub rejected_requests_total: u64,
    /// Live sequence rows represented by the per-request model KV caches.
    pub resident_kv_tokens: usize,
    /// Sequence-row capacity currently allocated by device KV caches.
    pub device_kv_allocated_tokens: usize,
    /// Cache-fitting requests admitted ahead of a blocked queue head.
    pub admission_bypasses_total: u64,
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

impl SchedulerConfig {
    /// Default configuration expanded so at least one request can consume the
    /// model's full declared context window.
    pub fn for_model_context(max_context_tokens: Option<u32>) -> Self {
        let mut config = Self::default();
        if let Some(tokens) = max_context_tokens {
            let required_pages = (tokens as usize).div_ceil(config.page_size);
            config.num_cache_pages = config.num_cache_pages.max(required_pages);
        }
        config
    }
}

/// Default aggregate prompt rows allowed in one prefill model pass.
pub const DEFAULT_MAX_PREFILL_TOKENS_PER_PASS: usize = 2048;

/// Default number of requests allowed to wait behind the active batch.
pub const DEFAULT_MAX_QUEUED_REQUESTS: usize = 256;

/// Maximum cache-fit bypasses before the queue head receives a reservation.
pub const MAX_ADMISSION_BYPASSES: usize = 8;

/// A request could not enter the bounded scheduler admission queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerOverloaded {
    /// Current number of queued requests.
    pub queued_requests: usize,
    /// Configured queue ceiling.
    pub max_queued_requests: usize,
}

impl std::fmt::Display for SchedulerOverloaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "scheduler queue is full ({}/{} requests)",
            self.queued_requests, self.max_queued_requests
        )
    }
}

impl std::error::Error for SchedulerOverloaded {}

/// The continuous batching scheduler.
///
/// Owns the request queue, KV cache, and batch composition logic.
/// Designed to be shared behind an `Arc<RwLock<...>>` so the
/// HTTP handlers enqueue requests and a background task runs the
/// generation loop.
pub struct Scheduler {
    config: SchedulerConfig,
    max_prefill_tokens_per_pass: usize,
    max_queued_requests: usize,
    queue: VecDeque<ScheduledRequest>,
    running: Vec<ScheduledRequest>,
    /// Per-request KV caches, parallel to `running`.
    caches: Vec<crate::engine::RequestKvCache>,
    finished: std::collections::HashMap<RequestId, ScheduledRequest>,
    cache: PagedKvCache,
    next_id: u64,
    rejected_requests_total: u64,
    admission_bypasses_total: u64,
}

impl Scheduler {
    /// Create an empty scheduler with the supplied batching and cache limits.
    pub fn new(config: SchedulerConfig) -> Self {
        Self::new_with_limits(
            config,
            DEFAULT_MAX_PREFILL_TOKENS_PER_PASS,
            DEFAULT_MAX_QUEUED_REQUESTS,
        )
    }

    /// Create a scheduler with an explicit aggregate prefill-row budget.
    pub fn new_with_prefill_token_budget(
        config: SchedulerConfig,
        max_prefill_tokens_per_pass: usize,
    ) -> Self {
        Self::new_with_limits(
            config,
            max_prefill_tokens_per_pass,
            DEFAULT_MAX_QUEUED_REQUESTS,
        )
    }

    /// Create a scheduler with explicit prefill and admission limits.
    pub fn new_with_limits(
        config: SchedulerConfig,
        max_prefill_tokens_per_pass: usize,
        max_queued_requests: usize,
    ) -> Self {
        assert!(
            config.page_size > 0,
            "scheduler cache page size must be greater than zero"
        );
        assert!(
            max_prefill_tokens_per_pass > 0,
            "scheduler prefill token budget must be greater than zero"
        );
        assert!(
            max_queued_requests > 0,
            "scheduler queue limit must be greater than zero"
        );
        let cache = PagedKvCache::new(config.num_cache_pages, config.page_size);
        Self {
            config,
            max_prefill_tokens_per_pass,
            max_queued_requests,
            queue: VecDeque::new(),
            running: Vec::new(),
            caches: Vec::new(),
            finished: std::collections::HashMap::new(),
            cache,
            next_id: 0,
            rejected_requests_total: 0,
            admission_bypasses_total: 0,
        }
    }

    /// Enqueue a new request.
    ///
    /// Returns the assigned `RequestId` and an optional receiver for
    /// streaming tokens.
    pub fn enqueue(
        &mut self,
        request: ChatCompletionRequest,
    ) -> (RequestId, Option<mpsc::UnboundedReceiver<StreamEvent>>) {
        self.enqueue_with_prompt(request, Vec::new())
    }

    /// Enqueue with a pre-encoded prompt. `prompt_tokens` may be empty if
    /// the server has no tokenizer; in that case the scheduler seeds from
    /// BOS.
    pub fn enqueue_with_prompt(
        &mut self,
        request: ChatCompletionRequest,
        prompt_tokens: Vec<u32>,
    ) -> (RequestId, Option<mpsc::UnboundedReceiver<StreamEvent>>) {
        self.enqueue_with_prompt_and_stops(request, prompt_tokens, Vec::new())
    }

    /// Enqueue with a pre-encoded prompt and model-specific terminal
    /// token IDs. The stop set is request-local so future API-level
    /// stop controls can be merged without changing scheduler-global
    /// state.
    pub fn enqueue_with_prompt_and_stops(
        &mut self,
        request: ChatCompletionRequest,
        prompt_tokens: Vec<u32>,
        stop_sequences: Vec<Vec<u32>>,
    ) -> (RequestId, Option<mpsc::UnboundedReceiver<StreamEvent>>) {
        self.try_enqueue_with_prompt_and_stops(request, prompt_tokens, stop_sequences)
            .expect("scheduler admission queue is full")
    }

    /// Attempt to enqueue a request without exceeding the configured
    /// admission ceiling. The capacity check and insertion happen while the
    /// caller holds the scheduler lock, so concurrent HTTP handlers cannot
    /// over-admit between observation and insertion.
    pub fn try_enqueue_with_prompt_and_stops(
        &mut self,
        request: ChatCompletionRequest,
        prompt_tokens: Vec<u32>,
        stop_sequences: Vec<Vec<u32>>,
    ) -> Result<(RequestId, Option<mpsc::UnboundedReceiver<StreamEvent>>), SchedulerOverloaded>
    {
        if self.queue.len() >= self.max_queued_requests {
            self.rejected_requests_total = self.rejected_requests_total.saturating_add(1);
            return Err(SchedulerOverloaded {
                queued_requests: self.queue.len(),
                max_queued_requests: self.max_queued_requests,
            });
        }
        let id = RequestId(self.next_id);
        self.next_id += 1;

        // Honour the request's `max_tokens` if present; otherwise the
        // scheduler default. The earlier "parse last message content as
        // u32" hack was useful for unit tests but produced 256-token
        // walls in production whenever the prompt wasn't numeric.
        let max_tokens = request.max_tokens.unwrap_or(self.config.default_max_tokens);

        let (tx, rx) = if request.stream {
            // Generation is synchronous inside the scheduler tick, so it
            // cannot await bounded-channel capacity. The old 64-item
            // `try_send` silently dropped tokens for slow clients. This
            // queue remains request-bounded by max_tokens/context checks,
            // while early disconnects cancel through StreamDrainGuard.
            let (tx, rx) = mpsc::unbounded_channel();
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
            error: None,
            last_token_id: seed,
            prompt_tokens,
            generated: Vec::new(),
            sampling,
            rng,
            stop_sequences,
            pending: Vec::new(),
            admission_bypasses: 0,
        };

        self.queue.push_back(req);
        info!(
            "enqueued request {:?}, queue depth {}",
            id,
            self.queue.len()
        );
        Ok((id, rx))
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
        let mut kept_caches = Vec::with_capacity(self.caches.len());
        for (mut req, kv_cache) in self.running.drain(..).zip(self.caches.drain(..)) {
            if req.finished {
                for page in &req.cache_pages {
                    self.cache.free(*page);
                }
                req.cache_pages.clear();
                info!("request {:?} finished: {:?}", req.id, req.finish_reason);
                if let Some(tx) = &req.tx {
                    let event = match &req.error {
                        Some(message) => StreamEvent::Error {
                            message: message.clone(),
                        },
                        None => StreamEvent::Done {
                            finish_reason: req
                                .finish_reason
                                .clone()
                                .unwrap_or_else(|| "stop".into()),
                            completion_tokens: req.tokens_generated,
                            prompt_tokens: req.prompt_tokens.len() as u32,
                        },
                    };
                    let _ = tx.send(event);
                }
                self.finished.insert(req.id, req);
                // The output lives on `ScheduledRequest`; a completed
                // request never needs its host/device KV cache again.
                // Let `kv_cache` drop here instead of parking a second
                // unbounded map of model-sized allocations.
                drop(kv_cache);
            } else {
                kept.push(req);
                kept_caches.push(kv_cache);
            }
        }
        self.running = kept;
        self.caches = kept_caches;

        // 2. Admit new requests from the queue. A temporarily blocked large
        //    prompt may be bypassed by a later request that fits the currently
        //    free pages, but only a bounded number of times. Once the bypass
        //    limit is reached, admission pauses until enough pages are free
        //    for the head request, preventing a stream of small prompts from
        //    starving it indefinitely.
        while self.running.len() < self.config.max_batch_size && !self.queue.is_empty() {
            if let Some(index) = self.queue.iter().position(|request| {
                request
                    .prompt_tokens
                    .len()
                    .max(1)
                    .div_ceil(self.config.page_size)
                    > self.config.num_cache_pages
            }) {
                let mut req = self
                    .queue
                    .remove(index)
                    .expect("queue index came from iter");
                let prompt_pages = req
                    .prompt_tokens
                    .len()
                    .max(1)
                    .div_ceil(self.config.page_size);
                let message = format!(
                    "prompt requires {prompt_pages} KV cache pages, but scheduler capacity is {}",
                    self.config.num_cache_pages
                );
                warn!("rejecting request {:?}: {}", req.id, message);
                req.error = Some(message.clone());
                req.finished = true;
                req.finish_reason = Some("error".into());
                if let Some(tx) = &req.tx {
                    let _ = tx.send(StreamEvent::Error { message });
                }
                self.finished.insert(req.id, req);
                continue;
            }

            let free_pages = self.cache.free_pages();
            let front_pages = self.queue[0]
                .prompt_tokens
                .len()
                .max(1)
                .div_ceil(self.config.page_size);
            let candidate_index = if front_pages <= free_pages {
                0
            } else {
                if self.queue[0].admission_bypasses >= MAX_ADMISSION_BYPASSES {
                    debug!(
                        "preserving admission priority for {:?} after {} cache-fit bypasses",
                        self.queue[0].id, self.queue[0].admission_bypasses
                    );
                    break;
                }
                let Some(index) =
                    self.queue
                        .iter()
                        .enumerate()
                        .skip(1)
                        .find_map(|(index, request)| {
                            let pages = request
                                .prompt_tokens
                                .len()
                                .max(1)
                                .div_ceil(self.config.page_size);
                            (pages <= free_pages).then_some(index)
                        })
                else {
                    break;
                };
                self.queue[0].admission_bypasses += 1;
                self.admission_bypasses_total = self.admission_bypasses_total.saturating_add(1);
                index
            };

            let mut req = self
                .queue
                .remove(candidate_index)
                .expect("admission candidate came from queue");
            let prompt_pages = req
                .prompt_tokens
                .len()
                .max(1)
                .div_ceil(self.config.page_size);
            let pages = self
                .cache
                .alloc_many(prompt_pages)
                .expect("candidate was selected against current free-page count");
            req.cache_pages.extend(pages);
            info!(
                "admitted request {:?} with {} cache page(s)",
                req.id, prompt_pages
            );
            self.running.push(req);
            self.caches.push(crate::engine::RequestKvCache::new());
            if candidate_index > 0 {
                debug!(
                    "admitted cache-fitting queue index {} ahead of blocked head",
                    candidate_index
                );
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
    /// Phase 1 prefills each newly admitted request and emits the first
    /// completion token. If no engine is available, deterministic placeholder
    /// tokens keep scheduler-only tests and integrations operational.
    ///
    /// **Batched decode** (iteration 3): when multiple requests are
    /// ready for decode (prefill done, not finished), their token IDs
    /// are concatenated into one model pass so the matmul weight reads
    /// are shared across N rows (m=N instead of m=1). All-greedy batches
    /// transfer only argmax token IDs; mixed or sampled batches transfer
    /// logits once and apply each request's sampling policy and RNG to its
    /// own row. Newly admitted prompts are packed request-major into a ragged
    /// prefill pass with isolated causal KV spans.
    pub fn generate_tokens(
        &mut self,
        _batch: &Batch,
        engine: &Option<std::sync::Arc<crate::engine::Engine>>,
    ) {
        let mut generated: Vec<(usize, GeneratedStep)> = Vec::new();

        match engine {
            Some(eng) => {
                let n_running = self.running.len();
                if n_running == 0 {
                    return;
                }

                // Phase 1: ragged cross-request prefill. Prompt rows are
                // packed request-major into one model pass while Attention
                // keeps one causal KV span per request. A successful prefill
                // already computes the first completion token, so emit it in
                // this tick and exclude the request from decode below.
                let mut just_prefilled = vec![false; n_running];
                let prefill_indices: Vec<usize> = (0..n_running)
                    .filter(|&idx| {
                        !self.running[idx].finished
                            && !self.running[idx].prefill_done
                            && !self.running[idx].prompt_tokens.is_empty()
                    })
                    .collect();
                if prefill_indices.len() > 1 {
                    let mut batch_caches: Vec<_> = prefill_indices
                        .iter()
                        .map(|&idx| std::mem::take(&mut self.caches[idx]))
                        .collect();
                    let pristine_caches = batch_caches.clone();
                    let prompts: Vec<&[u32]> = prefill_indices
                        .iter()
                        .map(|&idx| self.running[idx].prompt_tokens.as_slice())
                        .collect();
                    let base_positions = vec![0; prompts.len()];
                    let has_sampling = prefill_indices
                        .iter()
                        .any(|&idx| self.running[idx].sampling.is_sampling());
                    let batch_result = if has_sampling {
                        eng.run_chunked_prefill_logits(
                            &prompts,
                            &base_positions,
                            &mut batch_caches,
                            self.max_prefill_tokens_per_pass,
                        )
                        .map(|logits_rows| {
                            logits_rows
                                .into_iter()
                                .enumerate()
                                .map(|(row, logits)| {
                                    let idx = prefill_indices[row];
                                    if self.running[idx].sampling.is_sampling() {
                                        let sampling = self.running[idx].sampling.clone();
                                        crate::sampling::sample(
                                            &logits,
                                            &sampling,
                                            &mut self.running[idx].rng,
                                        )
                                    } else {
                                        crate::sampling::greedy_argmax(&logits)
                                    }
                                })
                                .collect::<Vec<_>>()
                        })
                    } else if eng.indexed_greedy_prefill_enabled() {
                        eng.run_chunked_prefill_tokens(
                            &prompts,
                            &base_positions,
                            &mut batch_caches,
                            self.max_prefill_tokens_per_pass,
                        )
                    } else {
                        eng.run_chunked_prefill_logits(
                            &prompts,
                            &base_positions,
                            &mut batch_caches,
                            self.max_prefill_tokens_per_pass,
                        )
                        .map(|rows| {
                            rows.into_iter()
                                .map(|logits| crate::sampling::greedy_argmax(&logits))
                                .collect()
                        })
                    };
                    match batch_result {
                        Ok(next_tokens) => {
                            for (&idx, cache) in prefill_indices.iter().zip(batch_caches) {
                                self.caches[idx] = cache;
                            }
                            for (&idx, next) in prefill_indices.iter().zip(next_tokens) {
                                self.running[idx].last_token_id = next;
                                self.running[idx].prefill_done = true;
                                just_prefilled[idx] = true;
                                generated.push((idx, Ok((next, next.to_string()))));
                            }
                        }
                        Err(error) => {
                            warn!("batched prefill failed ({}): per-request fallback", error);
                            for (&idx, cache) in prefill_indices.iter().zip(pristine_caches) {
                                self.caches[idx] = cache;
                            }
                            for &idx in &prefill_indices {
                                let result = run_prefill_request(
                                    eng,
                                    &mut self.running[idx],
                                    &mut self.caches[idx],
                                    self.max_prefill_tokens_per_pass,
                                );
                                match result {
                                    Ok(next) => {
                                        self.running[idx].last_token_id = next;
                                        generated.push((idx, Ok((next, next.to_string()))));
                                    }
                                    Err(error) => generated.push((idx, Err(error))),
                                }
                                self.running[idx].prefill_done = true;
                                just_prefilled[idx] = true;
                            }
                        }
                    }
                } else if let Some(&idx) = prefill_indices.first() {
                    let result = run_prefill_request(
                        eng,
                        &mut self.running[idx],
                        &mut self.caches[idx],
                        self.max_prefill_tokens_per_pass,
                    );
                    match result {
                        Ok(next) => {
                            self.running[idx].last_token_id = next;
                            generated.push((idx, Ok((next, next.to_string()))));
                        }
                        Err(error) => generated.push((idx, Err(error))),
                    }
                    self.running[idx].prefill_done = true;
                    just_prefilled[idx] = true;
                }

                // Phase 2: decode. A mixed greedy/sampled batch requests
                // logits once, then applies each request's own policy and RNG
                // to its row. An all-greedy batch keeps the device Argmax
                // boundary and transfers only one token per request.
                let batch_indices: Vec<usize> = (0..n_running)
                    .filter(|&i| !self.running[i].finished && !just_prefilled[i])
                    .collect();

                if batch_indices.len() == 1 {
                    let idx = batch_indices[0];
                    let input_token = self.running[idx].last_token_id;
                    let position = self.running[idx].prompt_tokens.len() as u32
                        + self.running[idx].tokens_generated;
                    let result = if self.running[idx].sampling.is_sampling() {
                        let sampling = self.running[idx].sampling.clone();
                        run_one_step_sample(
                            eng,
                            input_token,
                            position,
                            &mut self.caches[idx],
                            &sampling,
                            &mut self.running[idx].rng,
                        )
                    } else {
                        run_one_step(eng, input_token, position, &mut self.caches[idx])
                    }
                    .map_err(|error| {
                        format!("decode failed for {:?}: {error:#}", self.running[idx].id)
                    });
                    generated.push((idx, result));
                } else if batch_indices.len() > 1 {
                    // True batched decode: m=N matmul, shared weight reads.
                    let token_ids: Vec<u32> = batch_indices
                        .iter()
                        .map(|&i| self.running[i].last_token_id)
                        .collect();
                    let positions: Vec<u32> = batch_indices
                        .iter()
                        .map(|&i| {
                            self.running[i].prompt_tokens.len() as u32
                                + self.running[i].tokens_generated
                        })
                        .collect();
                    let mut batch_caches: Vec<_> = batch_indices
                        .iter()
                        .map(|&i| std::mem::take(&mut self.caches[i]))
                        .collect();
                    let has_sampling = batch_indices
                        .iter()
                        .any(|&idx| self.running[idx].sampling.is_sampling());
                    let batch_result = if has_sampling {
                        eng.run_batched_decode_logits(&token_ids, &positions, &mut batch_caches)
                            .map(|logits| {
                                logits
                                    .into_iter()
                                    .enumerate()
                                    .map(|(row, logits)| {
                                        let idx = batch_indices[row];
                                        if self.running[idx].sampling.is_sampling() {
                                            let sampling = self.running[idx].sampling.clone();
                                            crate::sampling::sample(
                                                &logits,
                                                &sampling,
                                                &mut self.running[idx].rng,
                                            )
                                        } else {
                                            crate::sampling::greedy_argmax(&logits)
                                        }
                                    })
                                    .collect::<Vec<_>>()
                            })
                    } else {
                        eng.run_batched_decode(&token_ids, &positions, &mut batch_caches)
                    };
                    match batch_result {
                        Ok(next_tokens) => {
                            for (&idx, cache) in batch_indices.iter().zip(batch_caches) {
                                self.caches[idx] = cache;
                            }
                            for (i, &idx) in batch_indices.iter().enumerate() {
                                let next = next_tokens
                                    .get(i)
                                    .copied()
                                    .unwrap_or(self.running[idx].last_token_id);
                                generated.push((idx, Ok((next, format!("{}", next)))));
                            }
                        }
                        Err(e) => {
                            warn!("batched decode failed ({}): per-request fallback", e);
                            for (&idx, cache) in batch_indices.iter().zip(batch_caches) {
                                self.caches[idx] = cache;
                            }
                            for &idx in &batch_indices {
                                let input_token = self.running[idx].last_token_id;
                                let position = self.running[idx].prompt_tokens.len() as u32
                                    + self.running[idx].tokens_generated;
                                let step_result = if self.running[idx].sampling.is_sampling() {
                                    let sampling = self.running[idx].sampling.clone();
                                    run_one_step_sample(
                                        eng,
                                        input_token,
                                        position,
                                        &mut self.caches[idx],
                                        &sampling,
                                        &mut self.running[idx].rng,
                                    )
                                } else {
                                    run_one_step(eng, input_token, position, &mut self.caches[idx])
                                };
                                let result = step_result.map_err(|error| {
                                    format!(
                                        "batched decode fallback failed for {:?}: {error:#}",
                                        self.running[idx].id
                                    )
                                });
                                generated.push((idx, result));
                            }
                        }
                    }
                }
            }
            None => {
                for idx in 0..self.running.len() {
                    if self.running[idx].finished {
                        continue;
                    }
                    generated.push((
                        idx,
                        Ok((0u32, format!("tok_{}", self.running[idx].tokens_generated))),
                    ));
                }
            }
        }

        for (idx, result) in generated {
            let req = &mut self.running[idx];
            let (next_token, token_str) = match result {
                Ok(token) => token,
                Err(error) => {
                    warn!("request {:?} inference failed: {}", req.id, error);
                    flush_pending(req, req.pending.len());
                    req.error = Some(error);
                    req.finished = true;
                    req.finish_reason = Some("error".into());
                    continue;
                }
            };
            // Token IDs are useful only for deep request tracing. Keeping this
            // at INFO performs synchronous formatting and log writes once per
            // generated token, directly inside the latency-critical decode
            // loop used by production benchmarks.
            trace!(
                "request {:?} step {} -> token_id={}",
                req.id,
                req.tokens_generated,
                next_token
            );
            req.last_token_id = next_token;
            req.tokens_generated += 1;
            req.pending.push((next_token, token_str));

            let matched_stop_len = req
                .stop_sequences
                .iter()
                .filter(|sequence| {
                    sequence.len() <= req.pending.len()
                        && req.pending[req.pending.len() - sequence.len()..]
                            .iter()
                            .map(|(id, _)| id)
                            .eq(sequence.iter())
                })
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            if matched_stop_len > 0 {
                req.pending.truncate(req.pending.len() - matched_stop_len);
                flush_pending(req, req.pending.len());
                req.finished = true;
                req.finish_reason = Some("stop".into());
            } else if req.tokens_generated >= req.max_tokens {
                flush_pending(req, req.pending.len());
                req.finished = true;
                req.finish_reason = Some("length".into());
            } else {
                let retained_prefix = req
                    .stop_sequences
                    .iter()
                    .map(Vec::len)
                    .max()
                    .unwrap_or(1)
                    .saturating_sub(1);
                let visible = req.pending.len().saturating_sub(retained_prefix);
                flush_pending(req, visible);
            }
            if !req.finished {
                // Before the next decode, the physical cache contains every
                // prompt token plus each generated token consumed so far.
                // Reserve that complete sequence, not merely the completion
                // suffix, or long prompts silently overcommit capacity.
                let cached_tokens = req
                    .prompt_tokens
                    .len()
                    .saturating_add(req.tokens_generated as usize)
                    .max(1);
                let needed_pages = cached_tokens.div_ceil(self.config.page_size);
                let additional_pages = needed_pages.saturating_sub(req.cache_pages.len());
                if additional_pages > 0 {
                    if let Some(pages) = self.cache.alloc_many(additional_pages) {
                        req.cache_pages.extend(pages);
                    } else {
                        warn!("KV cache exhausted for {:?}", req.id);
                        flush_pending(req, req.pending.len());
                        req.finished = true;
                        req.finish_reason = Some("cache_exhausted".into());
                    }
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

    /// Return an internally consistent scheduler pressure snapshot.
    pub fn stats(&self) -> SchedulerStats {
        let resident_kv_tokens = self
            .caches
            .iter()
            .map(|cache| {
                let host_rows = cache
                    .layers
                    .values()
                    .map(|layer| layer.step_count as usize)
                    .max()
                    .unwrap_or(0);
                let device_rows = cache
                    .device
                    .as_ref()
                    .and_then(|device| {
                        device
                            .layers
                            .values()
                            .map(|layer| layer.step_count as usize)
                            .max()
                    })
                    .unwrap_or(0);
                host_rows.max(device_rows)
            })
            .fold(0usize, usize::saturating_add);
        let device_kv_allocated_tokens = self
            .caches
            .iter()
            .filter_map(|cache| cache.device.as_ref())
            .map(|device| {
                device
                    .layers
                    .values()
                    .map(|layer| layer.capacity_rows as usize)
                    .max()
                    .unwrap_or(0)
            })
            .fold(0usize, usize::saturating_add);
        SchedulerStats {
            queued_requests: self.queue.len(),
            queued_prompt_tokens: self
                .queue
                .iter()
                .map(|request| request.prompt_tokens.len())
                .fold(0usize, usize::saturating_add),
            running_requests: self.running.len(),
            finished_requests: self.finished.len(),
            cache_pages_used: self.cache.used_pages(),
            cache_pages_total: self.cache.total_pages(),
            cache_page_size: self.config.page_size,
            max_batch_size: self.config.max_batch_size,
            default_max_tokens: self.config.default_max_tokens,
            max_prefill_tokens_per_pass: self.max_prefill_tokens_per_pass,
            max_queued_requests: self.max_queued_requests,
            rejected_requests_total: self.rejected_requests_total,
            resident_kv_tokens,
            device_kv_allocated_tokens,
            admission_bypasses_total: self.admission_bypasses_total,
        }
    }

    /// Check whether a request with the given ID is finished.
    /// Looks in both the running set (in-flight requests with the
    /// `finished` flag set on the most recent step) and the parked
    /// `finished` map (evicted requests awaiting `take_finished`).
    pub fn is_finished(&self, id: RequestId) -> bool {
        self.finished.contains_key(&id) || self.running.iter().any(|r| r.id == id && r.finished)
    }

    /// Number of requests parked in the `finished` map awaiting
    /// `take_finished`. KV caches are released as soon as requests are
    /// parked, but a monotonically-growing output count still signals
    /// that stream/blocking handlers are not draining completions.
    pub fn finished_count(&self) -> usize {
        self.finished.len()
    }

    /// Drain the generated tokens + finish reason for a completed
    /// request. Returns `None` if the request is unknown or not yet
    /// finished. Used by blocking and streaming HTTP responses.
    ///
    /// This removes the request and its KV cache immediately even when
    /// the handler observes completion before the next scheduler tick.
    /// Leaving an empty request in `running` would let `step()` park it
    /// again after the response had already drained it.
    pub fn take_finished(&mut self, id: RequestId) -> Option<FinishedOutput> {
        if let Some(mut req) = self.finished.remove(&id) {
            let toks = std::mem::take(&mut req.generated);
            return Some(FinishedOutput {
                tokens: toks,
                finish_reason: req.finish_reason,
                error: req.error,
                prompt_tokens: req.prompt_tokens.len() as u32,
                completion_tokens: req.tokens_generated,
            });
        }
        let index = self
            .running
            .iter()
            .position(|request| request.id == id && request.finished)?;
        let mut req = self.running.remove(index);
        let _cache = self.caches.remove(index);
        for page in req.cache_pages.drain(..) {
            self.cache.free(page);
        }
        let toks = std::mem::take(&mut req.generated);
        let reason = req.finish_reason;
        Some(FinishedOutput {
            tokens: toks,
            finish_reason: reason,
            error: req.error,
            prompt_tokens: req.prompt_tokens.len() as u32,
            completion_tokens: req.tokens_generated,
        })
    }

    /// Cancel an in-flight or parked request and release every scheduler
    /// and KV-cache resource it owns. Used when an SSE client disconnects
    /// before generation reaches a terminal token.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        if let Some(index) = self.queue.iter().position(|request| request.id == id) {
            self.queue.remove(index);
            return true;
        }
        if let Some(index) = self.running.iter().position(|request| request.id == id) {
            let mut req = self.running.remove(index);
            let _cache = self.caches.remove(index);
            for page in req.cache_pages.drain(..) {
                self.cache.free(page);
            }
            return true;
        }
        self.finished.remove(&id).is_some()
    }
}

fn flush_pending(req: &mut ScheduledRequest, count: usize) {
    for (id, fallback_str) in req.pending.drain(..count) {
        req.generated.push((id, fallback_str.clone()));
        if let Some(tx) = &req.tx {
            let _ = tx.send(StreamEvent::Token { id, fallback_str });
        }
    }
}

/// A generated token identifier and its decoded text fragment.
pub type GeneratedToken = (u32, String);

/// Drained output and terminal state for one request.
pub struct FinishedOutput {
    /// Visible generated tokens, excluding matched stop sequences.
    pub tokens: Vec<GeneratedToken>,
    /// OpenAI-compatible completion reason for successful generation.
    pub finish_reason: Option<String>,
    /// Terminal inference diagnostic when generation failed.
    pub error: Option<String>,
    /// Encoded prompt length.
    pub prompt_tokens: u32,
    /// Exact number of model tokens generated.
    pub completion_tokens: u32,
}

/// Shared scheduler handle used by the HTTP server.
pub type SchedulerHandle = Arc<Mutex<Scheduler>>;

fn run_prefill_request(
    engine: &crate::engine::Engine,
    request: &mut ScheduledRequest,
    cache: &mut crate::engine::RequestKvCache,
    max_prefill_tokens_per_pass: usize,
) -> Result<u32, String> {
    let prompt_tokens = request.prompt_tokens.clone();
    let pristine_cache = cache.clone();
    let prefill_result = if request.sampling.is_sampling() {
        engine
            .run_chunked_prefill_logits(
                &[prompt_tokens.as_slice()],
                &[0],
                std::slice::from_mut(cache),
                max_prefill_tokens_per_pass,
            )
            .and_then(|mut logits_rows| {
                let logits = logits_rows
                    .pop()
                    .filter(|logits| !logits.is_empty())
                    .context("prefill returned empty logits")?;
                let sampling = request.sampling.clone();
                Ok(crate::sampling::sample(
                    &logits,
                    &sampling,
                    &mut request.rng,
                ))
            })
    } else if engine.indexed_greedy_prefill_enabled() {
        engine
            .run_chunked_prefill_tokens(
                &[prompt_tokens.as_slice()],
                &[0],
                std::slice::from_mut(cache),
                max_prefill_tokens_per_pass,
            )
            .and_then(|tokens| {
                tokens
                    .first()
                    .copied()
                    .context("prefill returned no greedy token")
            })
    } else {
        engine
            .run_chunked_prefill_logits(
                &[prompt_tokens.as_slice()],
                &[0],
                std::slice::from_mut(cache),
                max_prefill_tokens_per_pass,
            )
            .and_then(|mut logits_rows| {
                let logits = logits_rows
                    .pop()
                    .filter(|logits| !logits.is_empty())
                    .context("prefill returned empty logits")?;
                Ok(crate::sampling::greedy_argmax(&logits))
            })
    };
    match prefill_result {
        Ok(token) => Ok(token),
        Err(prefill_error) => {
            warn!("prefill failed for {:?}: {}", request.id, prefill_error);
            *cache = pristine_cache;
            let mut last = None;
            for (pos, &token) in prompt_tokens.iter().enumerate() {
                let position = u32::try_from(pos).map_err(|_| {
                    format!("prefill failed ({prefill_error:#}); prompt position {pos} exceeds u32")
                })?;
                let is_last = pos + 1 == prompt_tokens.len();
                let step = if is_last && request.sampling.is_sampling() {
                    let sampling = request.sampling.clone();
                    run_one_step_sample(engine, token, position, cache, &sampling, &mut request.rng)
                } else {
                    run_one_step(engine, token, position, cache)
                };
                match step {
                    Ok((next, _)) => last = Some(next),
                    Err(error) => {
                        return Err(format!(
                            "prefill failed ({prefill_error:#}); per-token fallback failed at position {pos}: {error:#}"
                        ));
                    }
                }
            }
            last.ok_or_else(|| {
                format!("prefill failed ({prefill_error:#}); per-token fallback produced no token")
            })
        }
    }
}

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
    use smid_ir::{
        ir::{IrModule, Node, NodeId},
        ops::{DType, Gather, MatMul, Op, Reduce, ReduceOp},
        TensorId,
    };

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
            stop: None,
        }
    }

    fn tiny_lm_engine() -> std::sync::Arc<crate::engine::Engine> {
        // token 0 embeds as +1 and produces logits [-1, 0, +1].
        // token 2 embeds as -1 and reverses that distribution.
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::Gather(Gather {
                        vocab_size: 3,
                        embedding_dim: 1,
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 3,
                        k: 1,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("lm_head.weight".into()),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::Reduce(Reduce {
                        dim: 1,
                        op: ReduceOp::Argmax,
                    }),
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                },
            ],
        };
        let mut engine = crate::engine::Engine::compile_cpu_fallback(&module).unwrap();
        engine
            .weights
            .insert("model.embed_tokens.weight".into(), vec![1.0, 0.0, -1.0]);
        engine
            .weights
            .insert("lm_head.weight".into(), vec![-1.0, 0.0, 1.0]);
        std::sync::Arc::new(engine)
    }

    fn invalid_engine() -> std::sync::Arc<crate::engine::Engine> {
        let module = IrModule {
            inputs: Vec::new(),
            outputs: Vec::new(),
            nodes: Vec::new(),
        };
        std::sync::Arc::new(crate::engine::Engine::compile_cpu_fallback(&module).unwrap())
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
        assert_eq!(
            sched.stats(),
            SchedulerStats {
                queued_requests: 0,
                queued_prompt_tokens: 0,
                running_requests: 2,
                finished_requests: 0,
                cache_pages_used: 2,
                cache_pages_total: 4,
                cache_page_size: 2,
                max_batch_size: 2,
                default_max_tokens: 10,
                max_prefill_tokens_per_pass: DEFAULT_MAX_PREFILL_TOKENS_PER_PASS,
                max_queued_requests: DEFAULT_MAX_QUEUED_REQUESTS,
                rejected_requests_total: 0,
                resident_kv_tokens: 0,
                device_kv_allocated_tokens: 0,
                admission_bypasses_total: 0,
            }
        );
    }

    #[test]
    fn model_context_expands_default_logical_cache_capacity() {
        let default = SchedulerConfig::for_model_context(None);
        assert_eq!(default.num_cache_pages * default.page_size, 256 * 16);

        let long_context = SchedulerConfig::for_model_context(Some(32_768));
        assert_eq!(long_context.page_size, 16);
        assert_eq!(long_context.num_cache_pages, 2_048);
        assert_eq!(
            long_context.num_cache_pages * long_context.page_size,
            32_768
        );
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
    fn bounded_admission_rejects_atomically_and_reports_pressure() {
        let mut sched = Scheduler::new_with_limits(
            SchedulerConfig {
                max_batch_size: 1,
                default_max_tokens: 10,
                num_cache_pages: 4,
                page_size: 2,
            },
            DEFAULT_MAX_PREFILL_TOKENS_PER_PASS,
            2,
        );

        let (first, _) = sched
            .try_enqueue_with_prompt_and_stops(dummy_request(false), vec![1, 2, 3], Vec::new())
            .unwrap();
        let (second, _) = sched
            .try_enqueue_with_prompt_and_stops(dummy_request(false), vec![4, 5], Vec::new())
            .unwrap();
        let error = sched
            .try_enqueue_with_prompt_and_stops(dummy_request(false), vec![6], Vec::new())
            .unwrap_err();
        assert_eq!(
            error,
            SchedulerOverloaded {
                queued_requests: 2,
                max_queued_requests: 2,
            }
        );

        let stats = sched.stats();
        assert_eq!(stats.queued_requests, 2);
        assert_eq!(stats.queued_prompt_tokens, 5);
        assert_eq!(stats.max_queued_requests, 2);
        assert_eq!(stats.rejected_requests_total, 1);

        assert!(sched.cancel(first));
        let (after_rejection, _) = sched
            .try_enqueue_with_prompt_and_stops(dummy_request(false), vec![7], Vec::new())
            .unwrap();
        assert_eq!(second, RequestId(1));
        assert_eq!(after_rejection, RequestId(2));
    }

    #[test]
    fn stats_track_live_model_cache_rows() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 10,
            num_cache_pages: 4,
            page_size: 2,
        });
        sched.enqueue_with_prompt(dummy_request(false), vec![1, 2]);
        sched.enqueue_with_prompt(dummy_request(false), vec![3, 4, 5]);
        sched.step();
        sched.caches[0].layers.insert(
            0,
            crate::engine::LayerCache {
                k: Vec::new(),
                v: Vec::new(),
                step_count: 2,
            },
        );
        sched.caches[0].layers.insert(
            1,
            crate::engine::LayerCache {
                k: Vec::new(),
                v: Vec::new(),
                step_count: 2,
            },
        );

        let stats = sched.stats();
        assert_eq!(stats.resident_kv_tokens, 2);
        assert_eq!(stats.device_kv_allocated_tokens, 0);
        assert_eq!(stats.queued_prompt_tokens, 3);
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
    fn admission_reserves_every_prompt_page() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 3,
            num_cache_pages: 2,
            page_size: 2,
        });

        let (long_prompt, _) = sched.enqueue_with_prompt(dummy_request(false), vec![1, 2, 3]);
        sched.enqueue(dummy_request(false));

        let batch = sched.step();
        assert_eq!(batch.requests, vec![long_prompt]);
        assert_eq!(sched.running[0].cache_pages.len(), 2);
        assert_eq!(sched.queue_depth(), 1);
    }

    #[test]
    fn cache_fit_admission_bypasses_a_blocked_large_prompt() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 3,
            default_max_tokens: 3,
            num_cache_pages: 2,
            page_size: 2,
        });

        let (occupant, _) = sched.enqueue_with_prompt(dummy_request(false), vec![1]);
        assert_eq!(sched.step().requests, vec![occupant]);
        let (blocked, _) = sched.enqueue_with_prompt(dummy_request(false), vec![2, 3, 4]);
        let (fitting, _) = sched.enqueue_with_prompt(dummy_request(false), vec![5]);

        let batch = sched.step();
        assert_eq!(batch.requests, vec![occupant, fitting]);
        assert_eq!(sched.queue.front().map(|request| request.id), Some(blocked));
        assert_eq!(sched.queue[0].admission_bypasses, 1);
        assert_eq!(sched.stats().admission_bypasses_total, 1);
    }

    #[test]
    fn cache_fit_bypasses_stop_before_starving_the_queue_head() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 3,
            num_cache_pages: 2,
            page_size: 2,
        });

        let (occupant, _) = sched.enqueue_with_prompt(dummy_request(false), vec![1]);
        sched.step();
        let (blocked, _) = sched.enqueue_with_prompt(dummy_request(false), vec![2, 3, 4]);

        let mut last_fitting = None;
        for token in 0..MAX_ADMISSION_BYPASSES {
            let (fitting, _) =
                sched.enqueue_with_prompt(dummy_request(false), vec![10 + token as u32]);
            sched.step();
            assert!(sched.running_requests().contains(&fitting));
            if let Some(previous) = last_fitting {
                assert!(!sched.running_requests().contains(&previous));
            }
            sched
                .running
                .iter_mut()
                .find(|request| request.id == fitting)
                .unwrap()
                .finished = true;
            last_fitting = Some(fitting);
        }

        let (held_back, _) = sched.enqueue_with_prompt(dummy_request(false), vec![99]);
        let batch = sched.step();
        assert_eq!(batch.requests, vec![occupant]);
        assert_eq!(
            sched
                .queue
                .iter()
                .map(|request| request.id)
                .collect::<Vec<_>>(),
            vec![blocked, held_back]
        );
        assert_eq!(sched.queue[0].admission_bypasses, MAX_ADMISSION_BYPASSES);

        sched
            .running
            .iter_mut()
            .find(|request| request.id == occupant)
            .unwrap()
            .finished = true;
        let batch = sched.step();
        assert_eq!(batch.requests, vec![blocked]);
        assert_eq!(sched.stats().admission_bypasses_total, 8);
    }

    #[test]
    fn impossible_prompt_fails_without_blocking_queue() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 3,
            num_cache_pages: 2,
            page_size: 2,
        });

        let (impossible, rx) = sched.enqueue_with_prompt(dummy_request(true), vec![1, 2, 3, 4, 5]);
        let (fits, _) = sched.enqueue(dummy_request(false));

        let batch = sched.step();
        assert_eq!(batch.requests, vec![fits]);
        assert_eq!(sched.queue_depth(), 0);

        let mut rx = rx.unwrap();
        assert!(matches!(
            rx.try_recv(),
            Ok(StreamEvent::Error { message })
                if message.contains("requires 3 KV cache pages")
        ));
        let output = sched.take_finished(impossible).unwrap();
        assert!(output
            .error
            .as_deref()
            .is_some_and(|message| message.contains("scheduler capacity is 2")));
    }

    #[test]
    fn cache_growth_includes_prompt_and_generated_tokens() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 3,
            num_cache_pages: 2,
            page_size: 2,
        });

        let (first, _) = sched.enqueue_with_prompt(dummy_request(false), vec![1, 2]);
        let batch = sched.step();
        assert_eq!(batch.requests, vec![first]);
        assert_eq!(sched.running[0].cache_pages.len(), 1);

        sched.generate_tokens(&batch, &None);
        assert_eq!(sched.running[0].tokens_generated, 1);
        assert_eq!(sched.running[0].cache_pages.len(), 2);

        sched.enqueue(dummy_request(false));
        let batch = sched.step();
        assert_eq!(batch.requests, vec![first]);
        assert_eq!(sched.queue_depth(), 1);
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
            StreamEvent::Done {
                finish_reason,
                completion_tokens,
                prompt_tokens,
            } => {
                assert_eq!(finish_reason, "length");
                assert_eq!(*completion_tokens, 3);
                assert_eq!(*prompt_tokens, 0);
            }
            other => panic!("expected Done last, got {other:?}"),
        }
    }

    #[test]
    fn configured_stop_token_finishes_before_max_tokens() {
        let mut request = dummy_request(false);
        request.max_tokens = Some(8);
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 8,
            num_cache_pages: 4,
            page_size: 2,
        });
        sched.enqueue_with_prompt_and_stops(request, Vec::new(), vec![vec![0]]);
        let batch = sched.step();

        // The stub path emits token id 0, which is configured as EOS.
        sched.generate_tokens(&batch, &None);
        assert!(sched.running[0].finished);
        assert_eq!(sched.running[0].tokens_generated, 1);
        assert_eq!(sched.running[0].finish_reason.as_deref(), Some("stop"));
        assert!(sched.running[0].generated.is_empty());
    }

    #[test]
    fn multi_token_stop_is_suppressed_from_streaming_output() {
        let mut request = dummy_request(true);
        request.max_tokens = Some(8);
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 8,
            num_cache_pages: 4,
            page_size: 2,
        });
        let (_, rx) = sched.enqueue_with_prompt_and_stops(request, Vec::new(), vec![vec![0, 0]]);
        let batch = sched.step();

        sched.generate_tokens(&batch, &None);
        assert!(!sched.running[0].finished);
        assert!(sched.running[0].generated.is_empty());
        assert_eq!(sched.running[0].pending.len(), 1);

        sched.generate_tokens(&batch, &None);
        assert!(sched.running[0].finished);
        assert_eq!(sched.running[0].finish_reason.as_deref(), Some("stop"));
        assert!(sched.running[0].generated.is_empty());
        let _ = sched.step();

        let mut rx = rx.unwrap();
        let events: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            StreamEvent::Done {
                finish_reason,
                completion_tokens: 2,
                prompt_tokens: 0,
            } if finish_reason == "stop"
        ));
    }

    #[test]
    fn slow_stream_consumer_does_not_lose_tokens() {
        let mut request = dummy_request(true);
        request.max_tokens = Some(100);
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 100,
            num_cache_pages: 128,
            page_size: 1,
        });
        let (_, rx) = sched.enqueue(request);
        let batch = sched.step();
        for _ in 0..100 {
            sched.generate_tokens(&batch, &None);
        }
        let _ = sched.step();

        // Do not read until generation is completely over. The historical
        // bounded try_send channel retained only its first 64 events.
        let mut rx = rx.unwrap();
        let events: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(events.len(), 101);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, StreamEvent::Token { .. }))
                .count(),
            100
        );
        assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
    }

    #[test]
    fn inference_failure_is_terminal_and_never_becomes_fake_text() {
        let engine = Some(invalid_engine());

        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 3,
            num_cache_pages: 4,
            page_size: 2,
        });
        let (id, rx) = sched.enqueue(dummy_request(true));
        let batch = sched.step();
        sched.running[0].prefill_done = true;
        sched.running[0].last_token_id = 0;
        sched.generate_tokens(&batch, &engine);

        assert!(sched.running[0].finished);
        assert_eq!(sched.running[0].finish_reason.as_deref(), Some("error"));
        assert!(sched.running[0].generated.is_empty());
        assert!(sched.running[0].error.is_some());
        let _ = sched.step();

        let mut rx = rx.unwrap();
        let events: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(events.len(), 1);
        assert!(
            matches!(&events[0], StreamEvent::Error { message } if message.contains("decode failed"))
        );

        let output = sched.take_finished(id).unwrap();
        assert!(output.tokens.is_empty());
        assert_eq!(output.finish_reason.as_deref(), Some("error"));
        assert!(output.error.unwrap().contains("decode failed"));
    }

    #[test]
    fn prefill_and_fallback_failure_is_terminal() {
        let engine = Some(invalid_engine());
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 3,
            num_cache_pages: 4,
            page_size: 2,
        });
        sched.enqueue_with_prompt(dummy_request(false), vec![1, 2]);
        let batch = sched.step();
        sched.generate_tokens(&batch, &engine);

        assert!(sched.running[0].finished);
        assert!(sched.running[0].generated.is_empty());
        assert!(sched.running[0]
            .error
            .as_deref()
            .is_some_and(|error| error.contains("prefill failed")));
    }

    #[test]
    fn sampled_request_keeps_sampling_semantics_beside_greedy_peer() {
        let engine = Some(tiny_lm_engine());
        let sampling = crate::sampling::SamplingConfig {
            temperature: 10.0,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let (seed, expected) = (0u64..100)
            .find_map(|seed| {
                let mut rng = fastrand::Rng::with_seed(seed);
                let token = crate::sampling::sample(&[-1.0, 0.0, 1.0], &sampling, &mut rng);
                (token != 2).then_some((seed, token))
            })
            .expect("at least one deterministic seed should sample a non-argmax token");

        let mut sampled = dummy_request(false);
        sampled.temperature = Some(sampling.temperature);
        sampled.seed = Some(seed);
        let greedy = dummy_request(false);

        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 3,
            num_cache_pages: 4,
            page_size: 2,
        });
        sched.enqueue(sampled);
        sched.enqueue(greedy);
        let batch = sched.step();
        for request in &mut sched.running {
            request.prefill_done = true;
            request.last_token_id = 0;
        }

        sched.generate_tokens(&batch, &engine);
        assert_eq!(sched.running[0].generated[0].0, expected);
        assert_ne!(sched.running[0].generated[0].0, 2);
        assert_eq!(sched.running[1].generated[0].0, 2);
    }

    #[test]
    fn ragged_batched_prefill_preserves_request_local_sampling() {
        let engine = Some(tiny_lm_engine());
        let sampling = crate::sampling::SamplingConfig {
            temperature: 10.0,
            top_k: None,
            top_p: None,
            seed: None,
        };
        let (seed, expected) = (0u64..100)
            .find_map(|seed| {
                let mut rng = fastrand::Rng::with_seed(seed);
                let token = crate::sampling::sample(&[-1.0, 0.0, 1.0], &sampling, &mut rng);
                (token != 2).then_some((seed, token))
            })
            .expect("a deterministic seed should sample a non-argmax token");

        let mut sampled = dummy_request(false);
        sampled.temperature = Some(sampling.temperature);
        sampled.seed = Some(seed);
        let greedy = dummy_request(false);
        let mut sched = Scheduler::new_with_prefill_token_budget(
            SchedulerConfig {
                max_batch_size: 2,
                default_max_tokens: 3,
                num_cache_pages: 4,
                page_size: 2,
            },
            1,
        );
        sched.enqueue_with_prompt(sampled, vec![0]);
        sched.enqueue_with_prompt(greedy, vec![2, 0]);
        let batch = sched.step();

        sched.generate_tokens(&batch, &engine);

        assert!(sched.running.iter().all(|request| request.prefill_done));
        assert_eq!(sched.running[0].generated[0].0, expected);
        assert_ne!(sched.running[0].generated[0].0, 2);
        assert_eq!(sched.running[1].generated[0].0, 2);
        assert_eq!(sched.running[0].tokens_generated, 1);
        assert_eq!(sched.running[1].tokens_generated, 1);
    }

    #[test]
    fn prefill_emits_first_completion_before_decode() {
        // token 0 embeds as +1, so the LM head selects token 2. Token 2
        // embeds as -1, so the following decode selects token 0. This makes
        // a one-token shift observable: the historical bug emitted 0 first.
        let engine = Some(tiny_lm_engine());

        let mut request = dummy_request(false);
        request.max_tokens = Some(2);
        let mut sched = Scheduler::new_with_prefill_token_budget(
            SchedulerConfig {
                max_batch_size: 1,
                default_max_tokens: 2,
                num_cache_pages: 4,
                page_size: 2,
            },
            1,
        );
        sched.enqueue_with_prompt(request, vec![2, 0]);
        let batch = sched.step();

        sched.generate_tokens(&batch, &engine);
        assert_eq!(sched.running[0].generated, vec![(2, "2".into())]);
        assert_eq!(sched.running[0].tokens_generated, 1);

        sched.generate_tokens(&batch, &engine);
        assert_eq!(
            sched.running[0].generated,
            vec![(2, "2".into()), (0, "0".into())]
        );
        assert_eq!(sched.running[0].tokens_generated, 2);
    }

    #[test]
    fn finished_count_tracks_drained_requests() {
        // Regression guard for abandoned completion records. Device KV
        // is released when the request is parked; the HTTP layer still
        // drains the generated output record afterward.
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
        // old stream_response, this output would stay forever. KV
        // allocations are now released at park time independently.
        let _ = sched.step();
        assert_eq!(
            sched.finished_count(),
            1,
            "request should be parked after finish+step"
        );
        assert!(sched.is_finished(id));

        // Drain it (the contract `stream_response` is now bound to).
        let drained = sched.take_finished(id);
        assert!(
            drained.is_some(),
            "take_finished must succeed for a parked request"
        );
        assert_eq!(
            sched.finished_count(),
            0,
            "drained request must be removed from finished"
        );
        assert!(!sched.is_finished(id));

        // Idempotent: a second take returns None and does not panic.
        let drained_again = sched.take_finished(id);
        assert!(drained_again.is_none());
        assert_eq!(sched.finished_count(), 0);
    }

    #[test]
    fn take_finished_before_parking_removes_request_immediately() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 1,
            num_cache_pages: 1,
            page_size: 1,
        });
        let (id, _) = sched.enqueue(dummy_request(false));
        let _ = sched.step();
        sched.running[0].max_tokens = 1;
        sched.generate_tokens(&Batch::default(), &None);
        assert!(sched.is_finished(id));

        let output = sched.take_finished(id);
        assert!(output.is_some());
        assert!(sched.running.is_empty());
        assert!(sched.caches.is_empty());
        assert!(!sched.is_finished(id));

        // The page was released immediately, so another request can
        // be admitted without an intervening scheduler eviction tick.
        let (next, _) = sched.enqueue(dummy_request(false));
        let batch = sched.step();
        assert_eq!(batch.requests, vec![next]);
    }

    #[test]
    fn cancel_releases_running_request_resources() {
        let mut sched = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            default_max_tokens: 3,
            num_cache_pages: 1,
            page_size: 1,
        });
        let (id, _) = sched.enqueue(dummy_request(true));
        let _ = sched.step();
        assert!(sched.cancel(id));
        assert!(sched.is_idle());
        assert!(sched.caches.is_empty());
        assert!(!sched.cancel(id));

        let (next, _) = sched.enqueue(dummy_request(false));
        let batch = sched.step();
        assert_eq!(batch.requests, vec![next]);
    }
}
