use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use smid_runtime::api::{ChatCompletionRequest, Message};
use smid_runtime::scheduler::{
    Scheduler, SchedulerConfig, DEFAULT_MAX_PREFILL_TOKENS_PER_PASS, MAX_ADMISSION_BYPASSES,
};

fn request() -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: "scheduler-bench".into(),
        messages: vec![Message {
            role: "user".into(),
            content: "x".into(),
        }],
        stream: false,
        max_tokens: Some(16),
        temperature: None,
        top_p: None,
        top_k: None,
        seed: None,
        stop: None,
    }
}

fn scheduler(max_queued_requests: usize) -> Scheduler {
    Scheduler::new_with_limits(
        SchedulerConfig {
            max_batch_size: 2,
            default_max_tokens: 16,
            num_cache_pages: 2,
            page_size: 16,
        },
        DEFAULT_MAX_PREFILL_TOKENS_PER_PASS,
        max_queued_requests,
    )
}

fn mixed_prompt_bypass(c: &mut Criterion) {
    c.bench_function("scheduler/cache_fit_bypass_to_fairness_limit", |b| {
        b.iter(|| {
            let mut scheduler = scheduler(MAX_ADMISSION_BYPASSES + 2);
            let occupant = scheduler.enqueue_with_prompt(request(), vec![1]).0;
            scheduler.step();
            let blocked = scheduler.enqueue_with_prompt(request(), vec![2; 17]).0;

            for token in 0..MAX_ADMISSION_BYPASSES {
                let fitting = scheduler
                    .enqueue_with_prompt(request(), vec![token as u32])
                    .0;
                scheduler.step();
                assert!(scheduler.cancel(fitting));
            }

            let held_back = scheduler.enqueue_with_prompt(request(), vec![99]).0;
            scheduler.step();
            let stats = scheduler.stats();
            assert_eq!(
                stats.admission_bypasses_total,
                MAX_ADMISSION_BYPASSES as u64
            );
            assert_eq!(stats.queued_requests, 2);
            assert!(scheduler.running_requests().contains(&occupant));
            assert!(!scheduler.running_requests().contains(&blocked));
            assert!(!scheduler.running_requests().contains(&held_back));
            black_box(stats)
        })
    });
}

fn saturated_queue_rejection(c: &mut Criterion) {
    const QUEUE_LIMIT: usize = 256;
    c.bench_function(
        "scheduler/reject_64_from_saturated_256_request_queue",
        |b| {
            b.iter_batched(
                || {
                    let mut scheduler = scheduler(QUEUE_LIMIT);
                    for token in 0..QUEUE_LIMIT {
                        scheduler
                            .try_enqueue_with_prompt_and_stops(
                                request(),
                                vec![token as u32],
                                Vec::new(),
                            )
                            .unwrap();
                    }
                    scheduler
                },
                |mut scheduler| {
                    for token in 0..64 {
                        black_box(
                            scheduler
                                .try_enqueue_with_prompt_and_stops(
                                    request(),
                                    vec![token],
                                    Vec::new(),
                                )
                                .unwrap_err(),
                        );
                    }
                    let stats = scheduler.stats();
                    assert_eq!(stats.queued_requests, QUEUE_LIMIT);
                    assert_eq!(stats.rejected_requests_total, 64);
                    black_box(stats)
                },
                BatchSize::SmallInput,
            )
        },
    );
}

criterion_group!(benches, mixed_prompt_bypass, saturated_queue_rejection);
criterion_main!(benches);
