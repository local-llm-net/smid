//! Always-hot SKU tracker for CI re-evaluation.
//!
//! Phase 3: Certain CPU targets (Granite Rapids, Turin, Graviton) must be
//! continuously re-evaluated because they are the primary deployment targets
//! for the CPU backend. The tracker maintains a priority queue of SKUs that
//! need re-evaluation and provides scheduling hints to the dispatcher.

use std::collections::{BinaryHeap, HashMap, HashSet};

/// A SKU that needs re-evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HotSku {
    /// SKU identifier (e.g. "c8i.metal-24xl").
    pub sku: String,
    /// Provider that supplies this SKU.
    pub provider: String,
    /// Priority (lower = more urgent).
    pub priority: u32,
    /// Minimum interval between re-evaluations (seconds).
    pub min_interval_sec: u64,
    /// Timestamp of last evaluation (unix epoch sec).
    pub last_evaluated_at: u64,
    /// Reason this SKU is hot.
    pub reason: HotReason,
}

impl PartialOrd for HotSku {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HotSku {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // BinaryHeap is a max-heap, so invert priority for min-heap behavior.
        other.priority.cmp(&self.priority)
    }
}

/// Why a SKU is always-hot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotReason {
    /// Primary CPU production target.
    CpuProductionTarget,
    /// New ISA capability (needs burn-in).
    NewIsaCapability,
    /// Cost regression guard.
    CostGuard,
    /// User-defined policy.
    Policy,
}

/// Tracks which SKUs need continuous re-evaluation.
#[derive(Debug, Clone, Default)]
pub struct HotSkuTracker {
    /// Priority queue of hot SKUs.
    heap: BinaryHeap<HotSku>,
    /// Set of SKU strings currently in the heap (for dedup).
    known: HashSet<String>,
    /// Completed evaluation history: sku -> (last_eval, pass_count, fail_count).
    history: HashMap<String, (u64, u32, u32)>,
}

impl HotSkuTracker {
    /// Create a new tracker with the default Phase 3 hot SKU set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a SKU as hot.
    pub fn register(&mut self, sku: HotSku) {
        if self.known.insert(sku.sku.clone()) {
            self.heap.push(sku);
        }
    }

    /// Register the default Phase 3 CPU hot SKUs.
    pub fn register_default_cpu_skus(&mut self) {
        let defaults = vec![
            HotSku {
                sku: "c8i.metal-24xl".into(),
                provider: "latitude".into(),
                priority: 1,
                min_interval_sec: 3600,
                last_evaluated_at: 0,
                reason: HotReason::CpuProductionTarget,
            },
            HotSku {
                sku: "c8i.metal-48xl".into(),
                provider: "latitude".into(),
                priority: 2,
                min_interval_sec: 3600,
                last_evaluated_at: 0,
                reason: HotReason::CpuProductionTarget,
            },
            HotSku {
                sku: "turin.metal-96xl".into(),
                provider: "latitude".into(),
                priority: 3,
                min_interval_sec: 7200,
                last_evaluated_at: 0,
                reason: HotReason::NewIsaCapability,
            },
            HotSku {
                sku: "genoa.metal-96xl".into(),
                provider: "latitude".into(),
                priority: 4,
                min_interval_sec: 7200,
                last_evaluated_at: 0,
                reason: HotReason::CpuProductionTarget,
            },
            HotSku {
                sku: "graviton4.48xl".into(),
                provider: "aws".into(),
                priority: 5,
                min_interval_sec: 7200,
                last_evaluated_at: 0,
                reason: HotReason::NewIsaCapability,
            },
        ];
        for sku in defaults {
            self.register(sku);
        }
    }

    /// Pop the next SKU that needs re-evaluation, if any.
    ///
    /// Only returns a SKU if its `min_interval_sec` has elapsed since
    /// `last_evaluated_at`.
    pub fn next(&mut self, now: u64) -> Option<HotSku> {
        let mut deferred = Vec::new();
        let mut ready = None;
        while let Some(sku) = self.heap.pop() {
            if now.saturating_sub(sku.last_evaluated_at) >= sku.min_interval_sec {
                self.known.remove(&sku.sku);
                ready = Some(sku);
                break;
            }
            deferred.push(sku);
        }
        self.heap.extend(deferred);
        ready
    }

    /// Record that a SKU was evaluated.
    pub fn record_evaluation(&mut self, sku: &str, now: u64, passed: bool) {
        let entry = self.history.entry(sku.into()).or_insert((0, 0, 0));
        entry.0 = now;
        if passed {
            entry.1 += 1;
        } else {
            entry.2 += 1;
        }
    }

    /// Re-queue a SKU after evaluation (bumping its last_evaluated_at).
    pub fn requeue(&mut self, mut sku: HotSku, now: u64) {
        sku.last_evaluated_at = now;
        self.register(sku);
    }

    /// Check if a SKU is currently tracked as hot.
    pub fn is_hot(&self, sku: &str) -> bool {
        self.known.contains(sku)
    }

    /// Number of hot SKUs waiting.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Return whether no SKUs are currently waiting.
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Get evaluation history for a SKU.
    pub fn history(&self, sku: &str) -> Option<(u64, u32, u32)> {
        self.history.get(sku).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_registers_and_pops() {
        let mut tracker = HotSkuTracker::new();
        tracker.register(HotSku {
            sku: "c8i.metal-24xl".into(),
            provider: "latitude".into(),
            priority: 1,
            min_interval_sec: 60,
            last_evaluated_at: 0,
            reason: HotReason::CpuProductionTarget,
        });

        // Not ready at t=0 because interval hasn't passed... wait, 0 - 0 = 0, which is >= 60? No, 0 >= 60 is false.
        assert!(tracker.next(0).is_none());

        // Ready at t=60.
        let sku = tracker.next(60).unwrap();
        assert_eq!(sku.sku, "c8i.metal-24xl");
    }

    #[test]
    fn not_due_high_priority_sku_does_not_starve_ready_work() {
        let mut tracker = HotSkuTracker::new();
        tracker.register(HotSku {
            sku: "high-priority".into(),
            provider: "test".into(),
            priority: 1,
            min_interval_sec: 100,
            last_evaluated_at: 50,
            reason: HotReason::CpuProductionTarget,
        });
        tracker.register(HotSku {
            sku: "ready".into(),
            provider: "test".into(),
            priority: 2,
            min_interval_sec: 10,
            last_evaluated_at: 0,
            reason: HotReason::NewIsaCapability,
        });

        let sku = tracker.next(60).expect("ready work should be returned");
        assert_eq!(sku.sku, "ready");
        assert!(tracker.is_hot("high-priority"));
    }

    #[test]
    fn default_cpu_skus_pop_in_priority_order() {
        let mut tracker = HotSkuTracker::new();
        tracker.register_default_cpu_skus();
        assert_eq!(tracker.len(), 5);

        // All are ready at t=999999 because interval has passed.
        let sku = tracker.next(999_999).unwrap();
        assert_eq!(sku.sku, "c8i.metal-24xl");
        assert_eq!(sku.priority, 1);
    }

    #[test]
    fn record_evaluation_and_requeue() {
        let mut tracker = HotSkuTracker::new();
        tracker.register(HotSku {
            sku: "reevaluate".into(),
            provider: "test".into(),
            priority: 1,
            min_interval_sec: 3600,
            last_evaluated_at: 0,
            reason: HotReason::CpuProductionTarget,
        });

        let sku = tracker.next(999_999).unwrap();
        tracker.record_evaluation(&sku.sku, 1_000_000, true);
        tracker.requeue(sku, 1_000_000);

        // Requeued SKU should not be ready immediately.
        assert!(tracker.next(1_000_001).is_none());
        // Ready after interval.
        assert!(tracker.next(1_000_000 + 3601).is_some());
    }

    #[test]
    fn dedups_same_sku() {
        let mut tracker = HotSkuTracker::new();
        tracker.register(HotSku {
            sku: "dup".into(),
            provider: "p".into(),
            priority: 1,
            min_interval_sec: 0,
            last_evaluated_at: 0,
            reason: HotReason::Policy,
        });
        tracker.register(HotSku {
            sku: "dup".into(),
            provider: "p".into(),
            priority: 2,
            min_interval_sec: 0,
            last_evaluated_at: 0,
            reason: HotReason::Policy,
        });
        assert_eq!(tracker.len(), 1);
    }
}
