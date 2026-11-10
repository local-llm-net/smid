//! Cost-ceiling state machine.
//!
//! The orchestrator polls a `SpendTracker` while a job runs. The tracker
//! records dollars-per-hour and elapsed-seconds, and returns a
//! `CeilingDecision` that the orchestrator uses to decide whether to keep
//! going, abort the job, or abort the whole session.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

/// Top-level dollar ceilings configured per campaign.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostCeilings {
    /// Maximum spend per individual job.
    pub per_job_usd: f64,
    /// Maximum cumulative spend across all jobs in a session.
    pub per_session_usd: f64,
}

impl Default for CostCeilings {
    fn default() -> Self {
        Self {
            per_job_usd: 1.0,
            per_session_usd: 20.0,
        }
    }
}

/// Decision returned by `SpendTracker::check`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CeilingDecision {
    /// Keep running; nothing tripped.
    Continue,
    /// Per-job ceiling tripped — abort this job, then move on.
    AbortJob,
    /// Per-session ceiling tripped — terminate everything in flight.
    AbortSession,
}

/// Accumulates spend across one session.
///
/// `start_job` resets the per-job clock; `complete_job` rolls the spend
/// into the session total. Between those, the orchestrator should call
/// `check` periodically (e.g. every heartbeat tick) with the current
/// dollars-per-hour from the provider.
#[derive(Debug, Clone)]
pub struct SpendTracker {
    ceilings: CostCeilings,
    session_spend_usd: f64,
    job: Option<JobState>,
}

#[derive(Debug, Clone, Copy)]
struct JobState {
    started_at: DateTime<Utc>,
    rate_usd_per_hour: f64,
}

impl SpendTracker {
    /// Empty tracker.
    pub fn new(ceilings: CostCeilings) -> Self {
        Self {
            ceilings,
            session_spend_usd: 0.0,
            job: None,
        }
    }

    /// Reset the per-job clock. Idempotent — calling twice without a
    /// `complete_job` resets the start timestamp to `now`.
    pub fn start_job(&mut self, rate_usd_per_hour: f64, now: DateTime<Utc>) {
        self.job = Some(JobState {
            started_at: now,
            rate_usd_per_hour,
        });
    }

    /// Current per-job estimated spend.
    pub fn job_spend_estimate(&self, now: DateTime<Utc>) -> f64 {
        match self.job {
            Some(j) => {
                let elapsed_h = (now - j.started_at).num_milliseconds() as f64 / 3_600_000.0;
                (elapsed_h * j.rate_usd_per_hour).max(0.0)
            }
            None => 0.0,
        }
    }

    /// Cumulative session spend including the current job's estimate.
    pub fn session_spend_estimate(&self, now: DateTime<Utc>) -> f64 {
        self.session_spend_usd + self.job_spend_estimate(now)
    }

    /// Test whether either ceiling has tripped.
    pub fn check(&self, now: DateTime<Utc>) -> CeilingDecision {
        if self.session_spend_estimate(now) >= self.ceilings.per_session_usd {
            return CeilingDecision::AbortSession;
        }
        if self.job_spend_estimate(now) >= self.ceilings.per_job_usd {
            return CeilingDecision::AbortJob;
        }
        CeilingDecision::Continue
    }

    /// Remaining wall time at the current hourly rate before either the
    /// concrete job ceiling or the remaining session ceiling is exhausted.
    /// `None` means no paid job is active or its negotiated rate is zero.
    ///
    /// The orchestrator uses this as an active cancellation deadline. Cost
    /// ceilings therefore bound real provider time instead of merely being
    /// reported after an over-budget runner eventually returns.
    pub fn remaining_budget_duration(
        &self,
        now: DateTime<Utc>,
        job_ceiling_usd: f64,
    ) -> Option<std::time::Duration> {
        let job = self.job?;
        if job.rate_usd_per_hour <= 0.0 {
            return None;
        }
        let job_spend = self.job_spend_estimate(now);
        let session_spend = self.session_spend_estimate(now);
        let job_remaining = (job_ceiling_usd.min(self.ceilings.per_job_usd) - job_spend).max(0.0);
        let session_remaining = (self.ceilings.per_session_usd - session_spend).max(0.0);
        let remaining_usd = job_remaining.min(session_remaining);
        Some(std::time::Duration::from_secs_f64(
            remaining_usd / job.rate_usd_per_hour * 3600.0,
        ))
    }

    /// Move the in-flight job spend into the session total.
    ///
    /// If the actual final spend is known (from provider invoices), pass
    /// it as `actual_usd`; otherwise the rate-based estimate is used.
    pub fn complete_job(&mut self, actual_usd: Option<f64>, now: DateTime<Utc>) -> f64 {
        let spent = actual_usd.unwrap_or_else(|| self.job_spend_estimate(now));
        self.session_spend_usd += spent;
        self.job = None;
        spent
    }

    /// Convenience: how long has the current job been running?
    pub fn job_elapsed(&self, now: DateTime<Utc>) -> Duration {
        match self.job {
            Some(j) => now - j.started_at,
            None => Duration::zero(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: i64) -> DateTime<Utc> {
        DateTime::<Utc>::from_timestamp(secs, 0).unwrap()
    }

    #[test]
    fn continue_when_under_ceilings() {
        let mut t = SpendTracker::new(CostCeilings::default());
        t.start_job(3.0, at(0));
        // 60 s at $3/h = $0.05
        assert_eq!(t.check(at(60)), CeilingDecision::Continue);
    }

    #[test]
    fn abort_job_when_per_job_tripped() {
        let mut t = SpendTracker::new(CostCeilings {
            per_job_usd: 0.1,
            per_session_usd: 100.0,
        });
        t.start_job(3.0, at(0));
        // 5 min at $3/h = $0.25 → exceeds $0.10
        assert_eq!(t.check(at(300)), CeilingDecision::AbortJob);
    }

    #[test]
    fn abort_session_when_per_session_tripped() {
        let mut t = SpendTracker::new(CostCeilings {
            per_job_usd: 100.0,
            per_session_usd: 0.05,
        });
        t.start_job(3.0, at(0));
        // 120 s at $3/h = $0.10 → trips session ceiling
        assert_eq!(t.check(at(120)), CeilingDecision::AbortSession);
    }

    #[test]
    fn complete_job_rolls_into_session() {
        let mut t = SpendTracker::new(CostCeilings::default());
        t.start_job(3.0, at(0));
        let spent = t.complete_job(None, at(60));
        assert!((spent - 0.05).abs() < 1e-6, "spent={spent}");
        assert!((t.session_spend_estimate(at(60)) - 0.05).abs() < 1e-6);
    }

    #[test]
    fn explicit_actual_overrides_estimate() {
        let mut t = SpendTracker::new(CostCeilings::default());
        t.start_job(3.0, at(0));
        let spent = t.complete_job(Some(0.42), at(60));
        assert_eq!(spent, 0.42);
    }

    #[test]
    fn remaining_budget_duration_uses_tightest_job_or_session_guard() {
        let mut tracker = SpendTracker::new(CostCeilings {
            per_job_usd: 1.0,
            per_session_usd: 0.5,
        });
        tracker.start_job(2.0, at(0));
        assert_eq!(
            tracker.remaining_budget_duration(at(0), 0.25),
            Some(std::time::Duration::from_secs(450))
        );
        assert_eq!(
            tracker.remaining_budget_duration(at(360), 0.25),
            Some(std::time::Duration::from_secs(90))
        );
    }

    #[test]
    fn zero_rate_has_no_cost_deadline() {
        let mut tracker = SpendTracker::new(CostCeilings::default());
        tracker.start_job(0.0, at(0));
        assert_eq!(tracker.remaining_budget_duration(at(0), 0.1), None);
    }
}
