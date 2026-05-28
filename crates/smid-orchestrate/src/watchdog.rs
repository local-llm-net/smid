//! Idle-timeout watchdog.
//!
//! The benchmark loop calls `tick` after each unit of useful work. If
//! `idle_for` exceeds the configured threshold, the orchestrator
//! terminates the instance — we are paying for idle GPU minutes
//! otherwise.

use std::time::{Duration, Instant};

/// Watchdog state.
#[derive(Debug, Clone)]
pub struct IdleWatchdog {
    timeout: Duration,
    last_activity: Instant,
}

impl IdleWatchdog {
    /// Construct with the given idle timeout.
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            last_activity: Instant::now(),
        }
    }

    /// Reset the idle clock — call after every useful unit of work.
    pub fn tick(&mut self) {
        self.last_activity = Instant::now();
    }

    /// Has the idle threshold been exceeded?
    pub fn is_idle_too_long(&self) -> bool {
        self.last_activity.elapsed() >= self.timeout
    }

    /// How long since the last activity.
    pub fn idle_for(&self) -> Duration {
        self.last_activity.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::sleep;

    #[test]
    fn freshly_created_is_not_idle() {
        let w = IdleWatchdog::new(Duration::from_secs(60));
        assert!(!w.is_idle_too_long());
    }

    #[test]
    fn after_threshold_is_idle() {
        let mut w = IdleWatchdog::new(Duration::from_millis(10));
        sleep(Duration::from_millis(25));
        assert!(w.is_idle_too_long());
        w.tick();
        assert!(!w.is_idle_too_long());
    }
}
