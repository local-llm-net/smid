//! sled-backed job queue.

use anyhow::Result;

/// A test or benchmark job.
pub struct Job {
    pub id: String,
    pub sha: String,
    pub target: String,
    pub test_set: String,
}

/// Job queue backed by sled.
pub struct JobQueue {
    // TODO: sled tree for enqueued jobs.
}

impl JobQueue {
    /// Create a new queue.
    pub fn new(_db: &sled::Db) -> Result<Self> {
        Ok(Self {})
    }

    /// Enqueue a job.
    pub fn enqueue(&self, _job: Job) -> Result<()> {
        todo!("enqueue")
    }

    /// Dequeue the next job.
    pub fn dequeue(&self) -> Result<Option<Job>> {
        todo!("dequeue")
    }
}
