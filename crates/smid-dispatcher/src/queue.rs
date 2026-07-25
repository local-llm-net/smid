//! sled-backed job queue.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// A test or benchmark job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    /// Stable caller-supplied job identifier.
    pub id: String,
    /// Source commit to evaluate.
    pub sha: String,
    /// Compilation or execution target.
    pub target: String,
    /// Test set to run.
    pub test_set: String,
}

/// Job queue backed by sled.
pub struct JobQueue {
    tree: sled::Tree,
    next_id: std::sync::atomic::AtomicU64,
}

impl JobQueue {
    /// Create or open the job queue tree within a sled db.
    pub fn new(db: &sled::Db) -> Result<Self> {
        let tree = db
            .open_tree("job_queue")
            .context("failed to open job_queue tree")?;
        // Recover next_id from the highest existing key.
        let max_id = tree
            .iter()
            .keys()
            .filter_map(|r| r.ok())
            .filter_map(|k| {
                std::str::from_utf8(&k)
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
            })
            .max()
            .unwrap_or(0);
        Ok(Self {
            tree,
            next_id: std::sync::atomic::AtomicU64::new(max_id + 1),
        })
    }

    /// Enqueue a job. Returns the assigned numeric id.
    pub fn enqueue(&self, job: Job) -> Result<u64> {
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let key = id.to_string();
        let val = serde_json::to_vec(&job).context("failed to serialize job")?;
        self.tree
            .insert(key.as_bytes(), val)
            .context("failed to insert job into queue")?;
        Ok(id)
    }

    /// Dequeue the next job (lowest id). Returns None if queue is empty.
    pub fn dequeue(&self) -> Result<Option<(u64, Job)>> {
        let first = self.tree.iter().next();
        match first {
            Some(Ok((key, val))) => {
                let id = std::str::from_utf8(&key)
                    .context("invalid key encoding")?
                    .parse::<u64>()
                    .context("invalid key")?;
                let job: Job = serde_json::from_slice(&val).context("failed to deserialize job")?;
                self.tree
                    .remove(&key)
                    .context("failed to remove dequeued job")?;
                Ok(Some((id, job)))
            }
            Some(Err(e)) => Err(anyhow::anyhow!("sled iteration error: {}", e)),
            None => Ok(None),
        }
    }

    /// Return the number of jobs currently in the queue.
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Check if the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Peek at the next job without removing it.
    pub fn peek(&self) -> Result<Option<(u64, Job)>> {
        let first = self.tree.iter().next();
        match first {
            Some(Ok((key, val))) => {
                let id = std::str::from_utf8(&key)
                    .context("invalid key encoding")?
                    .parse::<u64>()
                    .context("invalid key")?;
                let job: Job = serde_json::from_slice(&val).context("failed to deserialize job")?;
                Ok(Some((id, job)))
            }
            Some(Err(e)) => Err(anyhow::anyhow!("sled iteration error: {}", e)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db() -> (sled::Db, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = sled::open(dir.path()).unwrap();
        (db, dir)
    }

    #[test]
    fn enqueue_dequeue_single() {
        let (db, _dir) = temp_db();
        let q = JobQueue::new(&db).unwrap();
        assert!(q.is_empty());

        let job = Job {
            id: "test-1".into(),
            sha: "abc123".into(),
            target: "h100".into(),
            test_set: "mmlu".into(),
        };
        let id = q.enqueue(job.clone()).unwrap();
        assert_eq!(q.len(), 1);

        let dequeued = q.dequeue().unwrap().unwrap();
        assert_eq!(dequeued.0, id);
        assert_eq!(dequeued.1.id, "test-1");
        assert_eq!(dequeued.1.sha, "abc123");
        assert!(q.is_empty());
    }

    #[test]
    fn dequeue_empty_returns_none() {
        let (db, _dir) = temp_db();
        let q = JobQueue::new(&db).unwrap();
        assert!(q.dequeue().unwrap().is_none());
    }

    #[test]
    fn fifo_order() {
        let (db, _dir) = temp_db();
        let q = JobQueue::new(&db).unwrap();

        for i in 0..5 {
            q.enqueue(Job {
                id: format!("job-{}", i),
                sha: format!("sha{}", i),
                target: "h100".into(),
                test_set: "mmlu".into(),
            })
            .unwrap();
        }
        assert_eq!(q.len(), 5);

        for i in 0..5 {
            let (_, job) = q.dequeue().unwrap().unwrap();
            assert_eq!(job.id, format!("job-{}", i));
        }
        assert!(q.is_empty());
    }

    #[test]
    fn peek_does_not_remove() {
        let (db, _dir) = temp_db();
        let q = JobQueue::new(&db).unwrap();

        q.enqueue(Job {
            id: "peek-me".into(),
            sha: "abc".into(),
            target: "h100".into(),
            test_set: "mmlu".into(),
        })
        .unwrap();
        assert_eq!(q.len(), 1);

        let peeked = q.peek().unwrap().unwrap();
        assert_eq!(peeked.1.id, "peek-me");
        assert_eq!(q.len(), 1); // still there

        // Dequeue still works.
        assert!(q.dequeue().unwrap().is_some());
        assert!(q.is_empty());
    }
}
