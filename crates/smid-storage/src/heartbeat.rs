//! Instance heartbeats: tells the orphan detector which vast.ai
//! instances are legitimately alive vs leaked from a crashed orchestrator.

use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

use crate::backend::ObjectStore;
use crate::paths;

/// One heartbeat record per live instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceHeartbeat {
    /// vast.ai instance id (string).
    pub instance_id: String,
    /// Run that owns this instance.
    pub run_id: String,
    /// Campaign tag.
    pub campaign: String,
    /// GPU SKU for filtering.
    pub gpu_sku: String,
    /// Cost rate when we provisioned, USD/hour. Used to estimate spend
    /// before telemetry is final.
    pub dollars_per_hour: f64,
    /// When we provisioned the instance.
    pub started_at: DateTime<Utc>,
    /// Last refresh; orphan detector compares this against `now`.
    pub last_seen: DateTime<Utc>,
    /// Hostname of the orchestrator writing the heartbeat — helps when
    /// multiple orchestrators run from different machines.
    pub orchestrator_host: String,
}

impl InstanceHeartbeat {
    /// True if `last_seen` is older than `stale_after`.
    pub fn is_stale(&self, stale_after: Duration, now: DateTime<Utc>) -> bool {
        now.signed_duration_since(self.last_seen) > stale_after
    }
}

/// Heartbeat read/write helper. Tied to a single object-store backend.
pub struct HeartbeatStore<S: ObjectStore> {
    store: S,
}

impl<S: ObjectStore> HeartbeatStore<S> {
    /// Wrap a backend.
    pub fn new(store: S) -> Self {
        Self { store }
    }

    /// Write or refresh the heartbeat record. The orchestrator should
    /// call this every ~30 s while an instance is alive.
    pub async fn refresh(&self, mut hb: InstanceHeartbeat) -> Result<()> {
        hb.last_seen = Utc::now();
        let bytes = serde_json::to_vec(&hb)?;
        self.store
            .put(&paths::heartbeat_key(&hb.instance_id), bytes)
            .await
    }

    /// Drop the heartbeat (after a clean instance teardown).
    pub async fn clear(&self, instance_id: &str) -> Result<()> {
        self.store
            .delete(&paths::heartbeat_key(instance_id))
            .await
    }

    /// Read one heartbeat, or `None` if it does not exist.
    pub async fn get(&self, instance_id: &str) -> Result<Option<InstanceHeartbeat>> {
        match self.store.get(&paths::heartbeat_key(instance_id)).await? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Return every heartbeat currently stored.
    pub async fn list(&self) -> Result<Vec<InstanceHeartbeat>> {
        let keys = self.store.list(paths::HEARTBEAT_PREFIX).await?;
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(bytes) = self.store.get(&key).await? {
                if let Ok(hb) = serde_json::from_slice::<InstanceHeartbeat>(&bytes) {
                    out.push(hb);
                }
            }
        }
        Ok(out)
    }

    /// Heartbeats older than `stale_after`. Candidates for orphan
    /// termination — the orchestrator should ask vast.ai to terminate
    /// those instances and then call `clear` on each.
    pub async fn orphans(&self, stale_after: Duration) -> Result<Vec<InstanceHeartbeat>> {
        let now = Utc::now();
        Ok(self
            .list()
            .await?
            .into_iter()
            .filter(|hb| hb.is_stale(stale_after, now))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::InMemoryObjectStore;

    fn sample(id: &str, last_seen: DateTime<Utc>) -> InstanceHeartbeat {
        InstanceHeartbeat {
            instance_id: id.into(),
            run_id: "r1".into(),
            campaign: "nightly".into(),
            gpu_sku: "h100".into(),
            dollars_per_hour: 2.5,
            started_at: last_seen - Duration::seconds(300),
            last_seen,
            orchestrator_host: "claude-code-1".into(),
        }
    }

    #[tokio::test]
    async fn refresh_updates_last_seen() {
        let hb = HeartbeatStore::new(InMemoryObjectStore::new());
        let before = Utc::now() - Duration::seconds(60);
        hb.refresh(sample("a", before)).await.unwrap();
        let got = hb.get("a").await.unwrap().unwrap();
        // refresh() bumps last_seen to ~now, so it should be newer than `before`.
        assert!(got.last_seen > before);
    }

    #[tokio::test]
    async fn orphans_returns_only_stale() {
        let hb = HeartbeatStore::new(InMemoryObjectStore::new());
        let stale = Utc::now() - Duration::minutes(10);
        let fresh = Utc::now() - Duration::seconds(30);

        // refresh() bumps last_seen to now, so put raw records to keep
        // their `last_seen` exactly where we want.
        let store = InMemoryObjectStore::new();
        let stale_record = sample("stale", stale);
        let fresh_record = sample("fresh", fresh);
        store
            .put(
                &paths::heartbeat_key("stale"),
                serde_json::to_vec(&stale_record).unwrap(),
            )
            .await
            .unwrap();
        store
            .put(
                &paths::heartbeat_key("fresh"),
                serde_json::to_vec(&fresh_record).unwrap(),
            )
            .await
            .unwrap();
        let hb = HeartbeatStore::new(store);

        let orphans = hb.orphans(Duration::minutes(2)).await.unwrap();
        let ids: Vec<String> = orphans.into_iter().map(|h| h.instance_id).collect();
        assert_eq!(ids, vec!["stale".to_string()]);
    }

    #[tokio::test]
    async fn clear_removes_record() {
        let hb = HeartbeatStore::new(InMemoryObjectStore::new());
        hb.refresh(sample("a", Utc::now())).await.unwrap();
        assert!(hb.get("a").await.unwrap().is_some());
        hb.clear("a").await.unwrap();
        assert!(hb.get("a").await.unwrap().is_none());
    }
}
