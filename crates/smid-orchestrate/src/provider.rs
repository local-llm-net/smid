//! Provider trait — vast.ai today, anything S3-ish tomorrow.
//!
//! Kept deliberately narrow so the orchestrator test suite can use the
//! `StubProvider` in-process without networking, and so the real
//! `VastAiProvider` (in `smid-dispatcher`) can drop in via composition
//! when the vast.ai API surface is ready.

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Request to provision an instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvisionRequest {
    /// GPU SKU label, e.g. `h100-sxm-80gb`.
    pub gpu_sku: String,
    /// Container image to run.
    pub image: String,
    /// Maximum dollars/hour we're willing to pay. Provider rejects offers above this.
    pub max_dollars_per_hour: f64,
    /// Allow on-demand fallback if no spot offer matches.
    pub allow_on_demand: bool,
    /// Volume id to attach (persistent storage). `None` provisions an ephemeral disk.
    pub volume_id: Option<String>,
}

/// Provisioned instance handle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvisionedInstance {
    /// vast.ai instance id.
    pub instance_id: String,
    /// Provider marketplace offer/contract id, when exposed by the provider.
    #[serde(default)]
    pub provider_offer_id: Option<String>,
    /// Negotiated dollars/hour.
    pub dollars_per_hour: f64,
    /// SSH host the orchestrator can reach the instance on.
    pub ssh_host: String,
    /// SSH port.
    pub ssh_port: u16,
    /// When the instance was started.
    pub started_at: DateTime<Utc>,
    /// Whether this is a spot instance (preemptible).
    pub is_spot: bool,
    /// Attached volume id, if any.
    pub volume_id: Option<String>,
}

/// Provider trait. All methods are `async`.
pub trait Provider: Send + Sync {
    /// Provision an instance matching `request`. Returns an error if no
    /// offer matches within a reasonable wait.
    fn provision(
        &self,
        request: ProvisionRequest,
    ) -> impl std::future::Future<Output = Result<ProvisionedInstance>> + Send;

    /// Terminate an instance. **Never** deletes the volume.
    fn terminate_instance(
        &self,
        instance_id: &str,
    ) -> impl std::future::Future<Output = Result<()>> + Send;

    /// Has the provider marked this instance as preempted?
    fn check_preempted(
        &self,
        instance_id: &str,
    ) -> impl std::future::Future<Output = Result<bool>> + Send;
}

pub mod stub {
    //! In-process provider stub for orchestrator tests.

    use super::*;
    use std::sync::Mutex;

    /// A scripted provider: each `provision` call returns the next
    /// pre-seeded instance; `terminate_instance` records calls.
    #[derive(Debug, Default)]
    pub struct StubProvider {
        inner: Mutex<Inner>,
    }

    #[derive(Debug, Default)]
    struct Inner {
        next_id: u64,
        terminated: Vec<String>,
        preempted: Vec<String>,
        force_provision_error: Option<String>,
    }

    impl StubProvider {
        /// Construct an empty stub.
        pub fn new() -> Self {
            Self::default()
        }

        /// Pre-seed a preemption so the orchestrator's recovery path can be tested.
        pub fn mark_preempted(&self, instance_id: &str) {
            self.inner
                .lock()
                .unwrap()
                .preempted
                .push(instance_id.to_string());
        }

        /// All instance ids passed to `terminate_instance` in order.
        pub fn terminated(&self) -> Vec<String> {
            self.inner.lock().unwrap().terminated.clone()
        }

        /// Force `provision` to return an error (e.g. for ceiling tests).
        pub fn fail_provision_with(&self, msg: impl Into<String>) {
            self.inner.lock().unwrap().force_provision_error = Some(msg.into());
        }
    }

    impl Provider for StubProvider {
        async fn provision(&self, request: ProvisionRequest) -> Result<ProvisionedInstance> {
            let mut inner = self.inner.lock().unwrap();
            if let Some(msg) = inner.force_provision_error.take() {
                anyhow::bail!(msg);
            }
            inner.next_id += 1;
            let id = format!("stub-{}", inner.next_id);
            Ok(ProvisionedInstance {
                instance_id: id,
                provider_offer_id: None,
                dollars_per_hour: request.max_dollars_per_hour,
                ssh_host: "127.0.0.1".into(),
                ssh_port: 22,
                started_at: Utc::now(),
                is_spot: !request.allow_on_demand,
                volume_id: request.volume_id,
            })
        }

        async fn terminate_instance(&self, instance_id: &str) -> Result<()> {
            self.inner
                .lock()
                .unwrap()
                .terminated
                .push(instance_id.to_string());
            Ok(())
        }

        async fn check_preempted(&self, instance_id: &str) -> Result<bool> {
            Ok(self
                .inner
                .lock()
                .unwrap()
                .preempted
                .iter()
                .any(|i| i == instance_id))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[tokio::test]
        async fn provision_returns_unique_ids() {
            let p = StubProvider::new();
            let req = ProvisionRequest {
                gpu_sku: "h100".into(),
                image: "smid/runtime:latest".into(),
                max_dollars_per_hour: 2.0,
                allow_on_demand: false,
                volume_id: None,
            };
            let a = p.provision(req.clone()).await.unwrap();
            let b = p.provision(req).await.unwrap();
            assert_ne!(a.instance_id, b.instance_id);
        }

        #[tokio::test]
        async fn terminate_records_call() {
            let p = StubProvider::new();
            p.terminate_instance("foo").await.unwrap();
            assert_eq!(p.terminated(), vec!["foo".to_string()]);
        }

        #[tokio::test]
        async fn preempted_query_returns_true_after_mark() {
            let p = StubProvider::new();
            assert!(!p.check_preempted("x").await.unwrap());
            p.mark_preempted("x");
            assert!(p.check_preempted("x").await.unwrap());
        }
    }
}
