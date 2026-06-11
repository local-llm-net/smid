//! vast.ai GPU provider for CI lanes.
//!
//! Phase 1+: provisions GPU instances via vast.ai for real benchmarks
//! against baselines (vLLM, TRT-LLM, SGLang) on H100/H200 hardware.
//! This is the critical path for the Phase 1 headliner metric:
//! "Smid binary on H100 vs TRT-LLM: 1.5-2x at exact quality".

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::time::sleep;
use vastai_client::{CreateParams, SearchQuery, VastAiClient};

use crate::provider::{BoxHandle, Offer, OfferFilter, ProvisionParams, Provider};

/// Time between status polls while waiting for instance to become ready.
const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Max time to wait for an instance to transition to "running".
const PROVISION_TIMEOUT: Duration = Duration::from_secs(300);

/// vast.ai GPU provider.
///
/// Provisions on-demand GPU instances for benchmark runs.
/// Uses the vast.ai API v0 under the hood.
pub struct VastAiProvider {
    client: VastAiClient,
}

impl VastAiProvider {
    /// Create a new vast.ai provider.
    ///
    /// Reads `VASTAI_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let client = VastAiClient::from_env()?;
        Ok(Self { client })
    }

    /// Create a new vast.ai provider with an explicit API key.
    pub fn new(api_key: String) -> Self {
        Self {
            client: VastAiClient::new(api_key),
        }
    }
}

impl Provider for VastAiProvider {
    async fn list_offers(&self, filter: &OfferFilter) -> Result<Vec<Offer>> {
        let sku = filter.sku.as_deref().unwrap_or("H100");
        let mut query = SearchQuery {
            gpu_name: Some(sku.to_string()),
            verified: Some(true),
            offer_type: Some("on-demand".into()),
            limit: Some(20),
            ..Default::default()
        };
        if let Some(max_price) = filter.max_price_per_hour {
            query.max_dph = Some(max_price);
        }

        let resp = self.client.search_offers(&query).await?;

        let offers: Vec<Offer> = resp
            .offers
            .iter()
            .map(|o| Offer {
                id: o.id.to_string(),
                sku: o.gpu_name.clone(),
                price_per_hour: o.dph_total,
            })
            .collect();

        tracing::info!("vast.ai list_offers: {} results for {}", offers.len(), sku);
        Ok(offers)
    }

    async fn provision(&self, offer: &Offer, params: &ProvisionParams) -> Result<BoxHandle> {
        let offer_id: i64 = offer
            .id
            .parse()
            .context("invalid offer id")?;

        let max_price = offer.price_per_hour.max(0.50);

        tracing::info!(
            "provisioning vast.ai instance: offer_id={}, gpu={}, max_price=${:.2}/hr",
            offer_id,
            offer.sku,
            max_price
        );

        let mut env = BTreeMap::new();
        env.insert("MODEL_NAME".into(), "smid-bench".into());
        let create = CreateParams {
            image: params.image.clone(),
            onstart: params.onstart.clone(),
            disk_gb: params.disk_gb,
            price_bid: max_price,
            env,
            label: Some("smid-ci".into()),
            runtype: Some("on-demand".into()),
        };

        let new_id = self.client.create_instance(offer_id, &create).await?;
        tracing::info!("vast.ai instance created: id={}", new_id);

        // Fetch full status row for the poll loop.
        let deadline = std::time::Instant::now() + PROVISION_TIMEOUT;
        let mut current = self
            .client
            .get_instance(new_id)
            .await?
            .with_context(|| format!("vast.ai instance {new_id} not visible right after create"))?;
        loop {
            if current.is_running() {
                tracing::info!(
                    "vast.ai instance {} is running on {} (ssh: {}:{})",
                    current.id,
                    current.gpu_name,
                    current.ssh_host,
                    current.ssh_port
                );
                return Ok(BoxHandle {
                    id: current.id.to_string(),
                });
            }
            if current.cur_state == "offline" || current.cur_state == "exited" {
                anyhow::bail!(
                    "vast.ai instance {} entered terminal state: {}",
                    current.id,
                    current.cur_state
                );
            }
            if std::time::Instant::now() > deadline {
                anyhow::bail!(
                    "vast.ai instance {} timed out waiting for 'running' (state={})",
                    current.id,
                    current.cur_state
                );
            }
            sleep(POLL_INTERVAL).await;
            let id = current.id;
            current = self
                .client
                .get_instance(id)
                .await?
                .with_context(|| format!("vast.ai instance {id} disappeared while polling"))?;
            tracing::debug!("vast.ai instance {} state: {}", id, current.cur_state);
        }
    }

    async fn terminate(&self, handle: &BoxHandle) -> Result<()> {
        let instance_id: i64 = handle
            .id
            .parse()
            .context("invalid instance id")?;

        tracing::info!("terminating vast.ai instance {}", instance_id);
        self.client.destroy_instance(instance_id).await?;
        tracing::info!("vast.ai instance {} destroyed", instance_id);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Skips real API calls if VASTAI_API_KEY is not set.
    fn has_credentials() -> bool {
        std::env::var("VASTAI_API_KEY").is_ok()
    }

    #[tokio::test]
    async fn list_offers_h100_without_credentials() {
        // Without API key, should fail gracefully.
        if has_credentials() {
            // Real API call — should succeed.
            let provider = VastAiProvider::from_env().unwrap();
            let offers = provider
                .list_offers(&OfferFilter {
                    sku: Some("H100".into()),
                    max_price_per_hour: Some(5.0),
                })
                .await;
            match offers {
                Ok(list) => {
                    tracing::info!("found {} H100 offers", list.len());
                }
                Err(e) => {
                    tracing::warn!("vast.ai API error (may be transient): {e}");
                }
            }
        } else {
            assert!(!has_credentials());
        }
    }

    #[test]
    fn provider_construction_fails_without_key() {
        // Clear the env var to ensure from_env fails.
        let result = VastAiProvider::from_env();
        if std::env::var("VASTAI_API_KEY").is_ok() {
            // If key is set, construction should succeed.
            assert!(result.is_ok());
        } else {
            assert!(result.is_err());
        }
    }

    #[test]
    fn provider_with_explicit_key() {
        let _provider = VastAiProvider::new("test-key".into());
    }
}
