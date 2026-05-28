//! Latitude.sh bare-metal provider for CI lanes.
//!
//! Phase 3: provisions hourly bare-metal instances for CPU benchmarks
//! that need `.metal` SKUs (e.g. Granite Rapids c8i.metal).

use anyhow::Result;

use crate::provider::{BoxHandle, Offer, OfferFilter, ProvisionParams, Provider};

/// Latitude.sh provider.
pub struct LatitudeProvider {
    /// API token (from env).
    _token: String,
}

impl LatitudeProvider {
    /// Create a new Latitude.sh provider.
    ///
    /// Reads `LATITUDE_API_TOKEN` from the environment.
    pub fn new() -> Result<Self> {
        let token = std::env::var("LATITUDE_API_TOKEN")
            .unwrap_or_else(|_| "dev-token".into());
        Ok(Self {
            _token: token,
        })
    }
}

impl Provider for LatitudeProvider {
    async fn list_offers(
        &self,
        filter: &OfferFilter,
    ) -> Result<Vec<Offer>> {
        let mut out = Vec::new();

        // Phase 3: static offer list for supported bare-metal SKUs.
        let static_offers = vec![
            Offer {
                id: "lat-c8i-metal".into(),
                sku: "c8i.metal-24xl".into(),
                price_per_hour: 2.50,
            },
            Offer {
                id: "lat-c8i-metal-48xl".into(),
                sku: "c8i.metal-48xl".into(),
                price_per_hour: 5.00,
            },
            Offer {
                id: "lat-turin-metal".into(),
                sku: "turin.metal-96xl".into(),
                price_per_hour: 4.00,
            },
            Offer {
                id: "lat-genoa-metal".into(),
                sku: "genoa.metal-96xl".into(),
                price_per_hour: 3.50,
            },
        ];

        for offer in static_offers {
            if let Some(ref sku) = filter.sku {
                if &offer.sku != sku {
                    continue;
                }
            }
            if let Some(max_price) = filter.max_price_per_hour {
                if offer.price_per_hour > max_price {
                    continue;
                }
            }
            out.push(offer);
        }

        Ok(out)
    }

    async fn provision(
        &self,
        offer: &Offer,
        params: &ProvisionParams,
    ) -> Result<BoxHandle> {
        tracing::info!(
            "provisioning Latitude.sh instance: {} ({})",
            offer.id,
            offer.sku
        );
        tracing::info!(
            "image={}, disk={}GB",
            params.image,
            params.disk_gb
        );

        // Phase 3: scaffold — real provisioning uses Latitude.sh API.
        Ok(BoxHandle {
            id: format!("latitude-{}-{}", offer.id, uuid::Uuid::new_v4()),
        })
    }

    async fn terminate(&self, handle: &BoxHandle) -> Result<()> {
        tracing::info!("terminating Latitude.sh instance: {}", handle.id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn list_offers_filtered_by_sku() {
        let provider = LatitudeProvider::new().unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: Some("c8i.metal-24xl".into()),
                max_price_per_hour: None,
            })
            .await
            .unwrap();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].sku, "c8i.metal-24xl");
    }

    #[tokio::test]
    async fn list_offers_filtered_by_price() {
        let provider = LatitudeProvider::new().unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: None,
                max_price_per_hour: Some(3.00),
            })
            .await
            .unwrap();
        assert!(
            offers.iter().all(|o| o.price_per_hour <= 3.00),
            "all offers should be <= $3.00/hr"
        );
    }

    #[tokio::test]
    async fn provision_and_terminate_scaffold() {
        let provider = LatitudeProvider::new().unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: Some("c8i.metal-24xl".into()),
                max_price_per_hour: None,
            })
            .await
            .unwrap();
        let handle = provider
            .provision(
                &offers[0],
                &ProvisionParams {
                    image: "ubuntu:22.04".into(),
                    onstart: "echo hello".into(),
                    disk_gb: 200,
                },
            )
            .await
            .unwrap();
        assert!(handle.id.starts_with("latitude-"));
        provider.terminate(&handle).await.unwrap();
    }
}
