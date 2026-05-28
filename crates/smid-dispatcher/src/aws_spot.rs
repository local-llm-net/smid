//! AWS spot instance provider for CI lanes.
//!
//! Phase 3: provisions AWS EC2 spot instances for CPU and GPU benchmarking.
//! Uses the AWS SDK for Rust (already in workspace dependencies).

use anyhow::Result;

use crate::provider::{BoxHandle, Offer, OfferFilter, ProvisionParams, Provider};

/// AWS spot provider.
pub struct AwsSpotProvider {
    /// AWS region (e.g. "us-east-1").
    pub region: String,
    /// EC2 client.
    client: aws_sdk_ec2::Client,
}

impl AwsSpotProvider {
    /// Create a new AWS spot provider.
    pub async fn new(region: &str) -> Result<Self> {
        let config = aws_config::from_env()
            .region(aws_sdk_ec2::config::Region::new(region.to_string()))
            .load()
            .await;
        let client = aws_sdk_ec2::Client::new(&config);
        Ok(Self {
            region: region.into(),
            client,
        })
    }
}

impl Provider for AwsSpotProvider {
    async fn list_offers(
        &self,
        filter: &OfferFilter,
    ) -> Result<Vec<Offer>> {
        let mut out = Vec::new();

        // Phase 3: static offer list for supported SKUs.
        // In production, query EC2 DescribeSpotPriceHistory.
        let static_offers = vec![
            Offer {
                id: "aws-c8i-large".into(),
                sku: "c8i.large".into(),
                price_per_hour: 0.05,
            },
            Offer {
                id: "aws-c8i-xlarge".into(),
                sku: "c8i.xlarge".into(),
                price_per_hour: 0.10,
            },
            Offer {
                id: "aws-c8i-2xlarge".into(),
                sku: "c8i.2xlarge".into(),
                price_per_hour: 0.20,
            },
            Offer {
                id: "aws-c7i-large".into(),
                sku: "c7i.large".into(),
                price_per_hour: 0.04,
            },
            Offer {
                id: "aws-g6e-xlarge".into(),
                sku: "g6e.xlarge".into(),
                price_per_hour: 0.80,
            },
            Offer {
                id: "aws-g6e-2xlarge".into(),
                sku: "g6e.2xlarge".into(),
                price_per_hour: 1.60,
            },
            // Phase 3: L40S GPU CI grid (g6e uses L40S).
            Offer {
                id: "aws-l40s-xlarge".into(),
                sku: "l40s.xlarge".into(),
                price_per_hour: 0.80,
            },
            Offer {
                id: "aws-l40s-2xlarge".into(),
                sku: "l40s.2xlarge".into(),
                price_per_hour: 1.60,
            },
            Offer {
                id: "aws-p5-large".into(),
                sku: "p5.large".into(),
                price_per_hour: 8.00,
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
            "provisioning AWS spot instance: {} ({}) in {}",
            offer.id,
            offer.sku,
            self.region
        );
        tracing::info!(
            "image={}, disk={}GB",
            params.image,
            params.disk_gb
        );

        // Phase 3: scaffold — real provisioning uses RunInstances.
        Ok(BoxHandle {
            id: format!("aws-spot-{}-{}", offer.id, uuid::Uuid::new_v4()),
        })
    }

    async fn terminate(&self, handle: &BoxHandle) -> Result<()> {
        tracing::info!("terminating AWS spot instance: {}", handle.id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn list_offers_filtered_by_sku() {
        let provider = AwsSpotProvider::new("us-east-1").await.unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: Some("c8i.large".into()),
                max_price_per_hour: None,
            })
            .await
            .unwrap();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].sku, "c8i.large");
    }

    #[tokio::test]
    async fn list_offers_filtered_by_price() {
        let provider = AwsSpotProvider::new("us-east-1").await.unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: None,
                max_price_per_hour: Some(0.15),
            })
            .await
            .unwrap();
        assert!(
            offers.iter().all(|o| o.price_per_hour <= 0.15),
            "all offers should be <= $0.15/hr"
        );
    }

    #[tokio::test]
    async fn list_offers_l40s_sku() {
        let provider = AwsSpotProvider::new("us-east-1").await.unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: Some("l40s.xlarge".into()),
                max_price_per_hour: None,
            })
            .await
            .unwrap();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].sku, "l40s.xlarge");
        assert!((offers[0].price_per_hour - 0.80).abs() < 0.001);
    }

    #[tokio::test]
    async fn provision_and_terminate_scaffold() {
        let provider = AwsSpotProvider::new("us-east-1").await.unwrap();
        let offers = provider
            .list_offers(&OfferFilter {
                sku: Some("c8i.large".into()),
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
                    disk_gb: 100,
                },
            )
            .await
            .unwrap();
        assert!(handle.id.starts_with("aws-spot-"));
        provider.terminate(&handle).await.unwrap();
    }
}
