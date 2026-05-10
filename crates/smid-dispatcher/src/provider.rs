//! `Provider` trait for CI substrates.

use anyhow::Result;

/// A CI substrate (vast.ai, AWS spot, Latitude.sh, etc.).
pub trait Provider: Send + Sync {
    /// List available offers.
    fn list_offers(
        &self,
        filter: &OfferFilter,
    ) -> impl std::future::Future<Output = Result<Vec<Offer>>> + Send;

    /// Provision an instance.
    fn provision(
        &self,
        offer: &Offer,
        params: &ProvisionParams,
    ) -> impl std::future::Future<Output = Result<BoxHandle>> + Send;

    /// Tear down an instance.
    fn terminate(&self, handle: &BoxHandle)
        -> impl std::future::Future<Output = Result<()>> + Send;
}

/// Filter for offer search.
pub struct OfferFilter {
    pub sku: Option<String>,
    pub max_price_per_hour: Option<f64>,
}

/// A single offer.
pub struct Offer {
    pub id: String,
    pub sku: String,
    pub price_per_hour: f64,
}

/// Handle to a provisioned box.
pub struct BoxHandle {
    pub id: String,
}

/// Parameters for provisioning.
pub struct ProvisionParams {
    pub image: String,
    pub onstart: String,
    pub disk_gb: u32,
}
