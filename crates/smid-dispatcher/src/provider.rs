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
    /// Optional exact SKU requirement.
    pub sku: Option<String>,
    /// Maximum acceptable hourly price.
    pub max_price_per_hour: Option<f64>,
}

/// A single offer.
pub struct Offer {
    /// Provider-specific offer identifier.
    pub id: String,
    /// Hardware SKU supplied by the offer.
    pub sku: String,
    /// Current hourly price in US dollars.
    pub price_per_hour: f64,
}

/// Handle to a provisioned box.
pub struct BoxHandle {
    /// Provider-specific instance identifier.
    pub id: String,
}

/// Parameters for provisioning.
pub struct ProvisionParams {
    /// Machine image to boot.
    pub image: String,
    /// Startup command or script.
    pub onstart: String,
    /// Requested disk capacity in GiB.
    pub disk_gb: u32,
}
