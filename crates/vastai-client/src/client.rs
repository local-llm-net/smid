//! vast.ai REST API client.

use anyhow::Result;
use reqwest::Client;

/// vast.ai API client.
pub struct VastAiClient {
    client: Client,
    api_key: String,
    base_url: String,
}

impl VastAiClient {
    /// Create a new client.
    pub fn new(api_key: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            base_url: "https://console.vast.ai/api/v0".into(),
        }
    }

    /// Search offers.
    pub async fn search_offers(&self) -> Result<Vec<Offer>> {
        let _url = format!("{}/bundles/", self.base_url);
        todo!("search offers")
    }
}

/// A vast.ai offer.
pub struct Offer {
    pub id: i64,
    pub gpu_name: String,
    pub dph_total: f64,
}
