//! vast.ai REST API v0 client.
//!
//! Implements the four endpoints Smid needs for GPU provisioning:
//! search offers, create instance, get instance status, destroy instance.

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};

/// vast.ai API v0 client.
pub struct VastAiClient {
    client: Client,
    api_key: String,
    base_url: String,
}

impl VastAiClient {
    /// Create a new client.
    ///
    /// The `api_key` is available at https://console.vast.ai/account/ under "API Key".
    pub fn new(api_key: String) -> Self {
        Self {
            client: Client::new(),
            api_key,
            base_url: "https://console.vast.ai/api/v0".into(),
        }
    }

    /// Create a client that reads `VASTAI_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("VASTAI_API_KEY")
            .context("VASTAI_API_KEY not set")?;
        Ok(Self::new(key))
    }

    // ----------------------------------------------------------------
    // Search offers
    // ----------------------------------------------------------------

    /// Search for available GPU instances matching the given query.
    pub async fn search_offers(&self, query: &SearchQuery) -> Result<SearchResponse> {
        let url = format!("{}/bundles/", self.base_url);
        let params = query.to_query_params();
        let mut req = self
            .client
            .get(&url)
            .query(&[("api_key", &self.api_key)]);
        for (k, v) in &params {
            req = req.query(&[(k.as_str(), v.as_str())]);
        }
        let resp = req
            .send()
            .await
            .context("vast.ai search_offers request failed")?;

        let status = resp.status();
        let body = resp.text().await.context("failed to read response body")?;

        if !status.is_success() {
            anyhow::bail!("vast.ai search_offers returned {status}: {body}");
        }

        let offers: SearchResponse =
            serde_json::from_str(&body).context("failed to parse search response")?;
        Ok(offers)
    }

    // ----------------------------------------------------------------
    // Create instance (provision)
    // ----------------------------------------------------------------

    /// Provision an instance from the given offer.
    ///
    /// `offer_id` is the bundle ID from search results.
    /// `params` configures the image, on-start script, disk, and price bid.
    pub async fn create_instance(&self, offer_id: i64, params: &CreateParams) -> Result<Instance> {
        let url = format!("{}/asks/", self.base_url);
        let resp = self
            .client
            .post(&url)
            .query(&[("api_key", &self.api_key)])
            .json(&CreateBody {
                client_id: "smid-ci".into(),
                image: params.image.clone(),
                onstart: params.onstart.clone(),
                disk: params.disk_gb,
                price: params.price_bid,
                env: params.env.clone(),
                label: params.label.clone().unwrap_or_else(|| "smid-bench".into()),
                runtype: params.runtype.clone().unwrap_or_else(|| "on-demand".into()),
                gpu_count: params.gpu_count,
                disk_gb: params.disk_gb,
                ask_bid_id: offer_id,
            })
            .send()
            .await
            .context("vast.ai create_instance request failed")?;

        let status = resp.status();
        let body = resp.text().await.context("failed to read response body")?;

        if !status.is_success() {
            anyhow::bail!("vast.ai create_instance returned {status}: {body}");
        }

        let instance: Instance =
            serde_json::from_str(&body).context("failed to parse create response")?;
        Ok(instance)
    }

    // ----------------------------------------------------------------
    // Get instance status
    // ----------------------------------------------------------------

    /// Get the current status of an instance.
    pub async fn get_instance(&self, instance_id: i64) -> Result<Instance> {
        let url = format!("{}/asks/{}/", self.base_url, instance_id);
        let resp = self
            .client
            .get(&url)
            .query(&[("api_key", &self.api_key)])
            .send()
            .await
            .context("vast.ai get_instance request failed")?;

        let status = resp.status();
        let body = resp.text().await.context("failed to read response body")?;

        if !status.is_success() {
            anyhow::bail!("vast.ai get_instance returned {status}: {body}");
        }

        let instance: Instance =
            serde_json::from_str(&body).context("failed to parse instance response")?;
        Ok(instance)
    }

    // ----------------------------------------------------------------
    // Destroy instance (terminate)
    // ----------------------------------------------------------------

    /// Destroy/terminate an instance.
    pub async fn destroy_instance(&self, instance_id: i64) -> Result<()> {
        let url = format!("{}/asks/{}/", self.base_url, instance_id);
        let resp = self
            .client
            .delete(&url)
            .query(&[("api_key", &self.api_key)])
            .send()
            .await
            .context("vast.ai destroy_instance request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("vast.ai destroy_instance returned {status}: {body}");
        }

        Ok(())
    }
}

// ------------------------------------------------------------------
// Search types
// ------------------------------------------------------------------

/// Search query for filtering GPU offers.
///
/// Fields are optional; only set the filters you need.
/// The vast.ai API uses a DSL where filter operators (.eq, .lt, .gt, etc.)
/// are part of the serialized key.
#[derive(Debug, Clone, Default)]
pub struct SearchQuery {
    /// Filter by GPU name (e.g. "RTX_4090", "A100", "H100").
    pub gpu_name: Option<String>,
    /// Verified offers only.
    pub verified: Option<bool>,
    /// Max price per hour.
    pub max_dph: Option<f64>,
    /// Min GPU count.
    pub min_gpu_count: Option<u32>,
    /// Min CPU RAM in MB.
    pub min_cpu_ram_mb: Option<u32>,
    /// Offer type: "on-demand" or "bid" (interruptible).
    pub offer_type: Option<String>,
    /// Max GPU count.
    pub max_gpu_count: Option<u32>,
    /// Limit results.
    pub limit: Option<u32>,
    /// Page offset.
    pub page: Option<u32>,
    /// Sort order.
    pub order: Option<String>,
}

impl SearchQuery {
    /// Convert self to query parameter key-value pairs for the vast.ai API.
    pub fn to_query_params(&self) -> Vec<(String, String)> {
        let mut params: Vec<(String, String)> = Vec::new();
        if let Some(ref v) = self.gpu_name {
            params.push(("gpu_name.eq".into(), v.clone()));
        }
        if let Some(v) = self.verified {
            params.push(("verified.eq".into(), v.to_string()));
        }
        if let Some(v) = self.max_dph {
            params.push(("dph_total.lt".into(), v.to_string()));
        }
        if let Some(v) = self.min_gpu_count {
            params.push(("gpu_count.gte".into(), v.to_string()));
        }
        if let Some(v) = self.min_cpu_ram_mb {
            params.push(("cpu_ram.gte".into(), v.to_string()));
        }
        if let Some(ref v) = self.offer_type {
            params.push(("type.eq".into(), v.clone()));
        }
        if let Some(v) = self.max_gpu_count {
            params.push(("gpu_count.lte".into(), v.to_string()));
        }
        if let Some(v) = self.limit {
            params.push(("limit".into(), v.to_string()));
        }
        if let Some(v) = self.page {
            params.push(("page".into(), v.to_string()));
        }
        if let Some(ref v) = self.order {
            params.push(("order".into(), v.clone()));
        }
        params
    }
}

/// Response from GET /bundles/.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchResponse {
    /// List of offers.
    pub offers: Vec<BundleOffer>,
    /// Total count available.
    #[serde(default)]
    pub total: u64,
}

/// A single bundle/offer from vast.ai.
#[derive(Debug, Clone, Deserialize)]
pub struct BundleOffer {
    /// Bundle ID (use this to provision).
    pub id: i64,
    /// GPU name (e.g. "RTX 4090", "A100 SXM4", "H100 PCIE").
    pub gpu_name: String,
    /// Dollars per hour total.
    pub dph_total: f64,
    /// GPU count in this offer.
    pub gpu_count: u32,
    /// CPU RAM in MB.
    pub cpu_ram: u32,
    /// GPU RAM in MB.
    pub gpu_ram: u32,
    /// Number of vCPUs.
    pub cpu_cores: u32,
    /// Whether the host is verified.
    pub verified: bool,
    /// Geographic region / datacenter.
    #[serde(default)]
    pub geolocation: String,
    /// Internet download speed in Mbps.
    #[serde(default)]
    pub inet_down: f64,
    /// Internet upload speed in Mbps.
    #[serde(default)]
    pub inet_up: f64,
}

// ------------------------------------------------------------------
// Create instance types
// ------------------------------------------------------------------

/// Parameters for provisioning a vast.ai instance.
#[derive(Debug, Clone)]
pub struct CreateParams {
    /// Docker image to run.
    pub image: String,
    /// On-start script (runs when container starts).
    pub onstart: String,
    /// Disk size in GB.
    pub disk_gb: u32,
    /// Maximum price bid in $/hr. Vast.ai picks the cheapest matching host
    /// at or below this price. Bid high enough to guarantee allocation
    /// without overpaying (vast.ai only charges what the host actually costs).
    pub price_bid: f64,
    /// Environment variables to pass into the container.
    pub env: Vec<(String, String)>,
    /// Label for the instance.
    pub label: Option<String>,
    /// Run type: "on-demand" or "bid" (interruptible).
    pub runtype: Option<String>,
    /// Number of GPUs.
    pub gpu_count: u32,
}

impl Default for CreateParams {
    fn default() -> Self {
        Self {
            image: "nvidia/cuda:12.4.0-devel-ubuntu22.04".into(),
            onstart: "sleep infinity".into(),
            disk_gb: 64,
            price_bid: 3.0,
            env: Vec::new(),
            label: Some("smid-bench".into()),
            runtype: Some("on-demand".into()),
            gpu_count: 1,
        }
    }
}

/// Body sent to POST /asks/.
#[derive(Debug, Serialize)]
struct CreateBody {
    client_id: String,
    image: String,
    onstart: String,
    disk: u32,
    price: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    env: Vec<(String, String)>,
    label: String,
    runtype: String,
    gpu_count: u32,
    disk_gb: u32,
    /// The bundle/offer ID to provision from.
    ask_bid_id: i64,
}

/// A provisioned instance.
#[derive(Debug, Clone, Deserialize)]
pub struct Instance {
    /// Instance/ask ID.
    pub id: i64,
    /// Current status: "running", "loading", "stopped", "offline", "exited".
    #[serde(default)]
    pub cur_state: String,
    /// The GPU name this instance is running on.
    #[serde(default)]
    pub gpu_name: String,
    /// SSH host (available once running).
    #[serde(default)]
    pub ssh_host: String,
    /// SSH port.
    #[serde(default)]
    pub ssh_port: u16,
    /// Public IP (if any).
    #[serde(default)]
    pub public_ipaddr: String,
    /// Port mappings for exposed container ports.
    #[serde(default)]
    pub ports: std::collections::HashMap<String, Vec<PortMapping>>,
    /// The bundle/offer ID this instance was created from.
    #[serde(default)]
    pub bundle_id: i64,
    /// Whether this is a bid (interruptible) instance rather than on-demand.
    #[serde(default)]
    pub is_bid: bool,
    /// Actual price being charged in $/hr.
    #[serde(default)]
    pub dph_total: f64,
}

/// A single port mapping entry.
#[derive(Debug, Clone, Deserialize)]
pub struct PortMapping {
    /// External (host) port.
    #[serde(rename = "HostPort")]
    pub host_port: u16,
}

impl Instance {
    /// Whether the instance is ready to accept work (status is "running").
    pub fn is_running(&self) -> bool {
        self.cur_state == "running"
    }

    /// Get the HTTP URL for a mapped container port.
    ///
    /// Returns `(host, port)` — typically `(ssh_host, HostPort)`.
    pub fn http_endpoint(&self, container_port: u16) -> Option<(String, u16)> {
        let key = format!("{}/tcp", container_port);
        let mappings = self.ports.get(&key)?;
        mappings.first().map(|m| (self.ssh_host.clone(), m.host_port))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_query_to_params() {
        let q = SearchQuery {
            gpu_name: Some("H100".into()),
            verified: Some(true),
            max_dph: Some(2.0),
            ..Default::default()
        };
        let params = q.to_query_params();
        assert!(params.contains(&("gpu_name.eq".into(), "H100".into())));
        assert!(params.contains(&("verified.eq".into(), "true".into())));
        assert!(params.contains(&("dph_total.lt".into(), "2".into())));
    }

    #[test]
    fn search_query_empty_produces_empty_vec() {
        let q = SearchQuery::default();
        assert!(q.to_query_params().is_empty());
    }

    #[test]
    fn create_params_default() {
        let p = CreateParams::default();
        assert_eq!(p.gpu_count, 1);
        assert_eq!(p.disk_gb, 64);
        assert!(p.onstart.contains("sleep"));
    }

    #[test]
    fn instance_is_running() {
        let inst = Instance {
            id: 42,
            cur_state: "running".into(),
            gpu_name: String::new(),
            ssh_host: String::new(),
            ssh_port: 0,
            public_ipaddr: String::new(),
            ports: std::collections::HashMap::new(),
            bundle_id: 0,
            is_bid: false,
            dph_total: 0.0,
        };
        assert!(inst.is_running());

        let stopped = Instance {
            cur_state: "stopped".into(),
            ..inst
        };
        assert!(!stopped.is_running());
    }

    #[test]
    fn http_endpoint_parses_port_mapping() {
        let mut ports = std::collections::HashMap::new();
        ports.insert(
            "8000/tcp".into(),
            vec![PortMapping { host_port: 35421 }],
        );
        let inst = Instance {
            id: 42,
            cur_state: "running".into(),
            gpu_name: "H100".into(),
            ssh_host: "h100-host.vast.ai".into(),
            ssh_port: 22000,
            public_ipaddr: "1.2.3.4".into(),
            ports,
            bundle_id: 100,
            is_bid: false,
            dph_total: 1.95,
        };

        let (host, port) = inst.http_endpoint(8000).unwrap();
        assert_eq!(host, "h100-host.vast.ai");
        assert_eq!(port, 35421);
    }
}
