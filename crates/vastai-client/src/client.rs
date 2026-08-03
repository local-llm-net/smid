//! vast.ai REST API v0 client.
//!
//! Implements the four endpoints Smid needs for GPU provisioning:
//! search offers, create instance, get instance status, destroy instance.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::{Client, RequestBuilder, Response, StatusCode};
use serde::Deserialize;
use serde_json::{json, Value};

/// vast.ai API v0 client.
pub struct VastAiClient {
    client: Client,
    api_key: String,
    base_url: String,
}

const READ_REQUEST_ATTEMPTS: u32 = 3;
const READ_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

fn retryable_read_status(status: StatusCode) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

fn retry_delay(attempt: u32) -> Duration {
    Duration::from_millis(250 * 2_u64.pow(attempt.saturating_sub(1)))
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
        let key = std::env::var("VASTAI_API_KEY").context("VASTAI_API_KEY not set")?;
        Ok(Self::new(key))
    }

    /// Send an idempotent Vast API request with a bounded transient-failure
    /// retry policy. Mutation endpoints deliberately do not use this helper:
    /// a timed-out create may already have allocated a billable contract, so
    /// replaying it could leak a second instance.
    async fn send_read(&self, request: RequestBuilder, operation: &str) -> Result<Response> {
        for attempt in 1..=READ_REQUEST_ATTEMPTS {
            let cloned = request
                .try_clone()
                .with_context(|| format!("vast.ai {operation} request is not retryable"))?
                .timeout(READ_REQUEST_TIMEOUT);
            match cloned.send().await {
                Ok(response)
                    if retryable_read_status(response.status())
                        && attempt < READ_REQUEST_ATTEMPTS =>
                {
                    tracing::warn!(
                        "vast.ai {operation} attempt {attempt}/{READ_REQUEST_ATTEMPTS} returned {}; retrying",
                        response.status()
                    );
                }
                Ok(response) => return Ok(response),
                Err(error)
                    if (error.is_connect() || error.is_timeout())
                        && attempt < READ_REQUEST_ATTEMPTS =>
                {
                    tracing::warn!(
                        "vast.ai {operation} attempt {attempt}/{READ_REQUEST_ATTEMPTS} failed transiently: {error}; retrying"
                    );
                }
                Err(error) => {
                    return Err(error)
                        .with_context(|| format!("vast.ai {operation} request failed"));
                }
            }
            tokio::time::sleep(retry_delay(attempt)).await;
        }
        unreachable!("bounded Vast read loop always returns on its final attempt")
    }

    // ----------------------------------------------------------------
    // Search offers
    // ----------------------------------------------------------------

    /// Search for available GPU instances matching the given query.
    ///
    /// Endpoint: `POST /bundles/` with a JSON body. The body uses the
    /// nested DSL `{field: {op: value}}` (e.g. `{"verified": {"eq": true}}`),
    /// matching the official vast-cli's search_offers implementation.
    pub async fn search_offers(&self, query: &SearchQuery) -> Result<SearchResponse> {
        let url = format!("{}/bundles/", self.base_url);
        let body = query.to_search_body();
        let request = self
            .client
            .post(&url)
            .query(&[("api_key", &self.api_key)])
            .json(&body);
        let resp = self.send_read(request, "search_offers").await?;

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
    /// Endpoint: `PUT /asks/{offer_id}/` — the offer id is in the URL,
    /// not in the body. The response is the small wrapper
    /// `{success, new_contract: <instance_id>}`; this method extracts
    /// the new instance id and returns it. Use `get_instance` to fetch
    /// the full status row once the box is up.
    pub async fn create_instance(&self, offer_id: i64, params: &CreateParams) -> Result<i64> {
        let url = format!("{}/asks/{}/", self.base_url, offer_id);
        let body = params.to_create_body();
        let resp = self
            .client
            .put(&url)
            .query(&[("api_key", &self.api_key)])
            .json(&body)
            .send()
            .await
            .context("vast.ai create_instance request failed")?;

        let status = resp.status();
        let body = resp.text().await.context("failed to read response body")?;

        if !status.is_success() {
            anyhow::bail!("vast.ai create_instance returned {status}: {body}");
        }

        let parsed: CreateInstanceResponse =
            serde_json::from_str(&body).context("failed to parse create response")?;
        interpret_create_response(&parsed).map_err(anyhow::Error::msg)
    }

    // ----------------------------------------------------------------
    // Get instance status
    // ----------------------------------------------------------------

    /// Get the current status of an instance.
    ///
    /// Endpoint: `GET /instances/{id}/?owner=me`. The response wraps the
    /// row in `{"instances": {...}}`. Returns `None` when:
    ///   - server replies 404 (instance gone), OR
    ///   - the wrapped object is `null` (row not yet propagated, OR
    ///     instance destroyed but the contract record is being torn down).
    ///
    /// vast.ai returns scaffolded nulls for ~5-15s right after
    /// `create_instance` while it lazily materialises the row; the
    /// caller (e.g. the provider's poll loop) should retry on `None`.
    pub async fn get_instance(&self, instance_id: i64) -> Result<Option<Instance>> {
        let url = format!("{}/instances/{}/", self.base_url, instance_id);
        let request = self
            .client
            .get(&url)
            .query(&[("api_key", self.api_key.as_str()), ("owner", "me")]);
        let resp = self.send_read(request, "get_instance").await?;

        let status = resp.status();
        let body = resp.text().await.context("failed to read response body")?;

        if status.as_u16() == 404 {
            return Ok(None);
        }
        if !status.is_success() {
            anyhow::bail!("vast.ai get_instance returned {status}: {body}");
        }

        // vast.ai returns scaffolded nulls during the gap between
        // create and row materialisation. The typed `Instance`
        // deserialiser rejects null on non-Option fields even with
        // `#[serde(default)]`, so we extract manually and treat null
        // as the field's default. id must be non-null for the row to
        // be considered "ready" — anything else is fair game to default.
        let raw: serde_json::Value =
            serde_json::from_str(&body).context("failed to parse instance response (raw)")?;
        let inner = &raw["instances"];
        if inner.is_null() {
            return Ok(None);
        }
        let id = match inner["id"].as_i64() {
            Some(v) => v,
            None => return Ok(None),
        };
        let ports = serde_json::from_value::<std::collections::HashMap<String, Vec<PortMapping>>>(
            inner["ports"].clone(),
        )
        .unwrap_or_default();
        Ok(Some(Instance {
            id,
            cur_state: inner["cur_state"].as_str().unwrap_or_default().to_string(),
            actual_status: inner["actual_status"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            status_msg: inner["status_msg"].as_str().unwrap_or_default().to_string(),
            gpu_name: inner["gpu_name"].as_str().unwrap_or_default().to_string(),
            ssh_host: inner["ssh_host"].as_str().unwrap_or_default().to_string(),
            ssh_port: inner["ssh_port"].as_u64().unwrap_or(0) as u16,
            public_ipaddr: inner["public_ipaddr"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            ports,
            bundle_id: inner["bundle_id"].as_i64().unwrap_or(0),
            is_bid: inner["is_bid"].as_bool().unwrap_or(false),
            dph_total: inner["dph_total"].as_f64().unwrap_or(0.0),
        }))
    }

    // ----------------------------------------------------------------
    // Destroy instance (terminate)
    // ----------------------------------------------------------------

    /// Destroy/terminate an instance.
    ///
    /// Endpoint: `DELETE /instances/{id}/` with an empty JSON body. The
    /// server expects a JSON content-type even though the payload is `{}`
    /// (the official vast-cli sends `json={}`).
    pub async fn destroy_instance(&self, instance_id: i64) -> Result<()> {
        let url = format!("{}/instances/{}/", self.base_url, instance_id);
        let resp = self
            .client
            .delete(&url)
            .query(&[("api_key", &self.api_key)])
            .json(&json!({}))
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

    /// List instances currently visible to the account.
    ///
    /// This is intentionally read-only and is used by campaign preflight to
    /// detect a prior paid instance before another one can be provisioned.
    pub async fn list_instances(&self) -> Result<Vec<AccountInstance>> {
        let url = format!("{}/instances", self.base_url);
        let request = self.client.get(&url).bearer_auth(&self.api_key);
        let resp = self.send_read(request, "list_instances").await?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .context("failed to read instances response")?;
        if !status.is_success() {
            anyhow::bail!("vast.ai list_instances returned {status}: {body}");
        }

        let parsed: ListInstancesResponse =
            serde_json::from_str(&body).context("failed to parse instances response")?;
        Ok(parsed.instances)
    }

    /// List persistent volumes owned by the current account.
    ///
    /// Volume metadata includes the physical machine id. Existing volumes
    /// can only be attached to offers on that same machine, so callers must
    /// use this before searching for a compatible compute offer.
    pub async fn list_volumes(&self) -> Result<Vec<Volume>> {
        let url = format!("{}/volumes/", self.base_url);
        let request = self.client.get(&url).bearer_auth(&self.api_key);
        let resp = self.send_read(request, "list_volumes").await?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .context("failed to read volumes response")?;
        if !status.is_success() {
            anyhow::bail!("vast.ai list_volumes returned {status}: {body}");
        }

        let parsed: ListVolumesResponse =
            serde_json::from_str(&body).context("failed to parse volumes response")?;
        Ok(parsed.volumes)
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
    /// Min host CUDA driver version (e.g. 12.6 = `cuda_max_good.gte`).
    /// Used to favour hosts that already have the matching nvidia/cuda
    /// image layers cached — substantial pull-time savings on L1 runs.
    pub min_cuda: Option<f64>,
    /// Min internet download speed in Mbps (`inet_down.gt`). Useful
    /// fallback when image layers DO miss the host cache.
    pub min_inet_down: Option<f64>,
    /// Restrict offers to the physical machine hosting an existing volume.
    pub machine_id: Option<i64>,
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
    /// Build the JSON body for `POST /bundles/`.
    ///
    /// The vast.ai search DSL is `{field: {op: value}, ...}` with `type`,
    /// `order`, `limit` as siblings. We mirror the defaults the vast-cli
    /// uses when `--no-default` is not set: rentable, not-rented,
    /// not-external. `type` defaults to `"bid"` (interruptible / spot)
    /// because that's the cheap lane we want for smoke runs.
    pub fn to_search_body(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("rentable".into(), json!({"eq": true}));
        obj.insert("rented".into(), json!({"eq": false}));
        obj.insert("external".into(), json!({"eq": false}));
        if let Some(ref v) = self.gpu_name {
            obj.insert("gpu_name".into(), json!({"eq": v}));
        }
        if let Some(v) = self.verified {
            obj.insert("verified".into(), json!({"eq": v}));
        }
        if let Some(v) = self.max_dph {
            obj.insert("dph_total".into(), json!({"lt": v}));
        }
        if let Some(v) = self.min_gpu_count {
            obj.insert("num_gpus".into(), json!({"gte": v}));
        }
        if let Some(v) = self.max_gpu_count {
            obj.entry("num_gpus")
                .or_insert(json!({}))
                .as_object_mut()
                .unwrap()
                .insert("lte".into(), json!(v));
        }
        if let Some(v) = self.min_cpu_ram_mb {
            obj.insert("cpu_ram".into(), json!({"gte": v}));
        }
        if let Some(v) = self.min_cuda {
            obj.insert("cuda_max_good".into(), json!({"gte": v}));
        }
        if let Some(v) = self.min_inet_down {
            obj.insert("inet_down".into(), json!({"gt": v}));
        }
        if let Some(v) = self.machine_id {
            obj.insert("machine_id".into(), json!({"eq": v}));
        }
        // `order` is a list of [field, direction] pairs in the DSL; we
        // accept a comma-separated string for ergonomics, default
        // ascending by dph_total so the cheapest offer comes first.
        let order_pairs: Vec<Value> = self
            .order
            .as_deref()
            .unwrap_or("dph_total")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let (field, dir) = if let Some(rest) = s.strip_prefix('-') {
                    (rest, "desc")
                } else {
                    (s, "asc")
                };
                json!([field, dir])
            })
            .collect();
        obj.insert("order".into(), Value::Array(order_pairs));
        obj.insert(
            "type".into(),
            Value::String(self.offer_type.clone().unwrap_or_else(|| "bid".into())),
        );
        if let Some(v) = self.limit {
            obj.insert("limit".into(), json!(v));
        }
        if let Some(v) = self.page {
            obj.insert("page".into(), json!(v));
        }
        Value::Object(obj)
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

/// A single bundle/offer from vast.ai. Most fields default to `0`/`""`
/// when omitted from the response — the marketplace API returns a varying
/// subset depending on the offer type and shouldn't break parsing here.
#[derive(Debug, Clone, Deserialize)]
pub struct BundleOffer {
    /// Bundle ID (use this to provision).
    pub id: i64,
    /// GPU name (e.g. "RTX 4090", "A100 SXM4", "H100 PCIE").
    #[serde(default)]
    pub gpu_name: String,
    /// Dollars per hour total.
    #[serde(default)]
    pub dph_total: f64,
    /// GPU count in this offer. Wire name is `num_gpus`.
    #[serde(default, rename = "num_gpus")]
    pub gpu_count: u32,
    /// CPU RAM in MB.
    #[serde(default)]
    pub cpu_ram: u32,
    /// GPU RAM in MB.
    #[serde(default)]
    pub gpu_ram: u32,
    /// Number of vCPUs.
    #[serde(default)]
    pub cpu_cores: u32,
    /// Whether the host is verified.
    #[serde(default)]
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
    pub price_bid: Option<f64>,
    /// Environment variables to pass into the container, as a map.
    pub env: BTreeMap<String, String>,
    /// Label for the instance.
    pub label: Option<String>,
    /// vast.ai container launch mode: `"ssh"`, `"ssh_proxy"`, `"jupyter"`,
    /// `"args"`. This is *how* the container is spawned (ssh wraps the
    /// onstart script as a separate process; `args` runs onstart as the
    /// container entrypoint). Note: this is distinct from the offer
    /// marketplace type (`bid` vs `on-demand`) which lives in
    /// `SearchQuery::offer_type`.
    pub runtype: Option<String>,
    /// Existing persistent volume to mount into the instance.
    pub volume: Option<VolumeMount>,
}

/// Existing persistent volume attachment for a new instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VolumeMount {
    /// Account-owned volume id.
    pub volume_id: i64,
    /// Absolute mount path inside the container.
    pub mount_path: String,
}

impl Default for CreateParams {
    fn default() -> Self {
        Self {
            image: "nvidia/cuda:12.4.0-devel-ubuntu22.04".into(),
            onstart: "sleep infinity".into(),
            disk_gb: 64,
            price_bid: Some(3.0),
            env: BTreeMap::new(),
            label: Some("smid-bench".into()),
            runtype: Some("ssh".into()),
            volume: None,
        }
    }
}

impl CreateParams {
    /// Build the JSON body for `PUT /asks/{offer_id}/`. Matches the shape
    /// the official vast-cli sends (extras default to null/false so the
    /// server's defaults take effect).
    pub fn to_create_body(&self) -> Value {
        let mut body = json!({
            "client_id": "me",
            "image": self.image,
            "env": self.env,
            "disk": self.disk_gb,
            "label": self.label.clone().unwrap_or_else(|| "smid-bench".into()),
            "onstart": self.onstart,
            "runtype": self.runtype.clone().unwrap_or_else(|| "ssh".into()),
            "extra": Value::Null,
            "image_login": Value::Null,
            "python_utf8": false,
            "lang_utf8": false,
            "use_jupyter_lab": false,
            "jupyter_dir": "",
            "force": false,
            "cancel_unavail": true,
            "template_hash_id": Value::Null,
            "user": Value::Null,
        });
        let object = body.as_object_mut().expect("create body is an object");
        if let Some(price) = self.price_bid {
            object.insert("price".into(), json!(price));
        }
        if let Some(volume) = &self.volume {
            object.insert(
                "volume_info".into(),
                json!({
                    "create_new": false,
                    "volume_id": volume.volume_id,
                    "mount_path": volume.mount_path,
                }),
            );
        }
        body
    }
}

#[derive(Debug, Deserialize)]
struct ListVolumesResponse {
    #[serde(default)]
    volumes: Vec<Volume>,
}

#[derive(Debug, Deserialize)]
struct ListInstancesResponse {
    #[serde(default)]
    instances: Vec<AccountInstance>,
}

/// Vast occasionally returns JSON `null` for optional scalar fields instead
/// of omitting them. `#[serde(default)]` only handles a missing key, so make
/// both representations resolve to the Rust type's default.
fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Minimal account inventory row returned by `GET /instances`.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct AccountInstance {
    /// Vast contract/instance identifier.
    pub id: i64,
    /// User-provided instance label.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub label: String,
    /// Provider's high-level lifecycle status.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub actual_status: String,
    /// Lower-level container state, when present.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub cur_state: String,
    /// Current total hourly charge.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub dph_total: f64,
}

impl AccountInstance {
    /// Best available lifecycle label.
    pub fn state(&self) -> &str {
        if self.actual_status.is_empty() {
            &self.cur_state
        } else {
            &self.actual_status
        }
    }
}

/// Account-owned Vast.ai persistent volume.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct Volume {
    /// Volume identifier used by instance creation.
    pub id: i64,
    /// Physical machine that hosts the volume.
    pub machine_id: i64,
    /// Provider-reported lifecycle state.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub status: String,
}

/// Response shape for `PUT /asks/{offer_id}/`. The server returns a
/// thin wrapper with the freshly-allocated instance id under
/// `new_contract`; the full `Instance` row is fetched separately.
#[derive(Debug, Clone, Deserialize)]
struct CreateInstanceResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    new_contract: Option<i64>,
    #[serde(default)]
    msg: Option<String>,
    // vast.ai also mints a per-instance `instance_api_key` on create; we
    // never need it (we drive instances via the account key), so it's
    // deliberately not deserialised — and must never be logged.
}

/// Interpret a `PUT /asks/{id}/` response into the new contract id or an
/// error string. Pure so it can be unit-tested without HTTP.
///
/// vast.ai's `success` flag is **unreliable**: it can return
/// `{"success": false, "new_contract": <id>, "instance_api_key": "..."}` for
/// a real, billable contract (observed 2026-06-25: every L4 create returned
/// `success=false` with a live `new_contract`). Bailing on the `success` flag
/// in that case abandons the contract and **leaks a billing instance**.
/// `new_contract` is the source of truth — if present, the instance exists,
/// so return it (with a warning when the flag disagrees). Only bail when no
/// contract was allocated at all.
fn interpret_create_response(parsed: &CreateInstanceResponse) -> std::result::Result<i64, String> {
    if let Some(contract) = parsed.new_contract {
        if !parsed.success {
            tracing::warn!(
                "vast.ai create_instance returned success=false but allocated new_contract={} (msg={:?}); treating the contract as live",
                contract,
                parsed.msg
            );
        }
        return Ok(contract);
    }
    Err(format!(
        "vast.ai create_instance allocated no new_contract (success={}, msg={:?})",
        parsed.success, parsed.msg
    ))
}

/// Legacy response shape retained as a parser regression fixture.
#[cfg(test)]
#[derive(Debug, Clone, Deserialize)]
struct GetInstanceResponse {
    #[serde(default)]
    instances: Option<Instance>,
}

/// A provisioned instance.
#[derive(Debug, Clone, Deserialize)]
pub struct Instance {
    /// Instance/ask ID.
    pub id: i64,
    /// Current status: "running", "loading", "stopped", "offline", "exited".
    #[serde(default)]
    pub cur_state: String,
    /// Provider's higher-level lifecycle status, when present.
    #[serde(default)]
    pub actual_status: String,
    /// Provider diagnostic attached to the current lifecycle state.
    #[serde(default)]
    pub status_msg: String,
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
    /// Best available provider lifecycle state.
    pub fn state(&self) -> &str {
        if self.actual_status.is_empty() {
            &self.cur_state
        } else {
            &self.actual_status
        }
    }

    /// Whether the instance is ready to accept work (status is "running").
    pub fn is_running(&self) -> bool {
        self.state() == "running"
    }

    /// Get the HTTP URL for a mapped container port.
    ///
    /// Returns `(host, port)` — typically `(ssh_host, HostPort)`.
    pub fn http_endpoint(&self, container_port: u16) -> Option<(String, u16)> {
        let key = format!("{}/tcp", container_port);
        let mappings = self.ports.get(&key)?;
        mappings
            .first()
            .map(|m| (self.ssh_host.clone(), m.host_port))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_retries_only_rate_limits_and_server_failures() {
        assert!(retryable_read_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(retryable_read_status(StatusCode::BAD_GATEWAY));
        assert!(retryable_read_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(!retryable_read_status(StatusCode::BAD_REQUEST));
        assert!(!retryable_read_status(StatusCode::UNAUTHORIZED));
        assert!(!retryable_read_status(StatusCode::NOT_FOUND));
    }

    #[test]
    fn read_retry_backoff_is_short_and_exponential() {
        assert_eq!(retry_delay(1), Duration::from_millis(250));
        assert_eq!(retry_delay(2), Duration::from_millis(500));
        assert_eq!(retry_delay(3), Duration::from_millis(1_000));
    }

    #[test]
    fn search_body_uses_nested_dsl() {
        let q = SearchQuery {
            gpu_name: Some("H100".into()),
            verified: Some(true),
            max_dph: Some(2.0),
            machine_id: Some(42),
            offer_type: Some("bid".into()),
            ..Default::default()
        };
        let body = q.to_search_body();
        assert_eq!(body["gpu_name"], json!({"eq": "H100"}));
        assert_eq!(body["verified"], json!({"eq": true}));
        assert_eq!(body["dph_total"], json!({"lt": 2.0}));
        assert_eq!(body["machine_id"], json!({"eq": 42}));
        assert_eq!(body["type"], json!("bid"));
        // Defaults the vast-cli always sends.
        assert_eq!(body["rentable"], json!({"eq": true}));
        assert_eq!(body["rented"], json!({"eq": false}));
        assert_eq!(body["external"], json!({"eq": false}));
    }

    #[test]
    fn search_body_defaults_to_bid_and_dph_order() {
        let body = SearchQuery::default().to_search_body();
        assert_eq!(body["type"], json!("bid"));
        assert_eq!(body["order"], json!([["dph_total", "asc"]]));
    }

    #[test]
    fn create_params_default() {
        let p = CreateParams::default();
        assert_eq!(p.disk_gb, 64);
        assert_eq!(p.price_bid, Some(3.0));
        assert!(p.onstart.contains("sleep"));
        assert_eq!(p.runtype.as_deref(), Some("ssh"));
        assert!(p.volume.is_none());
    }

    #[test]
    fn create_body_omits_offer_id_from_payload() {
        // offer_id goes in the URL, not the body, per the vast-cli pattern.
        let body = CreateParams::default().to_create_body();
        assert!(body.get("ask_bid_id").is_none());
        assert!(body.get("offer_id").is_none());
        assert_eq!(body["client_id"], json!("me"));
        assert_eq!(body["cancel_unavail"], json!(true));
    }

    #[test]
    fn on_demand_create_body_omits_bid_price() {
        let params = CreateParams {
            price_bid: None,
            ..Default::default()
        };
        assert!(params.to_create_body().get("price").is_none());
    }

    #[test]
    fn create_body_links_existing_volume_without_creating_one() {
        let params = CreateParams {
            volume: Some(VolumeMount {
                volume_id: 12345,
                mount_path: "/workspace".into(),
            }),
            ..Default::default()
        };
        let body = params.to_create_body();
        assert_eq!(
            body["volume_info"],
            json!({
                "create_new": false,
                "volume_id": 12345,
                "mount_path": "/workspace",
            })
        );
    }

    #[test]
    fn list_volumes_response_retains_machine_affinity() {
        let parsed: ListVolumesResponse = serde_json::from_str(
            r#"{"volumes":[{"id":12345,"machine_id":987,"status":"active"}]}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.volumes,
            vec![Volume {
                id: 12345,
                machine_id: 987,
                status: "active".into(),
            }]
        );
    }

    #[test]
    fn list_instances_response_retains_paid_resource_identity() {
        let parsed: ListInstancesResponse = serde_json::from_str(
            r#"{"instances":[{"id":77,"label":"smid-run","actual_status":"running","dph_total":2.8}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.instances.len(), 1);
        assert_eq!(parsed.instances[0].id, 77);
        assert_eq!(parsed.instances[0].label, "smid-run");
        assert_eq!(parsed.instances[0].state(), "running");
        assert_eq!(parsed.instances[0].dph_total, 2.8);
    }

    #[test]
    fn list_instances_response_accepts_provider_nulls() {
        let parsed: ListInstancesResponse = serde_json::from_str(
            r#"{"instances":[{"id":77,"label":null,"actual_status":null,"cur_state":null,"dph_total":null}]}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.instances,
            vec![AccountInstance {
                id: 77,
                label: String::new(),
                actual_status: String::new(),
                cur_state: String::new(),
                dph_total: 0.0,
            }]
        );
    }

    #[test]
    fn create_response_extracts_new_contract() {
        let raw = r#"{"success": true, "new_contract": 99887766}"#;
        let parsed: CreateInstanceResponse = serde_json::from_str(raw).unwrap();
        assert!(parsed.success);
        assert_eq!(parsed.new_contract, Some(99887766));
    }

    #[test]
    fn create_response_carries_failure_message() {
        let raw = r#"{"success": false, "msg": "no capacity"}"#;
        let parsed: CreateInstanceResponse = serde_json::from_str(raw).unwrap();
        assert!(!parsed.success);
        assert_eq!(parsed.msg.as_deref(), Some("no capacity"));
    }

    #[test]
    fn create_response_success_false_with_contract_is_treated_as_live() {
        // The vast.ai quirk observed 2026-06-25: `success=false` BUT a real,
        // billable `new_contract` is present. Bailing on the `success` flag
        // here would leak the instance — interpret_create_response must
        // return the contract id instead.
        let raw = r#"{"success": false, "new_contract": 42499048, "instance_api_key": "secret"}"#;
        let parsed: CreateInstanceResponse = serde_json::from_str(raw).unwrap();
        assert!(!parsed.success);
        assert_eq!(interpret_create_response(&parsed).unwrap(), 42499048);
    }

    #[test]
    fn create_response_success_true_with_contract_is_live() {
        let raw = r#"{"success": true, "new_contract": 99887766}"#;
        let parsed: CreateInstanceResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(interpret_create_response(&parsed).unwrap(), 99887766);
    }

    #[test]
    fn create_response_no_contract_bails_with_msg() {
        let raw = r#"{"success": false, "msg": "no capacity"}"#;
        let parsed: CreateInstanceResponse = serde_json::from_str(raw).unwrap();
        let err = interpret_create_response(&parsed).unwrap_err();
        assert!(
            err.contains("no new_contract"),
            "err should mention no new_contract: {err}"
        );
        assert!(
            err.contains("no capacity"),
            "err should carry the server msg: {err}"
        );
    }

    #[test]
    fn instance_is_running() {
        let inst = Instance {
            id: 42,
            cur_state: "running".into(),
            actual_status: String::new(),
            status_msg: String::new(),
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
        ports.insert("8000/tcp".into(), vec![PortMapping { host_port: 35421 }]);
        let inst = Instance {
            id: 42,
            cur_state: "running".into(),
            actual_status: "running".into(),
            status_msg: String::new(),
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

    #[test]
    fn get_instance_response_unwraps_singular_row() {
        let raw = r#"{"instances": {"id": 7, "cur_state": "running"}}"#;
        let parsed: GetInstanceResponse = serde_json::from_str(raw).unwrap();
        let inst = parsed.instances.unwrap();
        assert_eq!(inst.id, 7);
        assert!(inst.is_running());
    }

    #[test]
    fn get_instance_response_handles_missing_row() {
        let raw = r#"{"instances": null}"#;
        let parsed: GetInstanceResponse = serde_json::from_str(raw).unwrap();
        assert!(parsed.instances.is_none());
    }
}
