//! Object-store backend trait + generic S3-compatible implementation.
//!
//! Works against any S3-compatible endpoint (Backblaze B2, Hetzner,
//! Cloudflare R2, MinIO, real AWS). A trait-based design lets the
//! orchestrator tests use an `InMemory` backend so dedup, heartbeat,
//! and ceiling logic can be exercised without any network or credentials.
//!
//! `presigned_url(key, ttl)` lets the orchestrator hand a short-lived
//! download URL to a vast.ai instance without ever propagating a
//! long-lived bucket credential to a paid box.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use aws_sdk_s3::error::SdkError;
use aws_sdk_s3::operation::get_object::GetObjectError;
use aws_sdk_s3::operation::head_object::HeadObjectError;
use aws_sdk_s3::presigning::PresigningConfig;
use aws_sdk_s3::{primitives::ByteStream, Client};

/// Object-store operations smid needs. Async-trait via `impl Future`.
pub trait ObjectStore: Send + Sync {
    /// Put bytes at `key`. Idempotent.
    fn put(&self, key: &str, data: Vec<u8>)
        -> impl std::future::Future<Output = Result<()>> + Send;

    /// Get bytes at `key`. Returns `None` if the key does not exist.
    fn get(&self, key: &str) -> impl std::future::Future<Output = Result<Option<Vec<u8>>>> + Send;

    /// Check whether `key` exists. Cheaper than `get` for dedup checks.
    fn head(&self, key: &str) -> impl std::future::Future<Output = Result<bool>> + Send;

    /// List keys under `prefix`. Returns the full key paths.
    fn list(&self, prefix: &str) -> impl std::future::Future<Output = Result<Vec<String>>> + Send;

    /// Delete the object at `key`. No-op if it doesn't exist.
    fn delete(&self, key: &str) -> impl std::future::Future<Output = Result<()>> + Send;

    /// Mint a short-lived presigned GET URL for `key`. `ttl` is the
    /// validity window; the AWS SDK caps presigned-URL lifetimes at
    /// 7 days regardless of what you pass. Callers should choose a
    /// minimum that survives image-pull latency on the consumer side
    /// (15–60 minutes is typical for the vast.ai onstart flow).
    fn presigned_url(
        &self,
        key: &str,
        ttl: Duration,
    ) -> impl std::future::Future<Output = Result<String>> + Send;

    /// Mint a short-lived presigned **PUT** URL for `key` — lets a
    /// consumer that has no AWS credentials and no awscli (e.g. a
    /// vast.ai box mid-onstart, before `apt-get`/`pip install awscli`
    /// have run) upload an object with a bare `curl -X PUT --upload-file`.
    /// This is what makes a pre-awscli `.STARTED` beacon possible: an
    /// L4 box that hangs in the apt prelude (a dead mirror) otherwise
    /// writes nothing to B2 and is indistinguishable from "never booted"
    /// (run bcb3c84a, 2026-06-26, $2.42 zero-capture). Same TTL caveat
    /// as `presigned_url`.
    fn presigned_put_url(
        &self,
        key: &str,
        ttl: Duration,
    ) -> impl std::future::Future<Output = Result<String>> + Send;
}

/// S3-compatible backend. Works against any S3-compatible endpoint
/// (Backblaze B2, Hetzner, Cloudflare R2, MinIO, real AWS).
#[derive(Debug, Clone)]
pub struct S3ObjectStore {
    client: Client,
    bucket: String,
    endpoint: String,
}

impl S3ObjectStore {
    /// Build a client from explicit endpoint + bucket + region.
    ///
    /// The AWS SDK picks up `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
    /// from the environment. `region` must be non-empty because it's part
    /// of the sigv4 signature — pass the provider's actual region
    /// (e.g. `us-west-004` for B2 Sacramento, `fsn1` for Hetzner
    /// Falkenstein).
    pub async fn from_env(endpoint: &str, bucket: impl Into<String>, region: &str) -> Result<Self> {
        let sdk_config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .endpoint_url(endpoint)
            .region(aws_config::Region::new(region.to_string()))
            .load()
            .await;
        let s3_conf = aws_sdk_s3::config::Builder::from(&sdk_config)
            .force_path_style(true)
            .build();
        Ok(Self {
            client: Client::from_conf(s3_conf),
            bucket: bucket.into(),
            endpoint: endpoint.to_string(),
        })
    }

    /// Construct from generic S3 env vars: `S3_ENDPOINT`, `S3_BUCKET`,
    /// `S3_REGION` (region defaults to `us-east-1` if unset — fine for
    /// most providers that ignore region but require it in the signature).
    /// The AWS SDK reads `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` on
    /// its own.
    pub async fn from_s3_env() -> Result<Self> {
        let endpoint =
            std::env::var("S3_ENDPOINT").map_err(|_| anyhow::anyhow!("S3_ENDPOINT not set"))?;
        let bucket =
            std::env::var("S3_BUCKET").map_err(|_| anyhow::anyhow!("S3_BUCKET not set"))?;
        let region = std::env::var("S3_REGION").unwrap_or_else(|_| "us-east-1".to_string());
        Self::from_env(&endpoint, bucket, &region).await
    }

    /// Hetzner-specific env var shim, kept for backward compatibility
    /// with older operator setups. Reads `HETZNER_S3_ENDPOINT` and
    /// `HETZNER_S3_BUCKET`; region is hard-coded to `eu-central` for
    /// Hetzner (which ignores region content but checks the signature).
    pub async fn from_hetzner_env() -> Result<Self> {
        let endpoint = std::env::var("HETZNER_S3_ENDPOINT")
            .map_err(|_| anyhow::anyhow!("HETZNER_S3_ENDPOINT not set"))?;
        let bucket = std::env::var("HETZNER_S3_BUCKET")
            .map_err(|_| anyhow::anyhow!("HETZNER_S3_BUCKET not set"))?;
        Self::from_env(&endpoint, bucket, "eu-central").await
    }

    /// Underlying bucket name (mostly for tracing).
    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    /// Endpoint URL the client is configured against (for tracing /
    /// `smid storage ping`).
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl S3ObjectStore {
    /// Stream a file from disk to the object store via the S3
    /// multipart upload API. Required for objects larger than the
    /// backend's single-PUT limit (5 GB on B2 and most S3 providers).
    /// Parts are 100 MB; for a 14 GB Mistral-7B .smid that's ~140
    /// parts, well within the 10 000-part S3 cap.
    ///
    /// Caller passes the content-addressed key as usual; the file is
    /// opened once, read sequentially in 100 MB chunks, and each
    /// chunk uploaded as a part. No `Vec<u8>` of the full file ever
    /// lives in RAM — RSS stays at ~100 MB regardless of file size.
    pub async fn put_file_multipart(&self, key: &str, path: &std::path::Path) -> Result<()> {
        use aws_sdk_s3::types::{CompletedMultipartUpload, CompletedPart};
        use std::io::Read as _;

        let part_size: usize = 100 * 1024 * 1024; // 100 MB
        let file_size = std::fs::metadata(path)?.len();

        let create = self
            .client
            .create_multipart_upload()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("s3 create_multipart {key}: {e:#}"))?;
        let upload_id = create
            .upload_id()
            .ok_or_else(|| anyhow::anyhow!("create_multipart_upload returned no upload_id"))?
            .to_string();

        let upload_result: Result<()> = async {
            let mut file = std::fs::File::open(path)?;
            let mut completed_parts: Vec<CompletedPart> = Vec::new();
            let mut part_number: i32 = 1;
            let mut buf = vec![0u8; part_size];
            loop {
                let mut filled = 0usize;
                while filled < part_size {
                    let n = file.read(&mut buf[filled..])?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled == 0 {
                    break;
                }
                let chunk = buf[..filled].to_vec();
                let resp = self
                    .client
                    .upload_part()
                    .bucket(&self.bucket)
                    .key(key)
                    .upload_id(&upload_id)
                    .part_number(part_number)
                    .body(ByteStream::from(chunk))
                    .send()
                    .await
                    .map_err(|e| anyhow::anyhow!("s3 upload_part {key} #{part_number}: {e:#}"))?;
                let etag = resp
                    .e_tag()
                    .ok_or_else(|| anyhow::anyhow!("upload_part returned no ETag"))?
                    .to_string();
                completed_parts.push(
                    CompletedPart::builder()
                        .part_number(part_number)
                        .e_tag(etag)
                        .build(),
                );
                tracing::debug!(
                    "multipart {key}: uploaded part {part_number}/{} ({filled} bytes)",
                    file_size.div_ceil(part_size as u64)
                );
                part_number += 1;
                if filled < part_size {
                    break;
                }
            }

            let completed = CompletedMultipartUpload::builder()
                .set_parts(Some(completed_parts))
                .build();
            self.client
                .complete_multipart_upload()
                .bucket(&self.bucket)
                .key(key)
                .upload_id(&upload_id)
                .multipart_upload(completed)
                .send()
                .await
                .map_err(|e| anyhow::anyhow!("s3 complete_multipart {key}: {e:#}"))?;
            Ok(())
        }
        .await;

        match upload_result {
            Ok(()) => Ok(()),
            Err(upload_error) => {
                let abort_result = self
                    .client
                    .abort_multipart_upload()
                    .bucket(&self.bucket)
                    .key(key)
                    .upload_id(&upload_id)
                    .send()
                    .await;
                match abort_result {
                    Ok(_) => Err(upload_error
                        .context(format!("multipart upload {key} aborted after failure"))),
                    Err(abort_error) => Err(upload_error.context(format!(
                        "multipart upload {key} failed; abort cleanup also failed: {abort_error:#}"
                    ))),
                }
            }
        }
    }
}

impl ObjectStore for S3ObjectStore {
    async fn put(&self, key: &str, data: Vec<u8>) -> Result<()> {
        self.client
            .put_object()
            .bucket(&self.bucket)
            .key(key)
            .body(ByteStream::from(data))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("s3 put {key}: {e:#}"))?;
        Ok(())
    }

    async fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        match self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await
        {
            Ok(out) => {
                let bytes = out
                    .body
                    .collect()
                    .await
                    .map_err(|e| anyhow::anyhow!("s3 read body {key}: {e}"))?
                    .into_bytes()
                    .to_vec();
                Ok(Some(bytes))
            }
            Err(SdkError::ServiceError(svc)) => match svc.err() {
                GetObjectError::NoSuchKey(_) => Ok(None),
                other => {
                    if svc.raw().status().as_u16() == 404 {
                        return Ok(None);
                    }
                    Err(anyhow::anyhow!("s3 get {key}: {other:?}"))
                }
            },
            Err(other) => Err(anyhow::anyhow!("s3 get {key}: {other:#}")),
        }
    }

    async fn head(&self, key: &str) -> Result<bool> {
        match self
            .client
            .head_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await
        {
            Ok(_) => Ok(true),
            Err(SdkError::ServiceError(svc)) => match svc.err() {
                HeadObjectError::NotFound(_) => Ok(false),
                other => {
                    if svc.raw().status().as_u16() == 404 {
                        return Ok(false);
                    }
                    Err(anyhow::anyhow!("s3 head {key}: {other:?}"))
                }
            },
            Err(other) => Err(anyhow::anyhow!("s3 head {key}: {other:#}")),
        }
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let mut continuation: Option<String> = None;
        loop {
            let mut req = self
                .client
                .list_objects_v2()
                .bucket(&self.bucket)
                .prefix(prefix);
            if let Some(c) = continuation.as_ref() {
                req = req.continuation_token(c);
            }
            let page = req
                .send()
                .await
                .map_err(|e| anyhow::anyhow!("s3 list {prefix}: {e:#}"))?;
            if let Some(contents) = page.contents {
                for obj in contents {
                    if let Some(k) = obj.key {
                        out.push(k);
                    }
                }
            }
            match page.next_continuation_token {
                Some(c) => continuation = Some(c),
                None => break,
            }
        }
        Ok(out)
    }

    async fn delete(&self, key: &str) -> Result<()> {
        self.client
            .delete_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("s3 delete {key}: {e:#}"))?;
        Ok(())
    }

    async fn presigned_url(&self, key: &str, ttl: Duration) -> Result<String> {
        let config = PresigningConfig::expires_in(ttl)
            .map_err(|e| anyhow::anyhow!("invalid presigning ttl {ttl:?}: {e}"))?;
        let req = self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(key)
            .presigned(config)
            .await
            .map_err(|e| anyhow::anyhow!("s3 presign {key}: {e:#}"))?;
        Ok(req.uri().to_string())
    }

    async fn presigned_put_url(&self, key: &str, ttl: Duration) -> Result<String> {
        let config = PresigningConfig::expires_in(ttl)
            .map_err(|e| anyhow::anyhow!("invalid presigning ttl {ttl:?}: {e}"))?;
        let req = self
            .client
            .put_object()
            .bucket(&self.bucket)
            .key(key)
            .presigned(config)
            .await
            .map_err(|e| anyhow::anyhow!("s3 presign-put {key}: {e:#}"))?;
        Ok(req.uri().to_string())
    }
}

/// Default Hetzner Object Storage endpoint for a given region code.
///
/// Region codes follow Hetzner's location strings (`fsn1` = Falkenstein,
/// `hel1` = Helsinki, `nbg1` = Nuremberg).
pub fn hetzner_endpoint(region: &str) -> String {
    format!("https://{region}.your-objectstorage.com")
}

/// Default Backblaze B2 S3-compatible endpoint for a given region code.
///
/// Region codes follow B2's format, e.g. `us-west-004`, `eu-central-003`.
/// Pair with `S3ObjectStore::from_env` using the same region string so
/// the sigv4 signature matches.
pub fn b2_endpoint(region: &str) -> String {
    format!("https://s3.{region}.backblazeb2.com")
}

/// In-memory backend for tests. Clones share the same backing map (the
/// inner `HashMap` lives behind an `Arc<Mutex<…>>`), so the orchestrator
/// can hand out clones to background tasks the way it does with a real
/// `S3ObjectStore`.
#[derive(Debug, Clone, Default)]
pub struct InMemoryObjectStore {
    inner: Arc<Mutex<HashMap<String, Vec<u8>>>>,
}

impl InMemoryObjectStore {
    /// Construct an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

impl ObjectStore for InMemoryObjectStore {
    async fn put(&self, key: &str, data: Vec<u8>) -> Result<()> {
        self.inner.lock().unwrap().insert(key.to_string(), data);
        Ok(())
    }

    async fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        Ok(self.inner.lock().unwrap().get(key).cloned())
    }

    async fn head(&self, key: &str) -> Result<bool> {
        Ok(self.inner.lock().unwrap().contains_key(key))
    }

    async fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let map = self.inner.lock().unwrap();
        Ok(map
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
    }

    async fn delete(&self, key: &str) -> Result<()> {
        self.inner.lock().unwrap().remove(key);
        Ok(())
    }

    async fn presigned_url(&self, key: &str, ttl: Duration) -> Result<String> {
        // Tests intercept this; we return a deterministic shape so
        // assertions can match. No actual signing happens.
        Ok(format!("in-memory://{key}?ttl={}", ttl.as_secs()))
    }

    async fn presigned_put_url(&self, key: &str, ttl: Duration) -> Result<String> {
        // Deterministic shape, distinct from the GET form so tests can
        // tell a PUT beacon URL from a GET fetch URL.
        Ok(format!("in-memory-put://{key}?ttl={}", ttl.as_secs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_roundtrip() {
        let s = InMemoryObjectStore::new();
        s.put("a/1", vec![1, 2, 3]).await.unwrap();
        assert!(s.head("a/1").await.unwrap());
        assert_eq!(s.get("a/1").await.unwrap(), Some(vec![1, 2, 3]));
        let listed = s.list("a/").await.unwrap();
        assert_eq!(listed, vec!["a/1".to_string()]);
        s.delete("a/1").await.unwrap();
        assert!(!s.head("a/1").await.unwrap());
        assert_eq!(s.get("a/1").await.unwrap(), None);
    }

    #[tokio::test]
    async fn in_memory_presign_encodes_ttl() {
        let s = InMemoryObjectStore::new();
        let url = s
            .presigned_url("artifacts/x", Duration::from_secs(900))
            .await
            .unwrap();
        assert_eq!(url, "in-memory://artifacts/x?ttl=900");
    }

    #[tokio::test]
    async fn in_memory_presign_put_is_distinct_from_get() {
        let s = InMemoryObjectStore::new();
        let put = s
            .presigned_put_url("runs/r1/.STARTED", Duration::from_secs(1800))
            .await
            .unwrap();
        let get = s
            .presigned_url("runs/r1/.STARTED", Duration::from_secs(1800))
            .await
            .unwrap();
        // Same key, different verb → different URL shape, so a caller (or a
        // test) can never confuse an upload beacon URL with a fetch URL.
        assert_eq!(put, "in-memory-put://runs/r1/.STARTED?ttl=1800");
        assert_ne!(put, get);
    }

    #[test]
    fn hetzner_endpoint_format() {
        assert_eq!(
            hetzner_endpoint("fsn1"),
            "https://fsn1.your-objectstorage.com"
        );
    }

    #[test]
    fn b2_endpoint_format() {
        assert_eq!(
            b2_endpoint("us-west-004"),
            "https://s3.us-west-004.backblazeb2.com"
        );
        assert_eq!(
            b2_endpoint("eu-central-003"),
            "https://s3.eu-central-003.backblazeb2.com"
        );
    }
}
