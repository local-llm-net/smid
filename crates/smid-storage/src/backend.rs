//! Object-store backend trait + S3-compatible implementation for Hetzner.
//!
//! A trait-based design lets the orchestrator tests use an `InMemory`
//! backend so dedup, heartbeat, and ceiling logic can be exercised
//! without any network or credentials.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use aws_sdk_s3::{Client, primitives::ByteStream};

/// Object-store operations smid needs. Async-trait via `impl Future`.
pub trait ObjectStore: Send + Sync {
    /// Put bytes at `key`. Idempotent.
    fn put(
        &self,
        key: &str,
        data: Vec<u8>,
    ) -> impl std::future::Future<Output = Result<()>> + Send;

    /// Get bytes at `key`. Returns `None` if the key does not exist.
    fn get(
        &self,
        key: &str,
    ) -> impl std::future::Future<Output = Result<Option<Vec<u8>>>> + Send;

    /// Check whether `key` exists. Cheaper than `get` for dedup checks.
    fn head(
        &self,
        key: &str,
    ) -> impl std::future::Future<Output = Result<bool>> + Send;

    /// List keys under `prefix`. Returns the full key paths.
    fn list(
        &self,
        prefix: &str,
    ) -> impl std::future::Future<Output = Result<Vec<String>>> + Send;

    /// Delete the object at `key`. No-op if it doesn't exist.
    fn delete(
        &self,
        key: &str,
    ) -> impl std::future::Future<Output = Result<()>> + Send;
}

/// S3-compatible backend. Used for Hetzner Object Storage, but works
/// against any S3-compatible endpoint (R2, MinIO, real AWS).
#[derive(Debug, Clone)]
pub struct S3ObjectStore {
    client: Client,
    bucket: String,
}

impl S3ObjectStore {
    /// Build a client from explicit endpoint + bucket.
    ///
    /// The AWS SDK will pick up `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
    /// from the environment. Region must be set to a non-empty string for
    /// the SDK to be happy — Hetzner does not actually use it, but it is
    /// part of the signature.
    pub async fn from_env(endpoint: &str, bucket: impl Into<String>) -> Result<Self> {
        let sdk_config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .endpoint_url(endpoint)
            .region(aws_config::Region::new("eu-central"))
            .load()
            .await;
        let s3_conf = aws_sdk_s3::config::Builder::from(&sdk_config)
            .force_path_style(true)
            .build();
        Ok(Self {
            client: Client::from_conf(s3_conf),
            bucket: bucket.into(),
        })
    }

    /// Read all four env vars and construct the client:
    /// `HETZNER_S3_ENDPOINT`, `HETZNER_S3_BUCKET`, `AWS_ACCESS_KEY_ID`,
    /// `AWS_SECRET_ACCESS_KEY`. Errors if endpoint or bucket are missing.
    pub async fn from_hetzner_env() -> Result<Self> {
        let endpoint = std::env::var("HETZNER_S3_ENDPOINT")
            .map_err(|_| anyhow::anyhow!("HETZNER_S3_ENDPOINT not set"))?;
        let bucket = std::env::var("HETZNER_S3_BUCKET")
            .map_err(|_| anyhow::anyhow!("HETZNER_S3_BUCKET not set"))?;
        Self::from_env(&endpoint, bucket).await
    }

    /// Underlying bucket name (mostly for tracing).
    pub fn bucket(&self) -> &str {
        &self.bucket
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
            .map_err(|e| anyhow::anyhow!("s3 put {key}: {e}"))?;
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
            Err(e) => {
                let msg = format!("{e}");
                // The SDK wraps NoSuchKey in a service error.
                if msg.contains("NoSuchKey") || msg.contains("NotFound") || msg.contains("404") {
                    return Ok(None);
                }
                Err(anyhow::anyhow!("s3 get {key}: {e}"))
            }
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
            Err(e) => {
                let msg = format!("{e}");
                if msg.contains("NotFound") || msg.contains("404") {
                    return Ok(false);
                }
                Err(anyhow::anyhow!("s3 head {key}: {e}"))
            }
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
                .map_err(|e| anyhow::anyhow!("s3 list {prefix}: {e}"))?;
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
            .map_err(|e| anyhow::anyhow!("s3 delete {key}: {e}"))?;
        Ok(())
    }
}

/// Default Hetzner Object Storage endpoint for a given region code.
///
/// Region codes follow Hetzner's location strings (`fsn1` = Falkenstein,
/// `hel1` = Helsinki, `nbg1` = Nuremberg).
pub fn hetzner_endpoint(region: &str) -> String {
    format!("https://{region}.your-objectstorage.com")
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

    #[test]
    fn hetzner_endpoint_format() {
        assert_eq!(
            hetzner_endpoint("fsn1"),
            "https://fsn1.your-objectstorage.com"
        );
    }
}
