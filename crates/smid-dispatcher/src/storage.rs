//! Analysis-bundle CDN: R2 (S3-compatible) upload / download.
//!
//! Large analysis bundles are stored on R2 by content hash. The dispatcher
//! pulls them on demand and caches them locally via `BlobStore`.

use anyhow::Result;
use aws_sdk_s3::{Client, Config};
use aws_smithy_types::byte_stream::ByteStream;
use smid_cache::{BlobRef, BlobStore};

/// CDN backend for analysis bundles.
pub trait BundleCdn: Send + Sync {
    /// Upload bundle bytes to the CDN, keyed by content hash.
    fn upload(
        &self,
        hash: [u8; 32],
        data: Vec<u8>,
    ) -> impl std::future::Future<Output = Result<String>> + Send;

    /// Download bundle bytes from the CDN.
    ///
    /// Returns the bytes and a presigned URL (or s3-style path) for logging.
    fn download(
        &self,
        hash: [u8; 32],
    ) -> impl std::future::Future<Output = Result<(Vec<u8>, String)>> + Send;
}

/// R2-backed CDN client.
///
/// Configured via standard AWS environment variables:
/// - `AWS_ACCESS_KEY_ID`
/// - `AWS_SECRET_ACCESS_KEY`
/// - `AWS_ENDPOINT_URL` (R2 endpoint, e.g. `https://<account>.r2.cloudflarestorage.com`)
/// - `SMID_R2_BUCKET` (bucket name, default: `smid-bundles`)
#[derive(Debug, Clone)]
pub struct R2Cdn {
    client: Client,
    bucket: String,
}

impl R2Cdn {
    /// Create an `R2Cdn` from an AWS SDK `Config`.
    pub fn new(config: &Config, bucket: impl Into<String>) -> Self {
        let client = Client::from_conf(config.clone());
        Self {
            client,
            bucket: bucket.into(),
        }
    }

    /// Build `R2Cdn` from environment with an explicit endpoint.
    ///
    /// `endpoint` is the full R2 S3-compatible URL.
    pub async fn from_env(endpoint: &str, bucket: impl Into<String>) -> Result<Self> {
        let sdk_config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .endpoint_url(endpoint)
            .load()
            .await;
        Ok(Self::new(
            &aws_sdk_s3::config::Builder::from(&sdk_config,
            )
            .force_path_style(true)
            .build(),
            bucket,
        ))
    }

    /// Content-addressed S3 key for a blake3 hash.
    fn hash_to_key(hash: &[u8; 32]) -> String {
        let hex = blake3::Hash::from_bytes(*hash).to_hex().to_string();
        format!("bundles/{}/{}", &hex[..2], hex)
    }
}

impl BundleCdn for R2Cdn {
    async fn upload(
        &self,
        hash: [u8; 32],
        data: Vec<u8>,
    ) -> Result<String> {
        let key = Self::hash_to_key(&hash);
        let stream = ByteStream::from(data);
        self.client
            .put_object()
            .bucket(&self.bucket)
            .key(&key)
            .body(stream)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("R2 upload failed: {}", e))?;

        tracing::info!("uploaded bundle {} to R2 bucket {}", key, self.bucket);
        Ok(key)
    }

    async fn download(
        &self,
        hash: [u8; 32],
    ) -> Result<(Vec<u8>, String)> {
        let key = Self::hash_to_key(&hash);
        let resp = self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(&key)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("R2 download failed: {}", e))?;

        let data = resp
            .body
            .collect()
            .await
            .map_err(|e| anyhow::anyhow!("R2 body collect failed: {}", e))?
            .into_bytes()
            .to_vec();

        tracing::info!(
            "downloaded bundle {} from R2 ({} bytes)",
            key,
            data.len()
        );
        Ok((data, key))
    }
}

/// Local cache layer on top of a CDN.
///
/// Checks `BlobStore` first; if the bundle is local, returns it directly.
/// If the bundle is remote (or missing), downloads from CDN, writes to
/// `cache_dir`, and updates `BlobStore`.
pub struct CachedBundleCdn<C: BundleCdn, S: BlobStore> {
    cdn: C,
    store: S,
    cache_dir: std::path::PathBuf,
}

impl<C: BundleCdn, S: BlobStore> CachedBundleCdn<C, S> {
    /// Create a cached CDN wrapper.
    pub fn new(
        cdn: C,
        store: S,
        cache_dir: impl Into<std::path::PathBuf>,
    ) -> Self {
        Self {
            cdn,
            store,
            cache_dir: cache_dir.into(),
        }
    }

    /// Get bundle bytes, using the local cache when possible.
    pub async fn get(
        &self,
        hash: [u8; 32],
    ) -> Result<Vec<u8>> {
        // 1. Check BlobStore index.
        if let Some(blob) = self.store.get(&hash)? {
            match blob {
                BlobRef::Local { path, .. } if path.exists() => {
                    tracing::info!("bundle cache hit: {}", path.display());
                    return Ok(std::fs::read(&path)?);
                }
                BlobRef::Remote { url, .. } => {
                    tracing::info!("bundle remote hit: {}", url);
                }
                _ => {}
            }
        }

        // 2. Download from CDN.
        let (data, _url) = self.cdn.download(hash).await?;

        // 3. Write to local cache.
        let hex = blake3::Hash::from_bytes(hash).to_hex().to_string();
        let cache_path = self.cache_dir.join(&hex[..2]).join(&hex);
        if let Some(parent) = cache_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&cache_path, &data)?;

        // 4. Update BlobStore.
        let blob = BlobRef::Local {
            path: cache_path.clone(),
            size: data.len() as u64,
            mtime: std::time::SystemTime::now(),
        };
        self.store.put(&hash, blob)?;

        Ok(data)
    }

    /// Upload bundle bytes to CDN and update the local cache.
    pub async fn put(
        &self,
        hash: [u8; 32],
        data: Vec<u8>,
    ) -> Result<String> {
        // 1. Write to local cache first.
        let hex = blake3::Hash::from_bytes(hash).to_hex().to_string();
        let cache_path = self.cache_dir.join(&hex[..2]).join(&hex);
        if let Some(parent) = cache_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&cache_path, &data)?;

        let blob = BlobRef::Local {
            path: cache_path.clone(),
            size: data.len() as u64,
            mtime: std::time::SystemTime::now(),
        };
        self.store.put(&hash, blob)?;

        // 2. Upload to CDN.
        let key = self.cdn.upload(hash, data).await?;

        // 3. Update BlobStore to remote (so other nodes know it's on R2).
        let remote = BlobRef::Remote {
            url: key.clone(),
            size: cache_path.metadata()?.len(),
        };
        self.store.put(&hash, remote)?;

        Ok(key)
    }
}

/// A no-op CDN for tests and offline mode.
#[derive(Debug, Clone)]
pub struct NoopCdn;

impl BundleCdn for NoopCdn {
    async fn upload(
        &self,
        _hash: [u8; 32],
        _data: Vec<u8>,
    ) -> Result<String> {
        anyhow::bail!("NoopCdn: upload not available in offline mode")
    }

    async fn download(
        &self,
        _hash: [u8; 32],
    ) -> Result<(Vec<u8>, String)> {
        anyhow::bail!("NoopCdn: download not available in offline mode")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_cache::SledBlobStore;

    #[tokio::test]
    async fn cached_cdn_local_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().join("cache");
        let db_dir = tmp.path().join("db");
        let store = SledBlobStore::open(&db_dir).unwrap();
        let cdn = NoopCdn;
        let cached = CachedBundleCdn::new(cdn, store, &cache_dir);

        let hash = [0xabu8; 32];
        let data = b"test bundle data".to_vec();

        // Put writes to local cache (NoopCdn upload fails, so we skip that part).
        let cache_path = cache_dir
            .join("ab")
            .join("abababababababababababababababababababababababababababababababab");
        std::fs::create_dir_all(cache_path.parent().unwrap()).unwrap();
        std::fs::write(&cache_path, &data).unwrap();
        let blob = BlobRef::Local {
            path: cache_path.clone(),
            size: data.len() as u64,
            mtime: std::time::SystemTime::now(),
        };
        cached.store.put(&hash, blob).unwrap();

        // Get should read from local cache.
        let got = cached.get(hash).await.unwrap();
        assert_eq!(got, data);
    }

    #[test]
    fn hash_to_key_format() {
        let hash = [0xabu8; 32];
        let key = R2Cdn::hash_to_key(&hash);
        assert!(key.starts_with("bundles/ab/"));
        assert_eq!(key.len(), 11 + 64); // "bundles/ab/" + 64 hex chars
    }
}
