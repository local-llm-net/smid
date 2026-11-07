//! `BlobStore` trait and sled implementation.

use std::time::SystemTime;

use anyhow::Result;

/// Abstraction over the cache index.
///
/// `SledBlobStore` is the v0 implementation. `RedbBlobStore` is the escape hatch.
pub trait BlobStore: Send + Sync {
    /// Look up a blob by its content hash.
    fn get(&self, hash: &[u8; 32]) -> Result<Option<BlobRef>>;
    /// Insert a blob reference.
    fn put(&self, hash: &[u8; 32], blob: BlobRef) -> Result<()>;
    /// Compare-and-swap for concurrent dedup.
    fn cas(&self, hash: &[u8; 32], expect: Option<BlobRef>, new: BlobRef) -> Result<bool>;
}

/// Where a blob lives.
#[derive(Debug, Clone, PartialEq)]
pub enum BlobRef {
    /// Hot tier: local filesystem.
    Local {
        /// Path on local disk.
        path: std::path::PathBuf,
        /// Size in bytes.
        size: u64,
        /// Last modification time.
        mtime: SystemTime,
    },
    /// Cold tier: object storage (or other object store).
    Remote {
        /// Presigned URL or s3-style path.
        url: String,
        /// Size in bytes.
        size: u64,
    },
    /// Another process is computing this artifact.
    InFlight {
        /// When the computation started.
        since: SystemTime,
    },
}
