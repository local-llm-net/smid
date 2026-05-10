//! Sled-based implementation of `BlobStore`.

use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::store::{BlobRef, BlobStore};

/// A `BlobStore` backed by sled.
pub struct SledBlobStore {
    db: sled::Db,
}

impl SledBlobStore {
    /// Open or create a sled database at the given path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db = sled::open(path)?;
        Ok(Self { db })
    }
}

impl BlobStore for SledBlobStore {
    fn get(&self, hash: &[u8; 32]) -> Result<Option<BlobRef>> {
        let key = hash_to_key(hash);
        match self.db.get(&key)? {
            Some(bytes) => {
                let record: BlobRecord = serde_json::from_slice(&bytes)?;
                Ok(Some(record.into()))
            }
            None => Ok(None),
        }
    }

    fn put(&self, hash: &[u8; 32], blob: BlobRef) -> Result<()> {
        let key = hash_to_key(hash);
        let record = BlobRecord::from(blob);
        let bytes = serde_json::to_vec(&record)?;
        self.db.insert(key, bytes)?;
        self.db.flush()?;
        Ok(())
    }

    fn cas(&self, hash: &[u8; 32], expect: Option<BlobRef>, new: BlobRef) -> Result<bool> {
        let key = hash_to_key(hash);
        let old_bytes = expect.map(|blob| {
            let record = BlobRecord::from(blob);
            serde_json::to_vec(&record).unwrap()
        });
        let new_record = BlobRecord::from(new);
        let new_bytes = serde_json::to_vec(&new_record)?;
        let result = self
            .db
            .compare_and_swap(&key, old_bytes.as_deref(), Some(new_bytes))?;
        match result {
            Ok(()) => {
                self.db.flush()?;
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }
}

fn hash_to_key(hash: &[u8; 32]) -> String {
    blake3::Hash::from_bytes(*hash).to_hex().to_string()
}

/// Serializable representation of a `BlobRef` for sled storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum BlobRecord {
    Local {
        path: String,
        size: u64,
        mtime_secs: i64,
        mtime_nanos: u32,
    },
    Remote {
        url: String,
        size: u64,
    },
    InFlight {
        since_secs: i64,
        since_nanos: u32,
    },
}

impl From<BlobRef> for BlobRecord {
    fn from(value: BlobRef) -> Self {
        match value {
            BlobRef::Local { path, size, mtime } => {
                let dur = mtime
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                BlobRecord::Local {
                    path: path.to_string_lossy().into_owned(),
                    size,
                    mtime_secs: dur.as_secs() as i64,
                    mtime_nanos: dur.subsec_nanos(),
                }
            }
            BlobRef::Remote { url, size } => BlobRecord::Remote { url, size },
            BlobRef::InFlight { since } => {
                let dur = since
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                BlobRecord::InFlight {
                    since_secs: dur.as_secs() as i64,
                    since_nanos: dur.subsec_nanos(),
                }
            }
        }
    }
}

impl From<BlobRecord> for BlobRef {
    fn from(value: BlobRecord) -> Self {
        match value {
            BlobRecord::Local {
                path,
                size,
                mtime_secs,
                mtime_nanos,
            } => BlobRef::Local {
                path: std::path::PathBuf::from(path),
                size,
                mtime: std::time::UNIX_EPOCH
                    + std::time::Duration::new(mtime_secs as u64, mtime_nanos),
            },
            BlobRecord::Remote { url, size } => BlobRef::Remote { url, size },
            BlobRecord::InFlight {
                since_secs,
                since_nanos,
            } => BlobRef::InFlight {
                since: std::time::UNIX_EPOCH
                    + std::time::Duration::new(since_secs as u64, since_nanos),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    #[test]
    fn sled_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let store = SledBlobStore::open(tmp.path()).unwrap();
        let hash = [0xabu8; 32];
        let blob = BlobRef::Local {
            path: std::path::PathBuf::from("/tmp/test.bin"),
            size: 1024,
            mtime: SystemTime::now(),
        };
        store.put(&hash, blob.clone()).unwrap();
        let got = store.get(&hash).unwrap().unwrap();
        assert_eq!(got, blob);
    }

    #[test]
    fn sled_cas_success() {
        let tmp = tempfile::tempdir().unwrap();
        let store = SledBlobStore::open(tmp.path()).unwrap();
        let hash = [0xabu8; 32];
        let blob = BlobRef::Local {
            path: std::path::PathBuf::from("/tmp/test.bin"),
            size: 1024,
            mtime: SystemTime::now(),
        };
        assert!(store.cas(&hash, None, blob.clone()).unwrap());
        let got = store.get(&hash).unwrap().unwrap();
        assert_eq!(got, blob);
    }

    #[test]
    fn sled_cas_fail() {
        let tmp = tempfile::tempdir().unwrap();
        let store = SledBlobStore::open(tmp.path()).unwrap();
        let hash = [0xabu8; 32];
        let blob1 = BlobRef::Local {
            path: std::path::PathBuf::from("/tmp/test1.bin"),
            size: 1024,
            mtime: SystemTime::now(),
        };
        let blob2 = BlobRef::Local {
            path: std::path::PathBuf::from("/tmp/test2.bin"),
            size: 2048,
            mtime: SystemTime::now(),
        };
        store.put(&hash, blob1.clone()).unwrap();
        assert!(!store.cas(&hash, None, blob2.clone()).unwrap());
    }
}
