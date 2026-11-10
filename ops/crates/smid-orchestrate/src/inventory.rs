//! Vast.ai volume inventory.
//!
//! Run on the instance after attach: walks each persistent directory,
//! records (path, size, mtime) per file, and uploads JSON to Hetzner.
//! Comparing inventories across instance terminations confirms that
//! `/persistent` survived as expected — i.e. that no auto-cleanup leaked.

use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::volume::VolumeLayout;

/// Per-file metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    /// Path relative to the volume root.
    pub relative_path: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Last-modified time, in UTC. Best-effort — falls back to `started_at`
    /// if the OS does not return one.
    pub mtime: DateTime<Utc>,
}

/// Inventory for a single volume.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeInventory {
    /// vast.ai volume id (string).
    pub volume_id: String,
    /// vast.ai instance id at the moment of the scan.
    pub instance_id: String,
    /// Volume mount root (`/workspace` by default).
    pub root: PathBuf,
    /// When the scan started.
    pub started_at: DateTime<Utc>,
    /// When the scan finished.
    pub finished_at: DateTime<Utc>,
    /// Files under `/persistent`.
    pub persistent_files: Vec<FileEntry>,
    /// Total bytes under `/persistent`.
    pub persistent_total_bytes: u64,
}

impl VolumeInventory {
    /// Walk `layout.protected_paths()` and produce an inventory.
    ///
    /// Symlinks are followed but cycles are not detected — we trust the
    /// vast.ai persistent volume to be a regular filesystem.
    pub fn scan(
        layout: &VolumeLayout,
        volume_id: impl Into<String>,
        instance_id: impl Into<String>,
    ) -> Result<Self> {
        let started_at = Utc::now();
        let mut files = Vec::new();
        let mut total = 0u64;
        let persistent_root = layout.root.join("persistent");
        if persistent_root.exists() {
            walk(&persistent_root, &layout.root, &mut files, &mut total)?;
        }
        Ok(Self {
            volume_id: volume_id.into(),
            instance_id: instance_id.into(),
            root: layout.root.clone(),
            started_at,
            finished_at: Utc::now(),
            persistent_files: files,
            persistent_total_bytes: total,
        })
    }

    /// Object-store key under which a scan is recorded.
    pub fn storage_key(&self) -> String {
        format!(
            "inventory/{}/{}.json",
            self.volume_id,
            self.started_at.timestamp()
        )
    }
}

fn walk(dir: &Path, volume_root: &Path, out: &mut Vec<FileEntry>, total: &mut u64) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            walk(&path, volume_root, out, total)?;
        } else if meta.is_file() {
            let size = meta.len();
            *total += size;
            let mtime: DateTime<Utc> = meta
                .modified()
                .map(DateTime::<Utc>::from)
                .unwrap_or_else(|_| Utc::now());
            let rel = path
                .strip_prefix(volume_root)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            out.push(FileEntry {
                relative_path: rel,
                size_bytes: size,
                mtime,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn scan_captures_persistent_files() {
        let tmp = tempdir().unwrap();
        let root = tmp.path();
        let layout = VolumeLayout::new(root);
        fs::create_dir_all(layout.hf_cache()).unwrap();
        fs::create_dir_all(layout.toolkit()).unwrap();
        fs::create_dir_all(layout.smid_cache()).unwrap();
        fs::create_dir_all(layout.scratch_root()).unwrap();

        fs::write(layout.hf_cache().join("config.json"), b"{}").unwrap();
        fs::write(layout.toolkit().join("README"), b"cuda 12.6\n").unwrap();
        fs::write(layout.smid_cache().join("model.smid"), vec![0u8; 1024]).unwrap();
        // Scratch file should NOT appear.
        fs::write(layout.scratch_root().join("tmp.bin"), vec![0u8; 999]).unwrap();

        let inv = VolumeInventory::scan(&layout, "vol-1", "inst-1").unwrap();
        assert_eq!(inv.volume_id, "vol-1");
        assert_eq!(inv.persistent_files.len(), 3);

        let paths: Vec<String> = inv
            .persistent_files
            .iter()
            .map(|f| f.relative_path.clone())
            .collect();
        assert!(paths.iter().any(|p| p.ends_with("hf_cache/config.json")));
        assert!(paths.iter().any(|p| p.ends_with("toolkit/README")));
        assert!(paths.iter().any(|p| p.ends_with("smid_cache/model.smid")));
        assert!(!paths.iter().any(|p| p.contains("scratch")));
        assert!(inv.persistent_total_bytes >= 1024 + 10);
    }

    #[test]
    fn storage_key_uses_volume_id() {
        let tmp = tempdir().unwrap();
        let layout = VolumeLayout::new(tmp.path());
        std::fs::create_dir_all(layout.hf_cache()).unwrap();
        let inv = VolumeInventory::scan(&layout, "vol-42", "inst-1").unwrap();
        assert!(inv.storage_key().starts_with("inventory/vol-42/"));
        assert!(inv.storage_key().ends_with(".json"));
    }
}
