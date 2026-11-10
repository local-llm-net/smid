//! Vast.ai volume layout convention.
//!
//! We pay for storage on attached vast.ai volumes, so the orchestrator
//! is strict about what may be auto-deleted:
//!
//! ```text
//! /persistent/
//!     hf_cache/      ← HuggingFace weights, never auto-deleted
//!     toolkit/       ← CUDA toolkit / pinned env, never auto-deleted
//!     smid_cache/    ← compiled smid artefacts to reuse across runs
//! /scratch/          ← per-run temp; wiped on every instance teardown
//! ```
//!
//! Only `/scratch` is wiped by the orchestrator. `/persistent` is left
//! alone unless the user explicitly runs `smid storage gc --confirm`.

use std::path::{Path, PathBuf};

/// Default mount point for the vast.ai persistent volume.
pub const DEFAULT_VOLUME_ROOT: &str = "/workspace";

/// Subdirectories under the volume root. The orchestrator creates any
/// missing directories at instance start.
#[derive(Debug, Clone)]
pub struct VolumeLayout {
    /// Volume mount point (e.g. `/workspace` on vast.ai).
    pub root: PathBuf,
}

impl VolumeLayout {
    /// Build a layout rooted at `root`.
    pub fn new<P: Into<PathBuf>>(root: P) -> Self {
        Self { root: root.into() }
    }

    /// Default vast.ai mount.
    pub fn default_vastai() -> Self {
        Self::new(DEFAULT_VOLUME_ROOT)
    }

    /// HuggingFace cache directory (persistent).
    pub fn hf_cache(&self) -> PathBuf {
        self.root.join("persistent/hf_cache")
    }

    /// CUDA toolkit / pinned env directory (persistent).
    pub fn toolkit(&self) -> PathBuf {
        self.root.join("persistent/toolkit")
    }

    /// smid build cache (persistent).
    pub fn smid_cache(&self) -> PathBuf {
        self.root.join("persistent/smid_cache")
    }

    /// Scratch directory (volatile, wiped on teardown).
    pub fn scratch_root(&self) -> PathBuf {
        self.root.join("scratch")
    }

    /// All directories the orchestrator may write to. Used by the
    /// instance-side bootstrap to `mkdir -p` them on first boot.
    pub fn all_directories(&self) -> Vec<PathBuf> {
        vec![
            self.hf_cache(),
            self.toolkit(),
            self.smid_cache(),
            self.scratch_root(),
        ]
    }

    /// Paths that must NEVER be passed to a recursive delete. Exposed
    /// so the `smid storage gc` command can defend against typos.
    pub fn protected_paths(&self) -> Vec<PathBuf> {
        vec![
            self.root.join("persistent"),
            self.hf_cache(),
            self.toolkit(),
            self.smid_cache(),
        ]
    }
}

/// A scratch directory unique to one run; teardown deletes it.
#[derive(Debug, Clone)]
pub struct ScratchDir {
    /// Absolute path on the instance.
    pub path: PathBuf,
}

impl ScratchDir {
    /// Build a per-run scratch dir under `layout.scratch_root()`.
    pub fn for_run(layout: &VolumeLayout, run_id: &str) -> Self {
        Self {
            path: layout.scratch_root().join(run_id),
        }
    }

    /// Refuse to act on a path that overlaps a protected directory.
    pub fn check_safe_to_delete(&self, layout: &VolumeLayout) -> Result<(), String> {
        for guarded in layout.protected_paths() {
            if path_is_within(&self.path, &guarded) {
                return Err(format!(
                    "refusing to delete scratch path {:?}: overlaps protected {:?}",
                    self.path, guarded
                ));
            }
        }
        Ok(())
    }
}

fn path_is_within(candidate: &Path, ancestor: &Path) -> bool {
    candidate.starts_with(ancestor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_paths_under_root() {
        let l = VolumeLayout::new("/workspace");
        assert_eq!(l.hf_cache(), Path::new("/workspace/persistent/hf_cache"));
        assert_eq!(l.toolkit(), Path::new("/workspace/persistent/toolkit"));
        assert_eq!(
            l.smid_cache(),
            Path::new("/workspace/persistent/smid_cache")
        );
        assert_eq!(l.scratch_root(), Path::new("/workspace/scratch"));
    }

    #[test]
    fn scratch_inside_root_is_safe() {
        let l = VolumeLayout::new("/workspace");
        let s = ScratchDir::for_run(&l, "r1");
        s.check_safe_to_delete(&l).unwrap();
        assert_eq!(s.path, Path::new("/workspace/scratch/r1"));
    }

    #[test]
    fn scratch_overlapping_persistent_is_rejected() {
        let l = VolumeLayout::new("/workspace");
        // Pathologically-crafted scratch dir lands inside /persistent.
        let bad = ScratchDir {
            path: PathBuf::from("/workspace/persistent/hf_cache"),
        };
        let err = bad.check_safe_to_delete(&l).unwrap_err();
        assert!(err.contains("refusing to delete"));
    }

    #[test]
    fn protected_paths_cover_persistent_tree() {
        let l = VolumeLayout::new("/workspace");
        let protected = l.protected_paths();
        assert!(protected
            .iter()
            .any(|p| p == &PathBuf::from("/workspace/persistent")));
        assert!(protected.iter().any(|p| p == &l.hf_cache()));
    }
}
