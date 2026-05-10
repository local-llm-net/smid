//! Helpers for blob references.

use anyhow::Result;

/// Compute the blake3 hash of bytes.
pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
    blake3::hash(bytes).into()
}

/// Verify that a file matches its expected hash.
pub fn verify_file(path: &std::path::Path, expected: [u8; 32]) -> Result<bool> {
    let bytes = std::fs::read(path)?;
    Ok(hash_bytes(&bytes) == expected)
}
