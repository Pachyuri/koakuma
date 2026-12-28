//! Flat-arena background metadata indexer, mutation replay, path marks, and rule probe cache.

mod manager;
mod marks;
mod mutations;
mod persistence;
mod rule_cache;
mod snapshot;

use persistence::{fnv1a_update, normalize_path, path_to_bytes};
use std::path::PathBuf;

pub use manager::{IndexManager, MutationOp};
pub use marks::PathMarksIndex;
pub use persistence::{load_snapshot_from_path, save_snapshot_to_path};
pub use rule_cache::RuleProbeCache;
pub use snapshot::{CompactIndexRecord, IndexSnapshot, IndexedEntry};

/// Default entry-count limit (`0` = unlimited, bounded only by `MAX_INDEX_CACHE_BYTES` and `u32`
/// arena offsets).
pub const DEFAULT_MAX_INDEX_ENTRIES: usize = 0;

/// Hard ceiling on entries retained in the Tier 3 rule-probe cache.
pub const MAX_RULE_CACHE_ENTRIES: usize = 200_000;

pub(super) const INDEX_CACHE_MAGIC: &[u8; 8] = b"PACHIDX1";
pub(super) const INDEX_CACHE_VERSION: u32 = 2;
pub(super) const MAX_INDEX_ROOTS: usize = 1024;
pub(super) const MAX_PATH_BYTES: usize = 65_536;
pub(super) const MAX_INDEX_CACHE_BYTES: u64 = 256 * 1024 * 1024;

pub(super) const RULE_CACHE_MAGIC: &[u8; 8] = b"PACHRUL1";
pub(super) const RULE_CACHE_VERSION: u32 = 1;
pub(super) const MAX_RULE_CACHE_BYTES: u64 = 64 * 1024 * 1024;

pub(super) const MARKS_FILE_VERSION: u32 = 1;
pub(super) const MAX_MARKS_FILE_BYTES: u64 = 16 * 1024 * 1024;
pub(super) const MAX_MUTATION_LOG_LEN: usize = 16_384;
pub(super) const MAX_REPLAY_WALK_ENTRIES: usize = 8_192;

pub(super) const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub(super) const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Hint the platform C allocator (glibc on Linux) to release free heap memory back to the OS.
pub fn trim_allocator_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: glibc `malloc_trim(0)` is thread-safe and releases free top-of-heap
    // memory from malloc arenas back to the OS.
    unsafe {
        extern "C" {
            fn malloc_trim(pad: usize) -> libc::c_int;
        }
        let _ = malloc_trim(0);
    }
}

/// Traversal policy governing which subtrees, priorities, capacity, and depths are covered
/// by an index snapshot.
///
/// Defaults are policy-agnostic (`exclude_dirs` and `deprioritize_dirs` are empty,
/// `max_index_entries = 0` for unlimited).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexPolicy {
    pub roots: Vec<PathBuf>,
    pub exclude_dirs: Vec<String>,
    /// Policy-driven directory names visited last during BFS rebuilds.
    pub deprioritize_dirs: Vec<String>,
    pub max_depth: usize,
    /// Maximum entry count retained in a snapshot (`0` = unlimited, bounded only by
    /// `MAX_INDEX_CACHE_BYTES` and `u32` arena bounds).
    pub max_index_entries: usize,
}

impl Default for IndexPolicy {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            exclude_dirs: Vec::new(),
            deprioritize_dirs: Vec::new(),
            max_depth: 8,
            max_index_entries: DEFAULT_MAX_INDEX_ENTRIES,
        }
    }
}

impl IndexPolicy {
    /// Stable 64-bit FNV-1a fingerprint over normalized roots, exclude/deprioritize lists,
    /// `max_depth`, and `max_index_entries`.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV1A_OFFSET_BASIS;
        hash = fnv1a_update(hash, b"PACHPOL2");
        hash = fnv1a_update(hash, &(self.max_depth as u64).to_le_bytes());
        hash = fnv1a_update(hash, &(self.max_index_entries as u64).to_le_bytes());

        let mut root_bytes: Vec<Vec<u8>> = self
            .roots
            .iter()
            .map(|r| path_to_bytes(&normalize_path(r)).to_vec())
            .collect();
        root_bytes.sort();
        root_bytes.dedup();
        hash = fnv1a_update(hash, &(root_bytes.len() as u64).to_le_bytes());
        for bytes in &root_bytes {
            hash = fnv1a_update(hash, &(bytes.len() as u64).to_le_bytes());
            hash = fnv1a_update(hash, bytes);
        }

        let mut excludes: Vec<&str> = self.exclude_dirs.iter().map(String::as_str).collect();
        excludes.sort_unstable();
        excludes.dedup();
        hash = fnv1a_update(hash, &(excludes.len() as u64).to_le_bytes());
        for dir in excludes {
            hash = fnv1a_update(hash, &(dir.len() as u64).to_le_bytes());
            hash = fnv1a_update(hash, dir.as_bytes());
        }

        let mut deprioritized: Vec<&str> =
            self.deprioritize_dirs.iter().map(String::as_str).collect();
        deprioritized.sort_unstable();
        deprioritized.dedup();
        hash = fnv1a_update(hash, &(deprioritized.len() as u64).to_le_bytes());
        for dir in deprioritized {
            hash = fnv1a_update(hash, &(dir.len() as u64).to_le_bytes());
            hash = fnv1a_update(hash, dir.as_bytes());
        }

        hash
    }
}

#[cfg(test)]
mod tests;
