use super::persistence::{
    atomic_write_bytes, fnv1a_64, normalize_path, path_from_bytes, path_to_bytes,
    read_regular_file_bounded_bytes, ByteCursor,
};
use super::{
    MAX_PATH_BYTES, MAX_RULE_CACHE_BYTES, MAX_RULE_CACHE_ENTRIES, RULE_CACHE_MAGIC,
    RULE_CACHE_VERSION,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

// =============================================================================
// Dedicated Dual Index 2: RuleProbeCache (rule-cache.bin)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RuleProbeEntry {
    mtime_ns: i64,
    rule_fingerprint: u64,
    matched_rule_index: Option<usize>,
}

/// Discardable binary cache for Tier 3 visual rule probe results (`child:`, `empty:`, `perm:rwx`).
/// Entries automatically miss when either directory `mtime_ns` or `rule_fingerprint` changes.
#[derive(Debug, Clone, Default)]
pub struct RuleProbeCache {
    entries: HashMap<PathBuf, RuleProbeEntry>,
}

impl RuleProbeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
    }

    /// Look up a cached Tier 3 probe result.
    /// Returns `Some(matched_rule_index)` only when both `mtime_ns` and `rule_fingerprint` match.
    pub fn get(&self, path: &Path, mtime_ns: i64, rule_fingerprint: u64) -> Option<Option<usize>> {
        let entry = self.entries.get(&normalize_path(path))?;
        if entry.mtime_ns == mtime_ns && entry.rule_fingerprint == rule_fingerprint {
            Some(entry.matched_rule_index)
        } else {
            None
        }
    }

    /// Insert or update a Tier 3 probe result for `(path, mtime_ns, rule_fingerprint)`.
    pub fn insert(
        &mut self,
        path: PathBuf,
        mtime_ns: i64,
        rule_fingerprint: u64,
        matched_rule_index: Option<usize>,
    ) {
        let norm_path = normalize_path(&path);
        if self.entries.len() >= MAX_RULE_CACHE_ENTRIES && !self.entries.contains_key(&norm_path) {
            self.entries.clear();
        }
        self.entries.insert(
            norm_path,
            RuleProbeEntry {
                mtime_ns,
                rule_fingerprint,
                matched_rule_index,
            },
        );
    }

    /// Atomically serialize this cache with a trailing FNV-1a checksum.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(32 + self.entries.len() * 48);
        buf.extend_from_slice(RULE_CACHE_MAGIC);
        buf.extend_from_slice(&RULE_CACHE_VERSION.to_le_bytes());

        let count = self.entries.len().min(MAX_RULE_CACHE_ENTRIES);
        buf.extend_from_slice(&(count as u32).to_le_bytes());

        for (entry_path, entry) in self.entries.iter().take(count) {
            let raw = path_to_bytes(entry_path);
            buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            buf.extend_from_slice(raw);
            buf.extend_from_slice(&entry.mtime_ns.to_le_bytes());
            buf.extend_from_slice(&entry.rule_fingerprint.to_le_bytes());
            match entry.matched_rule_index {
                Some(idx) => {
                    buf.push(1);
                    buf.extend_from_slice(&(idx as u64).to_le_bytes());
                }
                None => {
                    buf.push(0);
                }
            }
        }

        let checksum = fnv1a_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        atomic_write_bytes(path, &buf)
    }

    /// Load and verify a binary rule-probe cache.
    /// Returns `None` on missing file, truncation, invalid magic/version, or checksum mismatch.
    pub fn load_from(path: &Path) -> Option<Self> {
        let bytes = read_regular_file_bounded_bytes(path, MAX_RULE_CACHE_BYTES).ok()?;
        if bytes.len() < RULE_CACHE_MAGIC.len() + 8 {
            return None;
        }
        let payload_len = bytes.len() - 8;
        let (payload, trailer) = bytes.split_at(payload_len);
        let expected_checksum = u64::from_le_bytes(trailer.try_into().ok()?);
        if fnv1a_64(payload) != expected_checksum {
            return None;
        }

        let mut cur = ByteCursor::new(payload);
        if cur.read_exact(RULE_CACHE_MAGIC.len())? != RULE_CACHE_MAGIC {
            return None;
        }
        let version = cur.read_u32()?;
        if version != RULE_CACHE_VERSION {
            return None;
        }
        let count = cur.read_u32()? as usize;
        if count > MAX_RULE_CACHE_ENTRIES {
            return None;
        }

        let mut entries = HashMap::with_capacity(count.min(16_384));
        for _ in 0..count {
            let len = cur.read_u32()? as usize;
            if len == 0 || len > MAX_PATH_BYTES {
                return None;
            }
            let raw = cur.read_exact(len)?;
            let entry_path = path_from_bytes(raw);
            let mtime_ns = cur.read_i64()?;
            let rule_fingerprint = cur.read_u64()?;
            let matched_rule_index = match cur.read_u8()? {
                0 => None,
                1 => {
                    let idx_u64 = cur.read_u64()?;
                    Some(usize::try_from(idx_u64).ok()?)
                }
                _ => return None,
            };
            entries.insert(
                entry_path,
                RuleProbeEntry {
                    mtime_ns,
                    rule_fingerprint,
                    matched_rule_index,
                },
            );
        }

        if !cur.is_eof() {
            return None;
        }

        Some(Self { entries })
    }
}
