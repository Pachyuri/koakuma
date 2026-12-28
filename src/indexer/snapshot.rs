use super::persistence::{
    lower_basename, path_from_bytes, path_ref_from_bytes, path_to_bytes, secs_to_system_time,
    system_time_to_secs,
};
use super::MAX_INDEX_CACHE_BYTES;
use crate::matcher::{EntryMeta, FileKind};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

// =============================================================================
// Compact Metadata Structures & Flat Arena Snapshot
// =============================================================================

/// Fixed-size metadata record indexing into [`IndexSnapshot`]'s contiguous byte arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactIndexRecord {
    pub path_off: u32,
    pub path_len: u32,
    pub name_off: u32,
    pub name_len: u32,
    pub size: u64,
    pub modified_secs: i64,
    pub kind: FileKind,
    pub has_modified: bool,
}

impl CompactIndexRecord {
    #[inline]
    pub fn modified_secs(&self) -> Option<i64> {
        self.has_modified.then_some(self.modified_secs)
    }

    #[inline]
    pub fn modified(&self) -> Option<SystemTime> {
        self.modified_secs().and_then(secs_to_system_time)
    }
}

/// Owned metadata record for mutation overlays, tests, and materialized snapshot entries.
/// `path` preserves raw `OsStr` bytes on Unix so non-UTF-8 paths are never corrupted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedEntry {
    pub path: PathBuf,
    pub name_lower: String,
    pub kind: FileKind,
    pub size: u64,
    pub modified_secs: Option<i64>,
}

impl IndexedEntry {
    pub fn from_metadata(path: PathBuf, meta: &fs::Metadata) -> Self {
        let kind = FileKind::from_file_type(&meta.file_type());
        let size = if kind == FileKind::Dir { 0 } else { meta.len() };
        let modified_secs = meta.modified().ok().map(system_time_to_secs);
        let name_lower = lower_basename(&path);
        Self {
            path,
            name_lower,
            kind,
            size,
            modified_secs,
        }
    }

    pub fn to_entry_meta(&self, root: &Path) -> EntryMeta {
        let modified = self.modified_secs.and_then(secs_to_system_time);
        EntryMeta::from_snapshot(
            self.path.clone(),
            Some(root),
            self.kind,
            self.size,
            modified,
        )
    }
}

/// Immutable, published metadata snapshot backed by contiguous flat byte arenas.
#[derive(Debug, Clone)]
pub struct IndexSnapshot {
    pub policy_fingerprint: u64,
    pub roots: Vec<PathBuf>,
    pub(super) path_arena: Vec<u8>,
    pub(super) name_lower_arena: Vec<u8>,
    pub(super) records: Vec<CompactIndexRecord>,
    pub had_errors: bool,
    pub truncated: bool,
    pub built_at_secs: u64,
}

impl IndexSnapshot {
    /// Construct an empty snapshot with no indexed entries.
    pub fn empty(
        policy_fingerprint: u64,
        roots: Vec<PathBuf>,
        had_errors: bool,
        truncated: bool,
        built_at_secs: u64,
    ) -> Self {
        Self {
            policy_fingerprint,
            roots,
            path_arena: Vec::new(),
            name_lower_arena: Vec::new(),
            records: Vec::new(),
            had_errors,
            truncated,
            built_at_secs,
        }
    }

    /// Build a compacted flat-arena snapshot from a slice of owned [`IndexedEntry`] records.
    pub fn from_entries(
        policy_fingerprint: u64,
        roots: Vec<PathBuf>,
        entries: &[IndexedEntry],
        had_errors: bool,
        truncated: bool,
        built_at_secs: u64,
    ) -> Self {
        let total_path_bytes: usize = entries.iter().map(|e| path_to_bytes(&e.path).len()).sum();
        let total_name_bytes: usize = entries.iter().map(|e| e.name_lower.len()).sum();
        let max_records_in_budget =
            (MAX_INDEX_CACHE_BYTES as usize) / std::mem::size_of::<CompactIndexRecord>();
        let mut builder = IndexSnapshotBuilder::with_capacity_and_limit(
            entries.len().min(max_records_in_budget),
            total_path_bytes.min(MAX_INDEX_CACHE_BYTES as usize),
            total_name_bytes.min(MAX_INDEX_CACHE_BYTES as usize),
            0,
        );
        let mut was_truncated = truncated;
        let mut errs = had_errors;
        for entry in entries {
            if !builder.try_push_raw(
                path_to_bytes(&entry.path),
                &entry.name_lower,
                entry.kind,
                entry.size,
                entry.modified_secs,
            ) {
                was_truncated = true;
                errs = true;
                break;
            }
        }
        builder.finish(
            policy_fingerprint,
            roots,
            errs,
            was_truncated,
            built_at_secs,
        )
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[inline]
    pub fn records(&self) -> &[CompactIndexRecord] {
        &self.records
    }

    #[inline]
    pub fn record_at(&self, idx: usize) -> Option<&CompactIndexRecord> {
        self.records.get(idx)
    }

    /// Zero-copy slice of raw path bytes for record `idx` (preserves raw Unix `OsStr` bytes).
    #[inline]
    pub fn get_path_bytes(&self, idx: usize) -> &[u8] {
        let rec = &self.records[idx];
        let start = rec.path_off as usize;
        let end = start + rec.path_len as usize;
        &self.path_arena[start..end]
    }

    /// Zero-copy borrowed [`Path`] referencing the flat `path_arena`.
    #[inline]
    pub fn get_path(&self, idx: usize) -> &Path {
        path_ref_from_bytes(self.get_path_bytes(idx))
    }

    /// Zero-copy borrowed lowercase UTF-8 filename referencing `name_lower_arena`.
    #[inline]
    pub fn get_name_lower(&self, idx: usize) -> &str {
        let rec = &self.records[idx];
        let start = rec.name_off as usize;
        let end = start + rec.name_len as usize;
        std::str::from_utf8(&self.name_lower_arena[start..end]).unwrap_or("")
    }

    /// Materialize an owned [`EntryMeta`] for record `idx` relative to `root`.
    pub fn get_entry_meta(&self, idx: usize, root: &Path) -> EntryMeta {
        let rec = &self.records[idx];
        let path = self.get_path(idx);
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        let (rel_path, depth) = match path.strip_prefix(root) {
            Ok(rel) => (Some(rel.to_path_buf()), rel.components().count()),
            Err(_) => (None, 0),
        };
        EntryMeta {
            path: path.to_path_buf(),
            rel_path,
            name,
            name_lower: self.get_name_lower(idx).to_string(),
            kind: rec.kind,
            size: rec.size,
            modified: rec.modified(),
            depth,
        }
    }

    /// Materialize an owned [`IndexedEntry`] for record `idx`.
    pub fn get_indexed_entry(&self, idx: usize) -> IndexedEntry {
        let rec = &self.records[idx];
        IndexedEntry {
            path: path_from_bytes(self.get_path_bytes(idx)),
            name_lower: self.get_name_lower(idx).to_string(),
            kind: rec.kind,
            size: rec.size,
            modified_secs: rec.modified_secs(),
        }
    }

    /// Materialize all entries as owned [`IndexedEntry`] records (primarily for tests/diagnostics).
    pub fn to_entries(&self) -> Vec<IndexedEntry> {
        (0..self.records.len())
            .map(|i| self.get_indexed_entry(i))
            .collect()
    }

    /// Approximate total heap bytes retained by the three flat arena buffers.
    pub fn estimated_heap_bytes(&self) -> usize {
        self.path_arena.capacity()
            + self.name_lower_arena.capacity()
            + self.records.capacity() * std::mem::size_of::<CompactIndexRecord>()
    }
}

pub(super) struct IndexSnapshotBuilder {
    path_arena: Vec<u8>,
    name_lower_arena: Vec<u8>,
    records: Vec<CompactIndexRecord>,
    /// Explicit entry limit (`0` = unlimited, bounded only by `MAX_INDEX_CACHE_BYTES` and `u32`).
    max_entries: usize,
}

impl IndexSnapshotBuilder {
    pub(super) fn with_limit(max_entries: usize) -> Self {
        Self {
            path_arena: Vec::new(),
            name_lower_arena: Vec::new(),
            records: Vec::new(),
            max_entries,
        }
    }

    pub(super) fn with_capacity_and_limit(
        entry_cap: usize,
        path_bytes_cap: usize,
        name_bytes_cap: usize,
        max_entries: usize,
    ) -> Self {
        Self {
            path_arena: Vec::with_capacity(path_bytes_cap),
            name_lower_arena: Vec::with_capacity(name_bytes_cap),
            records: Vec::with_capacity(entry_cap),
            max_entries,
        }
    }

    #[cfg(test)]
    pub(super) fn with_capacity(
        entry_cap: usize,
        path_bytes_cap: usize,
        name_bytes_cap: usize,
    ) -> Self {
        Self::with_capacity_and_limit(entry_cap, path_bytes_cap, name_bytes_cap, 0)
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub(super) fn path_bytes(&self, idx: usize) -> &[u8] {
        let rec = &self.records[idx];
        let start = rec.path_off as usize;
        let end = start + rec.path_len as usize;
        &self.path_arena[start..end]
    }

    pub(super) fn try_push_raw(
        &mut self,
        path_bytes: &[u8],
        name_lower: &str,
        kind: FileKind,
        size: u64,
        modified_secs: Option<i64>,
    ) -> bool {
        if self.max_entries > 0 && self.records.len() >= self.max_entries {
            return false;
        }
        if u32::try_from(self.records.len().saturating_add(1)).is_err() {
            return false;
        }
        let Ok(path_off) = u32::try_from(self.path_arena.len()) else {
            return false;
        };
        let Ok(path_len) = u32::try_from(path_bytes.len()) else {
            return false;
        };
        if path_off.checked_add(path_len).is_none() {
            return false;
        }
        let name_bytes = name_lower.as_bytes();
        let Ok(name_off) = u32::try_from(self.name_lower_arena.len()) else {
            return false;
        };
        let Ok(name_len) = u32::try_from(name_bytes.len()) else {
            return false;
        };
        if name_off.checked_add(name_len).is_none() {
            return false;
        }
        let next_mem_bytes = (self.path_arena.len() as u64)
            .saturating_add(path_bytes.len() as u64)
            .saturating_add(self.name_lower_arena.len() as u64)
            .saturating_add(name_bytes.len() as u64)
            .saturating_add(
                ((self.records.len() + 1) as u64)
                    .saturating_mul(std::mem::size_of::<CompactIndexRecord>() as u64),
            );
        if next_mem_bytes > MAX_INDEX_CACHE_BYTES {
            return false;
        }

        self.path_arena.extend_from_slice(path_bytes);
        self.name_lower_arena.extend_from_slice(name_bytes);
        self.records.push(CompactIndexRecord {
            path_off,
            path_len,
            name_off,
            name_len,
            size,
            modified_secs: modified_secs.unwrap_or(0),
            kind,
            has_modified: modified_secs.is_some(),
        });
        true
    }

    pub(super) fn update_record_meta(
        &mut self,
        idx: usize,
        kind: FileKind,
        size: u64,
        modified_secs: Option<i64>,
    ) {
        let rec = &mut self.records[idx];
        rec.kind = kind;
        rec.size = size;
        rec.modified_secs = modified_secs.unwrap_or(0);
        rec.has_modified = modified_secs.is_some();
    }

    pub(super) fn finish(
        mut self,
        policy_fingerprint: u64,
        roots: Vec<PathBuf>,
        had_errors: bool,
        truncated: bool,
        built_at_secs: u64,
    ) -> IndexSnapshot {
        self.path_arena.shrink_to_fit();
        self.name_lower_arena.shrink_to_fit();
        self.records.shrink_to_fit();
        IndexSnapshot {
            policy_fingerprint,
            roots,
            path_arena: self.path_arena,
            name_lower_arena: self.name_lower_arena,
            records: self.records,
            had_errors,
            truncated,
            built_at_secs,
        }
    }
}
