use super::snapshot::{CompactIndexRecord, IndexSnapshot, IndexSnapshotBuilder};
use super::{
    IndexPolicy, FNV1A_OFFSET_BASIS, FNV1A_PRIME, INDEX_CACHE_MAGIC, INDEX_CACHE_VERSION,
    MAX_INDEX_CACHE_BYTES, MAX_INDEX_ROOTS, MAX_PATH_BYTES,
};
pub(super) use crate::fs_util::{
    atomic_write_bytes, atomic_write_with, decode_hex, encode_hex, is_virtual_fs_path,
    read_regular_bytes_bounded, read_regular_utf8_bounded,
};
use crate::matcher::FileKind;
use std::collections::HashSet;
#[cfg(unix)]
use std::ffi::OsStr;
use std::io::{BufWriter, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// =============================================================================
// Discardable Disk Snapshot Cache (index.bin)
// =============================================================================

/// Atomically write an `IndexSnapshot` to `path` with header + FNV-1a checksum using
/// streaming buffered I/O (64 KiB buffer, zero full-snapshot intermediate allocation).
pub fn save_snapshot_to_path(path: &Path, snapshot: &IndexSnapshot) -> std::io::Result<()> {
    atomic_write_with(path, "cache.bin", |file| {
        write_snapshot_stream(file, snapshot)
    })
}

/// Load and validate an `IndexSnapshot` from `path`.
/// Returns `None` on missing file, truncation, corrupt header, policy fingerprint mismatch,
/// entry count overflow, or checksum mismatch.
pub fn load_snapshot_from_path(path: &Path, expected_fingerprint: u64) -> Option<IndexSnapshot> {
    let bytes = read_regular_file_bounded_bytes(path, MAX_INDEX_CACHE_BYTES).ok()?;
    decode_snapshot(&bytes, expected_fingerprint)
}

struct Fnv1aWriter<W: Write> {
    inner: BufWriter<W>,
    hash: u64,
}

impl<W: Write> Fnv1aWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            inner: BufWriter::with_capacity(64 * 1024, writer),
            hash: FNV1A_OFFSET_BASIS,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.hash = fnv1a_update(self.hash, bytes);
        self.inner.write_all(bytes)
    }

    fn finish_with_checksum(mut self) -> std::io::Result<()> {
        let checksum = self.hash.to_le_bytes();
        self.inner.write_all(&checksum)?;
        self.inner.flush()
    }
}

fn write_snapshot_stream<W: Write>(writer: W, snapshot: &IndexSnapshot) -> std::io::Result<()> {
    let mut out = Fnv1aWriter::new(writer);
    out.write_bytes(INDEX_CACHE_MAGIC)?;
    out.write_bytes(&INDEX_CACHE_VERSION.to_le_bytes())?;
    out.write_bytes(&snapshot.policy_fingerprint.to_le_bytes())?;
    out.write_bytes(&[u8::from(snapshot.had_errors), u8::from(snapshot.truncated)])?;
    out.write_bytes(&snapshot.built_at_secs.to_le_bytes())?;

    let root_count = snapshot.roots.len().min(MAX_INDEX_ROOTS);
    out.write_bytes(&(root_count as u32).to_le_bytes())?;
    for root in snapshot.roots.iter().take(root_count) {
        let raw = path_to_bytes(root);
        out.write_bytes(&(raw.len() as u32).to_le_bytes())?;
        out.write_bytes(raw)?;
    }

    let entry_count = u32::try_from(snapshot.records.len()).unwrap_or(u32::MAX) as usize;
    out.write_bytes(&(entry_count as u32).to_le_bytes())?;
    for (idx, rec) in snapshot.records.iter().take(entry_count).enumerate() {
        let raw = snapshot.get_path_bytes(idx);
        out.write_bytes(&(raw.len() as u32).to_le_bytes())?;
        out.write_bytes(raw)?;
        out.write_bytes(&[file_kind_to_u8(rec.kind)])?;
        out.write_bytes(&rec.size.to_le_bytes())?;
        match rec.modified_secs() {
            Some(secs) => {
                out.write_bytes(&[1])?;
                out.write_bytes(&secs.to_le_bytes())?;
            }
            None => {
                out.write_bytes(&[0])?;
            }
        }
    }

    out.finish_with_checksum()
}

pub(super) fn decode_snapshot(bytes: &[u8], expected_fingerprint: u64) -> Option<IndexSnapshot> {
    if bytes.len() < INDEX_CACHE_MAGIC.len() + 8 {
        return None;
    }
    let payload_len = bytes.len() - 8;
    let (payload, trailer) = bytes.split_at(payload_len);
    let expected_checksum = u64::from_le_bytes(trailer.try_into().ok()?);
    if fnv1a_64(payload) != expected_checksum {
        return None;
    }

    let mut cur = ByteCursor::new(payload);
    if cur.read_exact(INDEX_CACHE_MAGIC.len())? != INDEX_CACHE_MAGIC {
        return None;
    }
    let version = cur.read_u32()?;
    if version != INDEX_CACHE_VERSION {
        return None;
    }
    let policy_fingerprint = cur.read_u64()?;
    if policy_fingerprint != expected_fingerprint {
        return None;
    }
    let had_errors = match cur.read_u8()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let truncated = match cur.read_u8()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let built_at_secs = cur.read_u64()?;

    let root_count = cur.read_u32()? as usize;
    if root_count > MAX_INDEX_ROOTS {
        return None;
    }
    let mut roots = Vec::with_capacity(root_count);
    for _ in 0..root_count {
        let len = cur.read_u32()? as usize;
        if len == 0 || len > MAX_PATH_BYTES {
            return None;
        }
        let raw = cur.read_exact(len)?;
        roots.push(path_from_bytes(raw));
    }

    let entry_count = cur.read_u32()? as usize;
    let max_records_in_budget =
        (MAX_INDEX_CACHE_BYTES as usize) / std::mem::size_of::<CompactIndexRecord>();
    if entry_count > max_records_in_budget {
        return None;
    }
    const MIN_ENTRY_SERIALIZED_BYTES: usize = 4 + 1 + 1 + 8 + 1;
    let remaining_bytes = cur.remaining();
    if entry_count.saturating_mul(MIN_ENTRY_SERIALIZED_BYTES) > remaining_bytes {
        return None;
    }
    let est_path_bytes =
        remaining_bytes.saturating_sub(entry_count.saturating_mul(MIN_ENTRY_SERIALIZED_BYTES));
    let mut builder = IndexSnapshotBuilder::with_capacity_and_limit(
        entry_count,
        est_path_bytes,
        entry_count.saturating_mul(16).min(remaining_bytes),
        0,
    );
    let mut name_lower_scratch = String::with_capacity(64);
    for _ in 0..entry_count {
        let len = cur.read_u32()? as usize;
        if len == 0 || len > MAX_PATH_BYTES {
            return None;
        }
        let raw = cur.read_exact(len)?;
        let kind = u8_to_file_kind(cur.read_u8()?)?;
        let size = cur.read_u64()?;
        let modified_secs = match cur.read_u8()? {
            0 => None,
            1 => Some(cur.read_i64()?),
            _ => return None,
        };
        let path_ref = path_ref_from_bytes(raw);
        write_lower_basename(path_ref, &mut name_lower_scratch);
        if !builder.try_push_raw(raw, &name_lower_scratch, kind, size, modified_secs) {
            return None;
        }
    }

    if !cur.is_eof() {
        return None;
    }

    Some(builder.finish(
        policy_fingerprint,
        roots,
        had_errors,
        truncated,
        built_at_secs,
    ))
}

// =============================================================================
// Internal Utilities (Hashing, Binary Cursor, Path & Time Conversion)
// =============================================================================

pub(super) struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(super) fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub(super) fn read_exact(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    pub(super) fn read_u8(&mut self) -> Option<u8> {
        Some(self.read_exact(1)?[0])
    }

    pub(super) fn read_u32(&mut self) -> Option<u32> {
        let bytes: [u8; 4] = self.read_exact(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    }

    pub(super) fn read_u64(&mut self) -> Option<u64> {
        let bytes: [u8; 8] = self.read_exact(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(bytes))
    }

    pub(super) fn read_i64(&mut self) -> Option<i64> {
        let bytes: [u8; 8] = self.read_exact(8)?.try_into().ok()?;
        Some(i64::from_le_bytes(bytes))
    }
}

pub(super) fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_update(FNV1A_OFFSET_BASIS, bytes)
}

pub(super) fn normalize_path(path: &Path) -> PathBuf {
    path.components().collect()
}

pub(super) fn normalize_policy(policy: &IndexPolicy) -> IndexPolicy {
    let mut roots = Vec::with_capacity(policy.roots.len());
    let mut seen_roots = HashSet::new();
    for root in &policy.roots {
        let norm = normalize_path(root);
        if seen_roots.insert(norm.clone()) {
            roots.push(norm);
        }
    }
    IndexPolicy {
        roots,
        exclude_dirs: policy.exclude_dirs.clone(),
        deprioritize_dirs: policy.deprioritize_dirs.clone(),
        max_depth: policy.max_depth,
        max_index_entries: policy.max_index_entries,
    }
}

pub(super) fn lower_basename(path: &Path) -> String {
    let mut out = String::new();
    write_lower_basename(path, &mut out);
    out
}

pub(super) fn write_lower_basename(path: &Path, out: &mut String) {
    out.clear();
    let cow = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| path.to_string_lossy());
    if cow.is_ascii() {
        out.reserve(cow.len());
        for b in cow.bytes() {
            out.push(b.to_ascii_lowercase() as char);
        }
    } else {
        out.push_str(&cow.to_lowercase());
    }
}

fn file_kind_to_u8(kind: FileKind) -> u8 {
    match kind {
        FileKind::RegularFile => 0,
        FileKind::Dir => 1,
        FileKind::Symlink => 2,
        FileKind::Fifo => 3,
        FileKind::Socket => 4,
        FileKind::CharDevice => 5,
        FileKind::BlockDevice => 6,
        FileKind::Other => 7,
    }
}

fn u8_to_file_kind(byte: u8) -> Option<FileKind> {
    match byte {
        0 => Some(FileKind::RegularFile),
        1 => Some(FileKind::Dir),
        2 => Some(FileKind::Symlink),
        3 => Some(FileKind::Fifo),
        4 => Some(FileKind::Socket),
        5 => Some(FileKind::CharDevice),
        6 => Some(FileKind::BlockDevice),
        7 => Some(FileKind::Other),
        _ => None,
    }
}

pub(super) fn system_time_to_secs(st: SystemTime) -> i64 {
    match st.duration_since(UNIX_EPOCH) {
        Ok(dur) => dur.as_secs().min(i64::MAX as u64) as i64,
        Err(err) => {
            let secs = err.duration().as_secs();
            if secs >= i64::MAX as u64 {
                i64::MIN
            } else {
                -(secs as i64)
            }
        }
    }
}

pub(super) fn secs_to_system_time(secs: i64) -> Option<SystemTime> {
    if secs >= 0 {
        UNIX_EPOCH.checked_add(Duration::from_secs(secs as u64))
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(secs.unsigned_abs()))
    }
}

#[cfg(unix)]
pub(super) fn path_to_bytes(path: &Path) -> &[u8] {
    path.as_os_str().as_bytes()
}

#[cfg(not(unix))]
pub(super) fn path_to_bytes(path: &Path) -> &[u8] {
    path.to_str().unwrap_or_default().as_bytes()
}

#[cfg(unix)]
pub(super) fn path_ref_from_bytes(bytes: &[u8]) -> &Path {
    Path::new(OsStr::from_bytes(bytes))
}

#[cfg(not(unix))]
pub(super) fn path_ref_from_bytes(bytes: &[u8]) -> &Path {
    Path::new(std::str::from_utf8(bytes).unwrap_or(""))
}

#[cfg(unix)]
pub(super) fn path_from_bytes(bytes: &[u8]) -> PathBuf {
    PathBuf::from(OsStr::from_bytes(bytes))
}

#[cfg(not(unix))]
pub(super) fn path_from_bytes(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

pub(super) fn read_regular_file_bounded_bytes(
    path: &Path,
    max_bytes: u64,
) -> std::io::Result<Vec<u8>> {
    read_regular_bytes_bounded(path, max_bytes, true)
}

pub(super) fn read_regular_file_bounded_utf8(
    path: &Path,
    max_bytes: u64,
) -> std::io::Result<String> {
    read_regular_utf8_bounded(path, max_bytes, true)
}
