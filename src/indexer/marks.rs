use super::persistence::{
    atomic_write_bytes, decode_hex, encode_hex, normalize_path, path_from_bytes, path_to_bytes,
    read_regular_file_bounded_utf8,
};
use super::{MARKS_FILE_VERSION, MAX_MARKS_FILE_BYTES, MAX_PATH_BYTES};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};

// =============================================================================
// Dedicated Dual Index 1: PathMarksIndex (marks.toml, zero dir pollution)
// =============================================================================

#[derive(Debug, Default, Serialize, Deserialize)]
struct MarksFile {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    entries: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    entries_hex: BTreeMap<String, Vec<String>>,
}

/// Private path-to-tag index persisted to a caller-specified `marks.toml` path.
#[derive(Debug, Clone, Default)]
pub struct PathMarksIndex {
    by_path: HashMap<PathBuf, Vec<String>>,
    by_tag: HashMap<String, HashSet<PathBuf>>,
}

impl PathMarksIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let text = match read_regular_file_bounded_utf8(path, MAX_MARKS_FILE_BYTES) {
            Ok(text) => text,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Self::new()),
            Err(err) => return Err(err),
        };
        let parsed: MarksFile =
            toml::from_str(&text).map_err(|e| Error::new(ErrorKind::InvalidData, e.to_string()))?;

        if parsed.version != MARKS_FILE_VERSION {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("unsupported marks.toml version: {}", parsed.version),
            ));
        }

        let mut index = Self::new();
        for (raw_path, tags) in parsed.entries {
            let p = normalize_path(Path::new(&raw_path));
            for tag in tags {
                index.add_tag(p.clone(), &tag);
            }
        }
        for (hex_path, tags) in parsed.entries_hex {
            let raw = decode_hex(&hex_path).ok_or_else(|| {
                Error::new(ErrorKind::InvalidData, "invalid hex path in marks.toml")
            })?;
            if raw.is_empty() || raw.len() > MAX_PATH_BYTES {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "invalid hex path length in marks.toml",
                ));
            }
            let p = normalize_path(&path_from_bytes(&raw));
            for tag in tags {
                index.add_tag(p.clone(), &tag);
            }
        }
        Ok(index)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut entries = BTreeMap::new();
        let mut entries_hex = BTreeMap::new();
        for (p, tags) in &self.by_path {
            if tags.is_empty() {
                continue;
            }
            if let Some(key) = p.to_str() {
                entries.insert(key.to_string(), tags.clone());
            } else {
                entries_hex.insert(encode_hex(path_to_bytes(p)), tags.clone());
            }
        }
        let file = MarksFile {
            version: MARKS_FILE_VERSION,
            entries,
            entries_hex,
        };
        let rendered = toml::to_string_pretty(&file)
            .map_err(|e| Error::new(ErrorKind::InvalidData, e.to_string()))?;
        atomic_write_bytes(path, rendered.as_bytes())
    }

    pub fn tags_for(&self, path: &Path) -> &[String] {
        let norm = normalize_path(path);
        self.by_path.get(&norm).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn has_tag(&self, path: &Path, tag: &str) -> bool {
        let Some(norm_tag) = normalize_tag(tag) else {
            return false;
        };
        let norm = normalize_path(path);
        self.by_tag
            .get(&norm_tag)
            .is_some_and(|paths| paths.contains(&norm))
    }

    pub fn add_tag(&mut self, path: PathBuf, tag: &str) -> bool {
        let Some(norm_tag) = normalize_tag(tag) else {
            return false;
        };
        let norm_path = normalize_path(&path);
        let tags = self.by_path.entry(norm_path.clone()).or_default();
        if tags.iter().any(|existing| existing == &norm_tag) {
            return false;
        }
        tags.push(norm_tag.clone());
        tags.sort();
        self.by_tag.entry(norm_tag).or_default().insert(norm_path);
        true
    }

    pub fn remove_tag(&mut self, path: &Path, tag: &str) -> bool {
        let Some(norm_tag) = normalize_tag(tag) else {
            return false;
        };
        let norm_path = normalize_path(path);
        let removed = if let Some(tags) = self.by_path.get_mut(&norm_path) {
            let before = tags.len();
            tags.retain(|t| t != &norm_tag);
            let empty = tags.is_empty();
            let changed = tags.len() != before;
            if empty {
                self.by_path.remove(&norm_path);
            }
            changed
        } else {
            false
        };

        if removed {
            if let Some(paths) = self.by_tag.get_mut(&norm_tag) {
                paths.remove(&norm_path);
                if paths.is_empty() {
                    self.by_tag.remove(&norm_tag);
                }
            }
        }
        removed
    }

    pub fn paths_with_tag(&self, tag: &str) -> Vec<PathBuf> {
        let Some(norm_tag) = normalize_tag(tag) else {
            return Vec::new();
        };
        let mut paths: Vec<PathBuf> = self
            .by_tag
            .get(&norm_tag)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default();
        paths.sort();
        paths
    }

    pub fn rename_path(&mut self, from: &Path, to: PathBuf) -> bool {
        let norm_from = normalize_path(from);
        let Some(tags) = self.by_path.remove(&norm_from) else {
            return false;
        };
        let norm_to = normalize_path(&to);
        for tag in &tags {
            if let Some(paths) = self.by_tag.get_mut(tag) {
                paths.remove(&norm_from);
                paths.insert(norm_to.clone());
            }
        }
        self.by_path.insert(norm_to, tags);
        true
    }
}

fn normalize_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_lowercase())
    }
}
