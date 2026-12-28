use super::manager::MutationOp;
use super::persistence::{is_virtual_fs_path, lower_basename, normalize_path, path_to_bytes};
use super::snapshot::{IndexSnapshot, IndexSnapshotBuilder, IndexedEntry};
use super::{IndexPolicy, MAX_REPLAY_WALK_ENTRIES};
use crate::matcher::FileKind;
use std::collections::{HashMap, HashSet};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use walkdir::WalkDir;

#[inline]
fn has_entry_room(current_count: usize, policy: &IndexPolicy) -> bool {
    policy.max_index_entries == 0 || current_count < policy.max_index_entries
}

/// Apply in-app mutations directly onto a flat-arena `IndexSnapshot` without materializing the
/// whole snapshot into a `HashMap<PathBuf, IndexedEntry>`.
pub(super) fn apply_mutations_to_snapshot(
    snap: &mut IndexSnapshot,
    ops: &[MutationOp],
    policy: &IndexPolicy,
) -> bool {
    let exclude_set: HashSet<&str> = policy.exclude_dirs.iter().map(String::as_str).collect();
    let mut alive = vec![true; snap.len()];
    let mut alive_count = snap.len();
    let mut overlay: HashMap<PathBuf, IndexedEntry> = HashMap::new();
    let mut truncated = false;

    for op in ops {
        match op {
            MutationOp::Deleted(target) => {
                overlay.retain(|path, _| !path.starts_with(target));
                for (i, is_alive) in alive.iter_mut().enumerate() {
                    if *is_alive && snap.get_path(i).starts_with(target) {
                        *is_alive = false;
                        alive_count -= 1;
                    }
                }
            }
            MutationOp::Renamed { from, to } => {
                let affected_overlay: Vec<PathBuf> = overlay
                    .keys()
                    .filter(|path| path.starts_with(from))
                    .cloned()
                    .collect();

                let mut moved_entries: Vec<IndexedEntry> =
                    Vec::with_capacity(affected_overlay.len());
                for (i, is_alive) in alive.iter_mut().enumerate() {
                    if *is_alive && snap.get_path(i).starts_with(from) {
                        *is_alive = false;
                        alive_count -= 1;
                        let entry = snap.get_indexed_entry(i);
                        if !overlay.contains_key(&entry.path) {
                            moved_entries.push(entry);
                        }
                    }
                }
                for old_path in affected_overlay {
                    if let Some(entry) = overlay.remove(&old_path) {
                        moved_entries.push(entry);
                    }
                }

                if moved_entries.is_empty() {
                    if let Ok(meta) = fs::symlink_metadata(to) {
                        let is_dir = meta.file_type().is_dir();
                        if path_covered_by_policy(to, is_dir, policy, &exclude_set) {
                            let mut has_room = has_entry_room(alive_count + overlay.len(), policy)
                                || overlay.contains_key(to);
                            if !has_room {
                                let to_bytes = path_to_bytes(to);
                                for (i, is_alive) in alive.iter_mut().enumerate() {
                                    if *is_alive && snap.get_path_bytes(i) == to_bytes {
                                        *is_alive = false;
                                        alive_count -= 1;
                                        has_room = true;
                                        break;
                                    }
                                }
                            }
                            if !has_room {
                                truncated = true;
                            } else {
                                overlay.insert(
                                    to.clone(),
                                    IndexedEntry::from_metadata(to.clone(), &meta),
                                );
                                if is_dir {
                                    truncated |= insert_dir_subtree_with_base(
                                        &mut overlay,
                                        alive_count,
                                        to,
                                        &meta,
                                        policy,
                                        &exclude_set,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                for mut entry in moved_entries {
                    let old_path = &entry.path;
                    let new_path = if old_path == from {
                        to.clone()
                    } else if let Ok(suffix) = old_path.strip_prefix(from) {
                        normalize_path(&to.join(suffix))
                    } else {
                        continue;
                    };

                    if path_covered_by_policy(
                        &new_path,
                        entry.kind == FileKind::Dir,
                        policy,
                        &exclude_set,
                    ) {
                        entry.name_lower = lower_basename(&new_path);
                        entry.path = new_path.clone();
                        overlay.insert(new_path, entry);
                    }
                }
            }
            MutationOp::Created(target) => {
                let Ok(meta) = fs::symlink_metadata(target) else {
                    continue;
                };
                let is_dir = meta.file_type().is_dir();
                if !path_covered_by_policy(target, is_dir, policy, &exclude_set) {
                    continue;
                }
                let mut has_room = has_entry_room(alive_count + overlay.len(), policy)
                    || overlay.contains_key(target);
                if !has_room {
                    let target_bytes = path_to_bytes(target);
                    for (i, is_alive) in alive.iter_mut().enumerate() {
                        if *is_alive && snap.get_path_bytes(i) == target_bytes {
                            *is_alive = false;
                            alive_count -= 1;
                            has_room = true;
                            break;
                        }
                    }
                }
                if !has_room {
                    truncated = true;
                    continue;
                }
                overlay.insert(
                    target.clone(),
                    IndexedEntry::from_metadata(target.clone(), &meta),
                );
                if is_dir {
                    truncated |= insert_dir_subtree_with_base(
                        &mut overlay,
                        alive_count,
                        target,
                        &meta,
                        policy,
                        &exclude_set,
                    );
                }
            }
        }
    }

    let overlay_path_bytes: HashSet<&[u8]> = overlay.keys().map(|p| path_to_bytes(p)).collect();
    let est_entries = if policy.max_index_entries > 0 {
        alive_count
            .saturating_add(overlay.len())
            .min(policy.max_index_entries)
    } else {
        alive_count.saturating_add(overlay.len())
    };
    let mut builder = IndexSnapshotBuilder::with_capacity_and_limit(
        est_entries,
        snap.path_arena.len(),
        snap.name_lower_arena.len(),
        policy.max_index_entries,
    );

    for (idx, is_alive) in alive.into_iter().enumerate() {
        if !is_alive {
            continue;
        }
        let raw_path = snap.get_path_bytes(idx);
        if !overlay_path_bytes.is_empty() && overlay_path_bytes.contains(raw_path) {
            continue;
        }
        let rec = &snap.records[idx];
        if !builder.try_push_raw(
            raw_path,
            snap.get_name_lower(idx),
            rec.kind,
            rec.size,
            rec.modified_secs(),
        ) {
            truncated = true;
            break;
        }
    }
    for entry in overlay.values() {
        if !builder.try_push_raw(
            path_to_bytes(&entry.path),
            &entry.name_lower,
            entry.kind,
            entry.size,
            entry.modified_secs,
        ) {
            truncated = true;
            break;
        }
    }

    let roots = std::mem::take(&mut snap.roots);
    *snap = builder.finish(
        snap.policy_fingerprint,
        roots,
        snap.had_errors,
        snap.truncated,
        snap.built_at_secs,
    );
    truncated
}

pub(super) fn replay_mutations(
    entries_map: &mut HashMap<PathBuf, IndexedEntry>,
    ops: &[MutationOp],
    policy: &IndexPolicy,
) -> bool {
    let exclude_set: HashSet<&str> = policy.exclude_dirs.iter().map(String::as_str).collect();
    let mut truncated = false;

    for op in ops {
        match op {
            MutationOp::Deleted(target) => {
                entries_map.retain(|path, _| !path.starts_with(target));
            }
            MutationOp::Renamed { from, to } => {
                let affected: Vec<PathBuf> = entries_map
                    .keys()
                    .filter(|path| path.starts_with(from))
                    .cloned()
                    .collect();

                if affected.is_empty() {
                    if let Ok(meta) = fs::symlink_metadata(to) {
                        let is_dir = meta.file_type().is_dir();
                        if path_covered_by_policy(to, is_dir, policy, &exclude_set) {
                            if !has_entry_room(entries_map.len(), policy)
                                && !entries_map.contains_key(to)
                            {
                                truncated = true;
                            } else {
                                entries_map.insert(
                                    to.clone(),
                                    IndexedEntry::from_metadata(to.clone(), &meta),
                                );
                                if is_dir {
                                    truncated |= insert_dir_subtree(
                                        entries_map,
                                        to,
                                        &meta,
                                        policy,
                                        &exclude_set,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                for old_path in affected {
                    let Some(mut entry) = entries_map.remove(&old_path) else {
                        continue;
                    };
                    let new_path = if old_path == *from {
                        to.clone()
                    } else if let Ok(suffix) = old_path.strip_prefix(from) {
                        normalize_path(&to.join(suffix))
                    } else {
                        continue;
                    };

                    if path_covered_by_policy(
                        &new_path,
                        entry.kind == FileKind::Dir,
                        policy,
                        &exclude_set,
                    ) {
                        entry.name_lower = lower_basename(&new_path);
                        entry.path = new_path.clone();
                        entries_map.insert(new_path, entry);
                    }
                }
            }
            MutationOp::Created(target) => {
                let Ok(meta) = fs::symlink_metadata(target) else {
                    continue;
                };
                let is_dir = meta.file_type().is_dir();
                if !path_covered_by_policy(target, is_dir, policy, &exclude_set) {
                    continue;
                }
                if !has_entry_room(entries_map.len(), policy) && !entries_map.contains_key(target) {
                    truncated = true;
                    continue;
                }
                entries_map.insert(
                    target.clone(),
                    IndexedEntry::from_metadata(target.clone(), &meta),
                );
                if is_dir {
                    truncated |=
                        insert_dir_subtree(entries_map, target, &meta, policy, &exclude_set);
                }
            }
        }
    }

    truncated
}

fn remaining_depth_for_dir(
    dir: &Path,
    policy: &IndexPolicy,
    exclude_set: &HashSet<&str>,
) -> Option<usize> {
    if is_virtual_fs_path(dir) {
        return None;
    }
    let mut best: Option<usize> = None;
    for root in &policy.roots {
        let Ok(rel) = dir.strip_prefix(root) else {
            continue;
        };
        let depth = rel.components().count();
        if depth == 0 || depth > policy.max_depth {
            continue;
        }
        let has_excluded = rel.components().any(|c| match c {
            Component::Normal(seg) => seg.to_str().is_some_and(|s| exclude_set.contains(s)),
            _ => false,
        });
        if has_excluded {
            continue;
        }
        let rem = policy.max_depth - depth;
        best = Some(best.map_or(rem, |cur| cur.max(rem)));
    }
    best
}

fn insert_dir_subtree(
    entries_map: &mut HashMap<PathBuf, IndexedEntry>,
    dir: &Path,
    dir_meta: &fs::Metadata,
    policy: &IndexPolicy,
    exclude_set: &HashSet<&str>,
) -> bool {
    insert_dir_subtree_with_base(entries_map, 0, dir, dir_meta, policy, exclude_set)
}

fn insert_dir_subtree_with_base(
    entries_map: &mut HashMap<PathBuf, IndexedEntry>,
    base_count: usize,
    dir: &Path,
    dir_meta: &fs::Metadata,
    policy: &IndexPolicy,
    exclude_set: &HashSet<&str>,
) -> bool {
    let Some(remaining_depth) = remaining_depth_for_dir(dir, policy, exclude_set) else {
        return false;
    };
    if remaining_depth == 0 {
        return false;
    }
    if dir.canonicalize().is_ok_and(|p| is_virtual_fs_path(&p)) {
        return false;
    }

    #[cfg(not(unix))]
    let _ = dir_meta;

    let mut walker = WalkDir::new(dir)
        .min_depth(1)
        .max_depth(remaining_depth)
        .follow_links(false)
        .follow_root_links(false)
        .same_file_system(true)
        .into_iter();

    let mut walked = 0usize;
    let mut truncated = false;
    while let Some(item) = walker.next() {
        if !has_entry_room(base_count.saturating_add(entries_map.len()), policy)
            || walked >= MAX_REPLAY_WALK_ENTRIES
        {
            truncated = true;
            break;
        }
        walked += 1;

        let Ok(entry) = item else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        #[cfg(unix)]
        if meta.dev() != dir_meta.dev() {
            continue;
        }

        let is_dir = entry.file_type().is_dir();
        let name = entry.file_name().to_string_lossy();
        if is_virtual_fs_path(entry.path()) || (is_dir && exclude_set.contains(name.as_ref())) {
            if is_dir {
                walker.skip_current_dir();
            }
            continue;
        }

        let path = normalize_path(entry.path());
        entries_map.insert(path.clone(), IndexedEntry::from_metadata(path, &meta));
    }
    truncated
}

pub(super) fn path_covered_by_policy(
    path: &Path,
    is_dir: bool,
    policy: &IndexPolicy,
    exclude_set: &HashSet<&str>,
) -> bool {
    if is_virtual_fs_path(path) {
        return false;
    }
    for root in &policy.roots {
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let comps: Vec<Component<'_>> = rel.components().collect();
        let depth = comps.len();
        if depth == 0 || depth > policy.max_depth {
            continue;
        }
        let has_excluded = comps.iter().enumerate().any(|(idx, c)| {
            let is_dir_component = idx + 1 < depth || is_dir;
            is_dir_component
                && matches!(c, Component::Normal(seg) if seg.to_str().is_some_and(|s| exclude_set.contains(s)))
        });
        if !has_excluded {
            return true;
        }
    }
    false
}
