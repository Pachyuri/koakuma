use super::mutations::{apply_mutations_to_snapshot, replay_mutations};
use super::persistence::{
    fnv1a_64, is_virtual_fs_path, load_snapshot_from_path, normalize_path, normalize_policy,
    path_to_bytes, save_snapshot_to_path, secs_to_system_time, system_time_to_secs,
    write_lower_basename,
};
use super::snapshot::{IndexSnapshot, IndexSnapshotBuilder, IndexedEntry};
use super::{trim_allocator_memory, IndexPolicy, MAX_MUTATION_LOG_LEN};
use crate::matcher::{EntryMetaRef, EvalContext, FileKind, Selector, TriBool};
use crate::search::{
    dir_priority_tier, path_has_dir_component, recursive_hit_score, recursive_search_with_index,
    rel_path_is_deprioritized, walk_subtrees_fair_bfs, BfsDir, EntryFilter, FairBfsParams,
    SearchHit, SearchOptions, SearchOutcome, TopKCollector,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// In-app filesystem mutation recorded to prevent stale scans from resurrecting deleted/renamed entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutationOp {
    Created(PathBuf),
    Deleted(PathBuf),
    Renamed { from: PathBuf, to: PathBuf },
}

// =============================================================================
// Single-Writer Index Manager
// =============================================================================

struct MutationLog {
    ops: VecDeque<(u64, MutationOp)>,
    dropped_through_seq: u64,
}

impl MutationLog {
    fn new() -> Self {
        Self {
            ops: VecDeque::new(),
            dropped_through_seq: 0,
        }
    }

    fn push(&mut self, seq: u64, op: MutationOp) {
        if self.ops.len() >= MAX_MUTATION_LOG_LEN {
            if let Some((dropped_seq, _)) = self.ops.pop_front() {
                self.dropped_through_seq = self.dropped_through_seq.max(dropped_seq);
            }
        }
        self.ops.push_back((seq, op));
    }

    fn ops_after(&self, after_seq: u64) -> (Vec<MutationOp>, u64, bool) {
        let overflowed = self.dropped_through_seq > after_seq;
        let mut last_seq = after_seq;
        let mut result = Vec::new();
        for (seq, op) in &self.ops {
            if *seq > after_seq {
                last_seq = last_seq.max(*seq);
                result.push(op.clone());
            }
        }
        (result, last_seq, overflowed)
    }
}

struct ActiveSnapshot {
    snapshot: Arc<IndexSnapshot>,
    policy: IndexPolicy,
    applied_seq: u64,
}

/// Metadata index manager with single-writer rebuilds, generation cancellation,
/// mutation replay, and discardable disk caching.
pub struct IndexManager {
    index_cache_path: PathBuf,
    marks_path: PathBuf,
    rule_cache_path: PathBuf,
    mutation_seq: AtomicU64,
    publish_seq: AtomicU64,
    mutation_log: Mutex<MutationLog>,
    writer_lock: Mutex<()>,
    active: RwLock<Option<ActiveSnapshot>>,
}

impl IndexManager {
    /// Construct an `IndexManager` backed by explicit cache and data file paths.
    pub fn new(index_cache_path: PathBuf, marks_path: PathBuf, rule_cache_path: PathBuf) -> Self {
        Self {
            index_cache_path,
            marks_path,
            rule_cache_path,
            mutation_seq: AtomicU64::new(1),
            publish_seq: AtomicU64::new(0),
            mutation_log: Mutex::new(MutationLog::new()),
            writer_lock: Mutex::new(()),
            active: RwLock::new(None),
        }
    }

    /// Convenience constructor placing `index.bin` and `rule-cache.bin` under `cache_dir`
    /// and `marks.toml` under `data_dir`.
    pub fn new_in_dirs(cache_dir: &Path, data_dir: &Path) -> Self {
        Self::new(
            cache_dir.join("index.bin"),
            data_dir.join("marks.toml"),
            cache_dir.join("rule-cache.bin"),
        )
    }

    pub fn index_cache_path(&self) -> &Path {
        &self.index_cache_path
    }

    pub fn marks_path(&self) -> &Path {
        &self.marks_path
    }

    pub fn rule_cache_path(&self) -> &Path {
        &self.rule_cache_path
    }

    pub fn mutation_seq(&self) -> u64 {
        self.mutation_seq.load(Ordering::Acquire)
    }

    /// Monotonically increasing sequence number incremented each time a snapshot is published
    /// into memory (`0` before any snapshot has been published). Never resets on clear.
    pub fn current_publish_seq(&self) -> u64 {
        self.publish_seq.load(Ordering::Acquire)
    }

    pub fn current_snapshot(&self) -> Option<Arc<IndexSnapshot>> {
        self.active
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|a| Arc::clone(&a.snapshot))
    }

    /// Remove and return the active in-memory snapshot without dropping it or invoking
    /// allocator trim on the caller thread, allowing UI threads to offload cleanup to a worker.
    pub fn take_snapshot(&self) -> Option<Arc<IndexSnapshot>> {
        let mut guard = self.active.write().unwrap_or_else(|e| e.into_inner());
        guard.take().map(|active| active.snapshot)
    }

    /// Clear any active in-memory snapshot (e.g. when background indexing is disabled).
    pub fn clear_snapshot(&self) {
        if let Some(old) = self.take_snapshot() {
            drop(old);
            trim_allocator_memory();
        }
    }

    pub fn record_created(&self, path: PathBuf) -> u64 {
        self.record_mutation(MutationOp::Created(normalize_path(&path)))
    }

    pub fn record_deleted(&self, path: PathBuf) -> u64 {
        self.record_mutation(MutationOp::Deleted(normalize_path(&path)))
    }

    pub fn record_renamed(&self, from: PathBuf, to: PathBuf) -> u64 {
        self.record_mutation(MutationOp::Renamed {
            from: normalize_path(&from),
            to: normalize_path(&to),
        })
    }

    fn record_mutation(&self, op: MutationOp) -> u64 {
        let mut log = self.mutation_log.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.mutation_seq.fetch_add(1, Ordering::AcqRel) + 1;
        log.push(seq, op);
        seq
    }

    /// Try to load a valid cached disk snapshot matching `policy` and publish it in memory.
    /// Any corruption, truncation, version/fingerprint mismatch, or checksum error returns `None`.
    pub fn try_load_cached_snapshot(&self, policy: &IndexPolicy) -> Option<Arc<IndexSnapshot>> {
        self.try_load_cached_snapshot_inner(policy, None)
            .map(|(snap, _)| snap)
    }

    fn try_load_cached_snapshot_inner(
        &self,
        policy: &IndexPolicy,
        cancel: Option<(&AtomicU64, u64)>,
    ) -> Option<(Arc<IndexSnapshot>, Option<u64>)> {
        if cancel.is_some_and(|(c, expected)| c.load(Ordering::Relaxed) != expected) {
            return None;
        }
        let writer = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.is_some_and(|(c, expected)| c.load(Ordering::Relaxed) != expected) {
            return None;
        }

        let mut snap = load_snapshot_from_path(&self.index_cache_path, policy.fingerprint())?;

        // Do not overwrite an already-published fresher snapshot with the same policy.
        {
            let guard = self.active.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref() {
                if existing.snapshot.policy_fingerprint == snap.policy_fingerprint
                    && existing.snapshot.built_at_secs >= snap.built_at_secs
                {
                    return Some((Arc::clone(&existing.snapshot), None));
                }
            }
        }

        let normalized_policy = normalize_policy(policy);
        let (ops, applied_seq, overflowed) = {
            let log = self.mutation_log.lock().unwrap_or_else(|e| e.into_inner());
            log.ops_after(1)
        };
        if overflowed {
            snap.had_errors = true;
        }
        if !ops.is_empty() {
            let replayed_truncated =
                apply_mutations_to_snapshot(&mut snap, &ops, &normalized_policy);
            snap.truncated |= replayed_truncated;
            snap.had_errors |= replayed_truncated;
        }

        if cancel.is_some_and(|(c, expected)| c.load(Ordering::Relaxed) != expected) {
            return None;
        }

        let arc = Arc::new(snap);
        let (old_active, published_seq) = {
            let mut guard = self.active.write().unwrap_or_else(|e| e.into_inner());
            if cancel.is_some_and(|(c, expected)| c.load(Ordering::Relaxed) != expected) {
                return None;
            }
            let published_seq = self.publish_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let old = guard.replace(ActiveSnapshot {
                snapshot: Arc::clone(&arc),
                policy: normalized_policy,
                applied_seq,
            });
            (old, published_seq)
        };
        drop(old_active);
        drop(writer);
        trim_allocator_memory();
        Some((arc, Some(published_seq)))
    }

    /// Publish any valid disk cache immediately for instant first-query responsiveness, then
    /// always perform a fresh disk rebuild to reconcile cross-session changes and atomically
    /// overwrite `index.bin`.
    pub fn load_and_refresh_sync(
        &self,
        policy: &IndexPolicy,
        cancel: &AtomicU64,
        expected_gen: u64,
    ) -> Option<Arc<IndexSnapshot>> {
        self.load_and_refresh_sync_with_notify(policy, cancel, expected_gen, |_, _| {})
    }

    /// Like [`Self::load_and_refresh_sync`], invoking `on_publish(snapshot, publish_seq)`
    /// immediately after a cached or freshly rebuilt snapshot is published into memory.
    pub fn load_and_refresh_sync_with_notify<F>(
        &self,
        policy: &IndexPolicy,
        cancel: &AtomicU64,
        expected_gen: u64,
        mut on_publish: F,
    ) -> Option<Arc<IndexSnapshot>>
    where
        F: FnMut(&IndexSnapshot, u64),
    {
        if cancel.load(Ordering::Relaxed) != expected_gen {
            return None;
        }
        if let Some((cached, Some(seq))) =
            self.try_load_cached_snapshot_inner(policy, Some((cancel, expected_gen)))
        {
            on_publish(&cached, seq);
        }
        let (snap, seq) = self.rebuild_from_disk_inner(policy, cancel, expected_gen)?;
        on_publish(&snap, seq);
        Some(snap)
    }

    /// Spawn a background worker thread to publish the cached snapshot (if any) and then
    /// refresh from disk so cross-session changes are reconciled.
    pub fn load_or_build_async(
        &'static self,
        policy: IndexPolicy,
        cancel: Arc<AtomicU64>,
        expected_gen: u64,
    ) -> std::thread::JoinHandle<Option<Arc<IndexSnapshot>>> {
        std::thread::Builder::new()
            .name("koakuma-indexer".to_string())
            .spawn(move || self.load_and_refresh_sync(&policy, cancel.as_ref(), expected_gen))
            .unwrap_or_else(|_| std::thread::spawn(move || None))
    }

    /// Perform a single-writer full disk scan for `policy`, replay mutations recorded during the
    /// scan before publishing so deleted/renamed entries never resurrect, publish the new snapshot
    /// in memory, and best-effort persist it atomically to disk.
    pub fn rebuild_from_disk(
        &self,
        policy: &IndexPolicy,
        cancel: &AtomicU64,
        expected_gen: u64,
    ) -> Option<Arc<IndexSnapshot>> {
        self.rebuild_from_disk_inner(policy, cancel, expected_gen)
            .map(|(snap, _)| snap)
    }

    /// Like [`Self::rebuild_from_disk`], invoking `on_publish(snapshot, publish_seq)` once the
    /// rebuilt snapshot is published into memory.
    pub fn rebuild_from_disk_with_notify<F>(
        &self,
        policy: &IndexPolicy,
        cancel: &AtomicU64,
        expected_gen: u64,
        mut on_publish: F,
    ) -> Option<Arc<IndexSnapshot>>
    where
        F: FnMut(&IndexSnapshot, u64),
    {
        let (snap, seq) = self.rebuild_from_disk_inner(policy, cancel, expected_gen)?;
        on_publish(&snap, seq);
        Some(snap)
    }

    fn rebuild_from_disk_inner(
        &self,
        policy: &IndexPolicy,
        cancel: &AtomicU64,
        expected_gen: u64,
    ) -> Option<(Arc<IndexSnapshot>, u64)> {
        if cancel.load(Ordering::Relaxed) != expected_gen {
            return None;
        }
        let writer = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.load(Ordering::Relaxed) != expected_gen {
            return None;
        }

        let start_seq = self.mutation_seq.load(Ordering::Acquire);

        let normalized_policy = normalize_policy(policy);
        let normalized_roots = normalized_policy.roots.clone();

        let exclude_set: HashSet<&str> = normalized_policy
            .exclude_dirs
            .iter()
            .map(String::as_str)
            .collect();
        let deprioritize_set: HashSet<&str> = normalized_policy
            .deprioritize_dirs
            .iter()
            .map(String::as_str)
            .collect();

        let mut builder = IndexSnapshotBuilder::with_limit(normalized_policy.max_index_entries);
        let multi_root = normalized_roots.len() > 1;
        let mut seen_by_hash: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut name_lower_scratch = String::with_capacity(64);
        let mut had_errors = false;
        let mut truncated = false;

        'roots: for root in &normalized_roots {
            if cancel.load(Ordering::Relaxed) != expected_gen {
                return None;
            }
            if normalized_policy.max_depth == 0 || is_virtual_fs_path(root) {
                continue;
            }
            let root_meta = match fs::metadata(root) {
                Ok(meta) => meta,
                Err(_) => {
                    had_errors = true;
                    continue;
                }
            };
            if !root_meta.is_dir() {
                continue;
            }
            if root.canonicalize().is_ok_and(|p| is_virtual_fs_path(&p)) {
                continue;
            }

            let root_in_deprioritized = path_has_dir_component(root, &deprioritize_set);
            let mut current_level: Vec<PathBuf> = vec![root.clone()];

            // Level-by-level BFS with O(1) policy-priority ordering per level:
            // Tier 0 (normal dirs) -> Tier 1 (regular hidden dirs) -> Tier 2 (deprioritize_dirs).
            for depth in 1..=normalized_policy.max_depth {
                if current_level.is_empty() {
                    break;
                }
                let mut next_tiers: [Vec<PathBuf>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for dir in current_level {
                    if cancel.load(Ordering::Relaxed) != expected_gen {
                        return None;
                    }
                    let rd = match fs::read_dir(&dir) {
                        Ok(rd) => rd,
                        Err(_) => {
                            had_errors = true;
                            continue;
                        }
                    };
                    for item in rd {
                        if cancel.load(Ordering::Relaxed) != expected_gen {
                            return None;
                        }
                        let entry = match item {
                            Ok(e) => e,
                            Err(_) => {
                                had_errors = true;
                                continue;
                            }
                        };
                        let file_name = entry.file_name();
                        let child_path = dir.join(&file_name);
                        let meta = match fs::symlink_metadata(&child_path) {
                            Ok(m) => m,
                            Err(_) => {
                                had_errors = true;
                                continue;
                            }
                        };
                        #[cfg(unix)]
                        if meta.dev() != root_meta.dev() {
                            continue;
                        }

                        let is_dir = meta.file_type().is_dir();
                        let name = file_name.to_string_lossy();
                        if is_virtual_fs_path(&child_path)
                            || (is_dir && exclude_set.contains(name.as_ref()))
                        {
                            continue;
                        }

                        let path = normalize_path(&child_path);
                        let path_bytes = path_to_bytes(&path);
                        let kind = FileKind::from_file_type(&meta.file_type());
                        let size = if kind == FileKind::Dir { 0 } else { meta.len() };
                        let modified_secs = meta.modified().ok().map(system_time_to_secs);

                        if multi_root {
                            let hash = fnv1a_64(path_bytes);
                            if let Some(bucket) = seen_by_hash.get(&hash) {
                                if let Some(&existing_idx) = bucket
                                    .iter()
                                    .find(|&&idx| builder.path_bytes(idx as usize) == path_bytes)
                                {
                                    builder.update_record_meta(
                                        existing_idx as usize,
                                        kind,
                                        size,
                                        modified_secs,
                                    );
                                    if is_dir && depth < normalized_policy.max_depth {
                                        let tier = dir_priority_tier(
                                            name.as_ref(),
                                            &deprioritize_set,
                                            root_in_deprioritized,
                                        );
                                        next_tiers[tier as usize].push(path);
                                    }
                                    continue;
                                }
                            }
                            write_lower_basename(&path, &mut name_lower_scratch);
                            let new_idx = builder.len();
                            if !builder.try_push_raw(
                                path_bytes,
                                &name_lower_scratch,
                                kind,
                                size,
                                modified_secs,
                            ) {
                                had_errors = true;
                                truncated = true;
                                break 'roots;
                            }
                            if let Ok(idx_u32) = u32::try_from(new_idx) {
                                seen_by_hash.entry(hash).or_default().push(idx_u32);
                            }
                        } else {
                            write_lower_basename(&path, &mut name_lower_scratch);
                            if !builder.try_push_raw(
                                path_bytes,
                                &name_lower_scratch,
                                kind,
                                size,
                                modified_secs,
                            ) {
                                had_errors = true;
                                truncated = true;
                                break 'roots;
                            }
                        }

                        if is_dir && depth < normalized_policy.max_depth {
                            let tier = dir_priority_tier(
                                name.as_ref(),
                                &deprioritize_set,
                                root_in_deprioritized,
                            );
                            next_tiers[tier as usize].push(path);
                        }
                    }
                }
                let next_len = next_tiers[0].len() + next_tiers[1].len() + next_tiers[2].len();
                let mut next_level = Vec::with_capacity(next_len);
                for tier_dirs in next_tiers {
                    next_level.extend(tier_dirs);
                }
                current_level = next_level;
            }
        }
        drop(seen_by_hash);
        drop(name_lower_scratch);

        if cancel.load(Ordering::Relaxed) != expected_gen {
            return None;
        }

        let built_at_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut raw_snapshot = builder.finish(
            normalized_policy.fingerprint(),
            normalized_roots,
            had_errors,
            truncated,
            built_at_secs,
        );

        // Replay in-app mutations recorded while scanning before publishing the snapshot.
        let (ops, applied_seq, overflowed) = {
            let log = self.mutation_log.lock().unwrap_or_else(|e| e.into_inner());
            log.ops_after(start_seq)
        };
        if overflowed {
            raw_snapshot.had_errors = true;
        }
        if !ops.is_empty() {
            let replayed_truncated =
                apply_mutations_to_snapshot(&mut raw_snapshot, &ops, &normalized_policy);
            raw_snapshot.truncated |= replayed_truncated;
            raw_snapshot.had_errors |= replayed_truncated;
        }

        if cancel.load(Ordering::Relaxed) != expected_gen {
            return None;
        }

        let snapshot = Arc::new(raw_snapshot);

        let (old_active, published_seq) = {
            let mut guard = self.active.write().unwrap_or_else(|e| e.into_inner());
            if cancel.load(Ordering::Relaxed) != expected_gen {
                return None;
            }
            let published_seq = self.publish_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let old = guard.replace(ActiveSnapshot {
                snapshot: Arc::clone(&snapshot),
                policy: normalized_policy,
                applied_seq,
            });
            (old, published_seq)
        };
        drop(old_active);

        // Best-effort atomic persistence; write failures never invalidate the published snapshot.
        let _ = save_snapshot_to_path(&self.index_cache_path, &snapshot);
        drop(writer);
        trim_allocator_memory();

        Some((snapshot, published_seq))
    }

    /// Search `root` using the active in-memory snapshot when covered, automatically falling back
    /// to fair round-robin BFS disk traversal otherwise.
    pub fn search(
        &self,
        root: &Path,
        selector: &Selector,
        options: &SearchOptions,
        cancel_gen: Arc<AtomicU64>,
        expected_gen: u64,
        entry_filter: Option<&dyn EntryFilter>,
    ) -> SearchOutcome {
        recursive_search_with_index(
            Some(self),
            root,
            selector,
            options,
            cancel_gen,
            expected_gen,
            entry_filter,
        )
    }

    /// Execute a two-stage query (`Stage A` pure metadata + `Stage B` on-demand IO) against
    /// the in-memory index if and only if the active snapshot fully covers `root` with compatible
    /// `exclude_dirs` and `max_depth`. Returns `None` when the caller should fall back to
    /// fair BFS disk traversal.
    pub fn query_indexed_subtree(
        &self,
        root: &Path,
        selector: &Selector,
        options: &SearchOptions,
        cancel_gen: Arc<AtomicU64>,
        expected_gen: u64,
        entry_filter: Option<&dyn EntryFilter>,
    ) -> Option<SearchOutcome> {
        let norm_root = normalize_path(root);
        let (snapshot, policy, applied_seq) = {
            let guard = self.active.read().unwrap_or_else(|e| e.into_inner());
            let active = guard.as_ref()?;
            (
                Arc::clone(&active.snapshot),
                active.policy.clone(),
                active.applied_seq,
            )
        };

        let effective_max_depth = match selector.max_depth_bound() {
            Some(bound) => options.max_depth.min(bound),
            None => options.max_depth,
        };

        let covered_depth =
            snapshot_covered_depth(&snapshot, &policy, &norm_root, effective_max_depth, options)?;

        // Verify root exists, resolves to a directory, and does not resolve to a virtual fs.
        if is_virtual_fs_path(&norm_root) {
            return None;
        }
        let root_meta = fs::metadata(&norm_root).ok()?;
        if !root_meta.is_dir() {
            return None;
        }
        if norm_root
            .canonicalize()
            .is_ok_and(|p| is_virtual_fs_path(&p))
        {
            return None;
        }

        let mut ctx = EvalContext::with_cancellation(
            norm_root.clone(),
            options.budget.clone(),
            cancel_gen,
            expected_gen,
        );
        if snapshot.had_errors {
            ctx.had_errors = true;
        }

        let pure_stage_a = !selector.has_io_predicate();

        if ctx.is_cancelled() {
            return Some(finish_indexed_search(TopKCollector::new(0), &ctx));
        }
        if ctx.budget.max_results == 0 || (!pure_stage_a && ctx.budget.max_visited_entries == 0) {
            ctx.truncated = true;
            return Some(finish_indexed_search(TopKCollector::new(0), &ctx));
        }
        if effective_max_depth == 0 {
            return Some(finish_indexed_search(TopKCollector::new(0), &ctx));
        }

        // Consult any mutations recorded after the active snapshot was published.
        let (pending_ops, _, overflowed) = {
            let log = self.mutation_log.lock().unwrap_or_else(|e| e.into_inner());
            log.ops_after(applied_seq)
        };
        if overflowed {
            ctx.had_errors = true;
        }

        let effective_show_hidden = options.show_hidden || selector.explicitly_targets_hidden();
        let opt_excludes: HashSet<&str> = options.exclude_dirs.iter().map(String::as_str).collect();
        let deprioritize_set: HashSet<&str> = options
            .deprioritize_dirs
            .iter()
            .map(String::as_str)
            .collect();
        let root_in_deprioritized = path_has_dir_component(&norm_root, &deprioritize_set);
        let mut collector = TopKCollector::new(ctx.budget.max_results);
        let boundary_depth = (effective_max_depth > covered_depth).then_some(covered_depth);
        let mut boundary_dirs: Vec<PathBuf> = Vec::new();

        if pending_ops.is_empty() {
            eval_indexed_snapshot(
                &snapshot,
                &norm_root,
                effective_max_depth,
                effective_show_hidden,
                &opt_excludes,
                &deprioritize_set,
                root_in_deprioritized,
                pure_stage_a,
                selector,
                &mut ctx,
                entry_filter,
                &mut collector,
                boundary_depth,
                &mut boundary_dirs,
            );
        } else {
            let mut extra_rename_sources: Vec<&Path> = Vec::new();
            for op in &pending_ops {
                if let MutationOp::Renamed { from, to } = op {
                    if (to.starts_with(&norm_root) || norm_root.starts_with(to))
                        && !from.starts_with(&norm_root)
                    {
                        extra_rename_sources.push(from.as_path());
                    }
                }
            }
            let mut subtree_map: HashMap<PathBuf, IndexedEntry> = HashMap::new();
            for idx in 0..snapshot.len() {
                let entry_path = snapshot.get_path(idx);
                if (entry_path.starts_with(&norm_root) && entry_path != norm_root)
                    || extra_rename_sources
                        .iter()
                        .any(|src| entry_path.starts_with(src))
                {
                    let entry = snapshot.get_indexed_entry(idx);
                    subtree_map.insert(entry.path.clone(), entry);
                }
            }
            if replay_mutations(&mut subtree_map, &pending_ops, &policy) {
                return None;
            }
            let subtree_entries: Vec<IndexedEntry> = subtree_map.into_values().collect();
            eval_indexed_slice(
                &subtree_entries,
                &norm_root,
                effective_max_depth,
                effective_show_hidden,
                &opt_excludes,
                &deprioritize_set,
                root_in_deprioritized,
                pure_stage_a,
                selector,
                &mut ctx,
                entry_filter,
                &mut collector,
                boundary_depth,
                &mut boundary_dirs,
            );
        }

        if let Some(boundary_depth) = boundary_depth {
            if !boundary_dirs.is_empty() && !ctx.is_cancelled() && !ctx.truncated {
                let disk_visit_budget = if pure_stage_a {
                    ctx.budget.max_visited_entries
                } else {
                    ctx.budget
                        .max_visited_entries
                        .saturating_sub(ctx.visited_entries)
                };
                if effective_max_depth > boundary_depth {
                    walk_boundary_dirs(
                        &boundary_dirs,
                        boundary_depth,
                        &norm_root,
                        &root_meta,
                        effective_max_depth,
                        effective_show_hidden,
                        &opt_excludes,
                        &deprioritize_set,
                        root_in_deprioritized,
                        disk_visit_budget,
                        selector,
                        &mut ctx,
                        entry_filter,
                        &mut collector,
                    );
                }
            }
        }

        Some(finish_indexed_search(collector, &ctx))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_indexed_record(
    path: &Path,
    name_lower: &str,
    kind: FileKind,
    size: u64,
    modified: Option<SystemTime>,
    norm_root: &Path,
    effective_max_depth: usize,
    show_hidden: bool,
    opt_excludes: &HashSet<&str>,
    deprioritize_set: &HashSet<&str>,
    root_in_deprioritized: bool,
    pure_stage_a: bool,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
    boundary_depth: Option<usize>,
    boundary_dirs: &mut Vec<PathBuf>,
) -> bool {
    if ctx.is_cancelled() {
        return false;
    }
    let Ok(rel) = path.strip_prefix(norm_root) else {
        return true;
    };
    if rel.as_os_str().is_empty() {
        return true;
    }
    if is_virtual_fs_path(path) {
        return true;
    }

    let depth = rel.components().count();
    if depth == 0 || depth > effective_max_depth {
        return true;
    }
    if !rel_path_allowed(rel, kind, show_hidden, opt_excludes) {
        return true;
    }

    if !pure_stage_a && ctx.visited_entries >= ctx.budget.max_visited_entries {
        ctx.truncated = true;
        return false;
    }
    ctx.visited_entries += 1;

    if kind == FileKind::Dir && boundary_depth == Some(depth) {
        boundary_dirs.push(path.to_path_buf());
    }

    let name_cow = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| path.to_string_lossy());
    let is_dir = kind == FileKind::Dir;
    if let Some(filter) = entry_filter {
        if !filter.matches_entry(name_cow.as_ref(), is_dir) {
            return true;
        }
    }

    let entry_ref = EntryMetaRef {
        path,
        rel_path: Some(rel),
        name: name_cow.as_ref(),
        name_lower,
        kind,
        size,
        modified,
        depth,
    };

    let mut verdict = selector.eval_stage_a_ref(&entry_ref, ctx);
    if !pure_stage_a && verdict == TriBool::Unknown {
        let owned_meta = entry_ref.to_owned_meta();
        verdict = selector.eval_full(&owned_meta, ctx);
    }
    if ctx.is_cancelled() {
        return false;
    }

    if verdict == TriBool::Unknown && !ctx.truncated {
        ctx.had_errors = true;
    }
    if verdict == TriBool::True {
        let display_name = entry_ref.normalized_rel_path(norm_root).into_owned();
        let is_deprioritized =
            !root_in_deprioritized && rel_path_is_deprioritized(rel, kind, deprioritize_set);
        let score = recursive_hit_score(
            selector.relevance_score_ref(&entry_ref),
            depth,
            is_deprioritized,
        );
        collector.push(SearchHit {
            name: display_name,
            path: path.to_path_buf(),
            kind,
            is_dir,
            is_hidden: entry_ref.name.starts_with('.'),
            size,
            modified,
            score,
        });
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_indexed_snapshot(
    snapshot: &IndexSnapshot,
    norm_root: &Path,
    effective_max_depth: usize,
    show_hidden: bool,
    opt_excludes: &HashSet<&str>,
    deprioritize_set: &HashSet<&str>,
    root_in_deprioritized: bool,
    pure_stage_a: bool,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
    boundary_depth: Option<usize>,
    boundary_dirs: &mut Vec<PathBuf>,
) {
    for idx in 0..snapshot.len() {
        let rec = &snapshot.records[idx];
        let keep_going = eval_indexed_record(
            snapshot.get_path(idx),
            snapshot.get_name_lower(idx),
            rec.kind,
            rec.size,
            rec.modified(),
            norm_root,
            effective_max_depth,
            show_hidden,
            opt_excludes,
            deprioritize_set,
            root_in_deprioritized,
            pure_stage_a,
            selector,
            ctx,
            entry_filter,
            collector,
            boundary_depth,
            boundary_dirs,
        );
        if !keep_going {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_indexed_slice(
    entries: &[IndexedEntry],
    norm_root: &Path,
    effective_max_depth: usize,
    show_hidden: bool,
    opt_excludes: &HashSet<&str>,
    deprioritize_set: &HashSet<&str>,
    root_in_deprioritized: bool,
    pure_stage_a: bool,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
    boundary_depth: Option<usize>,
    boundary_dirs: &mut Vec<PathBuf>,
) {
    for entry in entries {
        let keep_going = eval_indexed_record(
            &entry.path,
            &entry.name_lower,
            entry.kind,
            entry.size,
            entry.modified_secs.and_then(secs_to_system_time),
            norm_root,
            effective_max_depth,
            show_hidden,
            opt_excludes,
            deprioritize_set,
            root_in_deprioritized,
            pure_stage_a,
            selector,
            ctx,
            entry_filter,
            collector,
            boundary_depth,
            boundary_dirs,
        );
        if !keep_going {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_boundary_dirs(
    boundary_dirs: &[PathBuf],
    boundary_depth: usize,
    norm_root: &Path,
    root_meta: &fs::Metadata,
    effective_max_depth: usize,
    show_hidden: bool,
    opt_excludes: &HashSet<&str>,
    deprioritize_set: &HashSet<&str>,
    root_in_deprioritized: bool,
    disk_visit_budget: usize,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
) {
    #[cfg(not(unix))]
    let _ = root_meta;

    let mut tiers: [Vec<BfsDir>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for bdir in boundary_dirs {
        let in_deprioritized = !root_in_deprioritized
            && bdir
                .strip_prefix(norm_root)
                .is_ok_and(|rel| rel_path_is_deprioritized(rel, FileKind::Dir, deprioritize_set));
        let tier = if in_deprioritized {
            2
        } else {
            let name = bdir
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default();
            dir_priority_tier(name.as_ref(), deprioritize_set, root_in_deprioritized)
        };
        tiers[tier as usize].push(BfsDir {
            path: bdir.clone(),
            depth: boundary_depth,
            in_deprioritized,
        });
    }

    let mut seeds = Vec::with_capacity(tiers[0].len() + tiers[1].len() + tiers[2].len());
    for tier_dirs in tiers {
        seeds.extend(tier_dirs);
    }

    let params = FairBfsParams {
        norm_root,
        #[cfg(unix)]
        root_dev: root_meta.dev(),
        effective_max_depth,
        show_hidden,
        exclude_set: opt_excludes,
        root_in_excluded: false,
        deprioritize_set,
        root_in_deprioritized,
        disk_visit_budget,
    };
    walk_subtrees_fair_bfs(seeds, &params, selector, ctx, entry_filter, collector);
}

fn finish_indexed_search(collector: TopKCollector, ctx: &EvalContext) -> SearchOutcome {
    let overflowed = collector.overflowed();
    SearchOutcome {
        hits: collector.into_sorted_hits(),
        visited: ctx.visited_entries,
        truncated: ctx.truncated || overflowed,
        had_errors: ctx.had_errors,
        cancelled: ctx.is_cancelled(),
    }
}

#[cfg(test)]
pub(super) fn snapshot_covers_query(
    snapshot: &IndexSnapshot,
    policy: &IndexPolicy,
    norm_root: &Path,
    effective_max_depth: usize,
    options: &SearchOptions,
) -> bool {
    snapshot_covered_depth(snapshot, policy, norm_root, effective_max_depth, options).is_some()
}

/// Returns the maximum relative depth under `norm_root` guaranteed to be present in `snapshot`
/// (`policy.max_depth - offset_depth`), or `None` if the query must fall back to disk traversal.
fn snapshot_covered_depth(
    snapshot: &IndexSnapshot,
    policy: &IndexPolicy,
    norm_root: &Path,
    effective_max_depth: usize,
    options: &SearchOptions,
) -> Option<usize> {
    if snapshot.truncated || effective_max_depth > policy.max_depth {
        return None;
    }

    let policy_excludes: HashSet<&str> = policy.exclude_dirs.iter().map(String::as_str).collect();
    let opt_excludes: HashSet<&str> = options.exclude_dirs.iter().map(String::as_str).collect();

    if !policy_excludes.is_subset(&opt_excludes) {
        return None;
    }

    let root_in_excluded = norm_root.components().any(|c| match c {
        Component::Normal(seg) => seg
            .to_str()
            .is_some_and(|s| policy_excludes.contains(s) || opt_excludes.contains(s)),
        _ => false,
    });
    if root_in_excluded {
        return None;
    }

    let mut best_remaining: Option<usize> = None;
    for idx_root in &snapshot.roots {
        let Ok(rel) = norm_root.strip_prefix(idx_root) else {
            continue;
        };
        let offset_depth = rel.components().count();
        if offset_depth >= policy.max_depth {
            continue;
        }
        if path_chain_same_fs_without_symlinks(idx_root, rel) {
            let remaining = policy.max_depth - offset_depth;
            best_remaining = Some(best_remaining.map_or(remaining, |cur| cur.max(remaining)));
        }
    }

    best_remaining
}

fn path_chain_same_fs_without_symlinks(idx_root: &Path, rel: &Path) -> bool {
    let Ok(idx_meta) = fs::metadata(idx_root) else {
        return false;
    };
    if !idx_meta.is_dir() {
        return false;
    }
    #[cfg(unix)]
    let root_dev = idx_meta.dev();

    let mut current = idx_root.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                current.push(seg);
                let Ok(meta) = fs::symlink_metadata(&current) else {
                    return false;
                };
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return false;
                }
                #[cfg(unix)]
                if meta.dev() != root_dev {
                    return false;
                }
            }
            Component::CurDir => continue,
            _ => return false,
        }
    }
    true
}

fn rel_path_allowed(
    rel: &Path,
    kind: FileKind,
    show_hidden: bool,
    exclude_set: &HashSet<&str>,
) -> bool {
    let mut comps = rel.components().peekable();
    while let Some(comp) = comps.next() {
        let Component::Normal(seg) = comp else {
            continue;
        };
        let name = seg.to_string_lossy();
        if !show_hidden && name.starts_with('.') {
            return false;
        }
        let is_dir_component = comps.peek().is_some() || kind == FileKind::Dir;
        if is_dir_component && exclude_set.contains(name.as_ref()) {
            return false;
        }
    }
    true
}
