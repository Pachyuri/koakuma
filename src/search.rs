//! In-memory filtering, fair round-robin BFS traversal, Top-K ranking, and sorting.

use crate::fs_util::is_virtual_fs_path;
use crate::indexer::IndexManager;
pub use crate::matcher::UNLIMITED_SEARCH_RESULTS;
use crate::matcher::{EntryMeta, EvalContext, FileKind, QueryBudget, Selector, TriBool};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::SystemTime;

/// External pre-filter applied to candidate entries before hits count toward
/// [`QueryBudget::max_results`].
pub trait EntryFilter {
    fn matches_entry(&self, name: &str, is_dir: bool) -> bool;
}

impl<F> EntryFilter for F
where
    F: Fn(&str, bool) -> bool,
{
    fn matches_entry(&self, name: &str, is_dir: bool) -> bool {
        self(name, is_dir)
    }
}

/// Plain, `Send`-safe search result item produced by background worker threads.
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub name: String,
    pub path: PathBuf,
    pub kind: FileKind,
    pub is_dir: bool,
    pub is_hidden: bool,
    pub size: u64,
    pub modified: Option<SystemTime>,
    pub score: i32,
}

impl SearchHit {
    pub fn to_entry_meta(&self, root: &Path) -> EntryMeta {
        EntryMeta::from_snapshot(
            self.path.clone(),
            Some(root),
            self.kind,
            self.size,
            self.modified,
        )
    }
}

/// Outcome of a filter or recursive search operation.
#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub hits: Vec<SearchHit>,
    pub visited: usize,
    pub truncated: bool,
    /// At least one entry could not be inspected or evaluated definitively.
    pub had_errors: bool,
    pub cancelled: bool,
}

/// Options controlling recursive search traversal and budgets.
///
/// Defaults are policy-agnostic (`exclude_dirs` and `deprioritize_dirs` are empty); callers
/// targeting a Linux desktop can populate them from [`crate::presets`].
#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub show_hidden: bool,
    pub max_depth: usize,
    pub exclude_dirs: Vec<String>,
    /// Policy-driven directory names visited last during traversal and mildly penalized in
    /// ranking (automatically exempted when `root` itself is inside one of these directories).
    pub deprioritize_dirs: Vec<String>,
    pub budget: QueryBudget,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            show_hidden: false,
            max_depth: 8,
            exclude_dirs: Vec::new(),
            deprioritize_dirs: Vec::new(),
            budget: QueryBudget::default(),
        }
    }
}

/// Engine-level sort field for [`sort_search_hits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitSortField {
    Name,
    Size,
    Modified,
    Kind,
}

/// Single sort criterion in a multi-key sort chain for [`sort_search_hits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitSortKey {
    pub field: HitSortField,
    pub ascending: bool,
}

fn file_kind_sort_rank(kind: FileKind) -> u8 {
    match kind {
        FileKind::Dir => 0,
        FileKind::RegularFile => 1,
        FileKind::Symlink => 2,
        FileKind::Fifo => 3,
        FileKind::Socket => 4,
        FileKind::CharDevice => 5,
        FileKind::BlockDevice => 6,
        FileKind::Other => 7,
    }
}

/// Sort [`SearchHit`] items (folders first, non-hidden before hidden, then requested `sort_keys`,
/// then natural case-insensitive name and path).
pub fn sort_search_hits(hits: &mut [SearchHit], sort_keys: &[HitSortKey]) {
    hits.sort_by(|a, b| {
        let group = b
            .is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.is_hidden.cmp(&b.is_hidden));
        if !group.is_eq() {
            return group;
        }
        for key in sort_keys {
            let ord = match key.field {
                HitSortField::Name => natord::compare_ignore_case(&a.name, &b.name),
                HitSortField::Size => a.size.cmp(&b.size),
                HitSortField::Modified => a.modified.cmp(&b.modified),
                HitSortField::Kind => file_kind_sort_rank(a.kind)
                    .cmp(&file_kind_sort_rank(b.kind))
                    .then_with(|| {
                        let ext_a = a.path.extension().and_then(|e| e.to_str()).unwrap_or("");
                        let ext_b = b.path.extension().and_then(|e| e.to_str()).unwrap_or("");
                        natord::compare_ignore_case(ext_a, ext_b)
                    }),
            };
            if !ord.is_eq() {
                return if key.ascending { ord } else { ord.reverse() };
            }
        }
        natord::compare_ignore_case(&a.name, &b.name)
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.path.cmp(&b.path))
    });
}

/// Fair per-turn visit slice per top-level subtree during cold disk search so an unknown
/// flat directory with tens of thousands of entries cannot starve sibling subtrees.
pub(crate) const SUBTREE_ROUND_ROBIN_SLICE: usize = 256;

/// Upper bound on concurrently paused `ReadDir` handles across top-level subtrees to stay
/// well below typical `ulimit -n` file descriptor limits even on huge directory fan-outs.
const MAX_OPEN_PAUSED_READDIRS: usize = 64;

/// Mild score penalty applied to hits inside `deprioritize_dirs` when not exempted.
pub(crate) const DEPRIORITIZED_SCORE_PENALTY: i32 = 40;
const DEPTH_SCORE_STEP: i32 = 2;
const MAX_DEPTH_SCORE_PENALTY: i32 = 16;

/// Calibrated recursive search score combining selector bare-term relevance, gentle depth
/// preference, and policy-driven deprioritization penalty.
#[inline]
pub(crate) fn recursive_hit_score(base_score: i32, depth: usize, is_deprioritized: bool) -> i32 {
    let depth_penalty = ((depth.saturating_sub(1)) as i32)
        .saturating_mul(DEPTH_SCORE_STEP)
        .min(MAX_DEPTH_SCORE_PENALTY);
    let deprio_penalty = if is_deprioritized {
        DEPRIORITIZED_SCORE_PENALTY
    } else {
        0
    };
    base_score - depth_penalty - deprio_penalty
}

/// Returns `true` when any normal path segment in `path` matches `dir_set`.
/// Matches only `Component::Normal` so a hand-edited `"/"` cannot match `Component::RootDir`.
pub(crate) fn path_has_dir_component(path: &Path, dir_set: &HashSet<&str>) -> bool {
    if dir_set.is_empty() {
        return false;
    }
    path.components().any(|c| match c {
        Component::Normal(seg) => seg.to_str().is_some_and(|s| dir_set.contains(s)),
        _ => false,
    })
}

/// Returns `true` when `rel` passes through (or is itself) a directory in `deprioritize_set`.
/// Regular files sharing a name with a deprioritized directory are not penalized.
pub(crate) fn rel_path_is_deprioritized(
    rel: &Path,
    kind: FileKind,
    deprioritize_set: &HashSet<&str>,
) -> bool {
    if deprioritize_set.is_empty() {
        return false;
    }
    let mut comps = rel.components().peekable();
    while let Some(comp) = comps.next() {
        let Component::Normal(seg) = comp else {
            continue;
        };
        let is_dir_component = comps.peek().is_some() || kind == FileKind::Dir;
        if is_dir_component && seg.to_str().is_some_and(|s| deprioritize_set.contains(s)) {
            return true;
        }
    }
    false
}

/// O(1) per-level directory priority tier using only directory name and policy (zero extra I/O):
/// - Tier 0: normal non-hidden directories
/// - Tier 1: regular hidden directories (e.g. `.codex`, `.gemini`, `.config`)
/// - Tier 2: policy-deprioritized directories (when not exempted)
#[inline]
pub(crate) fn dir_priority_tier(
    name: &str,
    deprioritize_set: &HashSet<&str>,
    exempt_deprioritize: bool,
) -> u8 {
    if !exempt_deprioritize && deprioritize_set.contains(name) {
        2
    } else if name.starts_with('.') {
        1
    } else {
        0
    }
}

enum TopKStorage {
    /// Unlimited collection mode (`UNLIMITED_SEARCH_RESULTS`): zero heap overhead while
    /// scanning, sorted once at the end in `into_sorted_hits()`.
    Unlimited(Vec<WorstFirstHit>),
    /// Bounded top-K max-heap keeping memory strictly `O(max_results)`.
    Bounded {
        max_results: usize,
        heap: BinaryHeap<WorstFirstHit>,
    },
}

/// Top-K (or unlimited) search hit collector ranked by relevance score (descending),
/// directories before files, and lowercased display name (ascending).
pub(crate) struct TopKCollector {
    storage: TopKStorage,
    overflowed: bool,
}

#[derive(Debug)]
struct WorstFirstHit {
    hit: SearchHit,
    name_lower: String,
}

impl PartialEq for WorstFirstHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for WorstFirstHit {}

impl PartialOrd for WorstFirstHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WorstFirstHit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .hit
            .score
            .cmp(&self.hit.score)
            .then_with(|| other.hit.is_dir.cmp(&self.hit.is_dir))
            .then_with(|| self.name_lower.cmp(&other.name_lower))
    }
}

impl TopKCollector {
    pub(crate) fn new(max_results: usize) -> Self {
        let storage = if max_results == UNLIMITED_SEARCH_RESULTS {
            TopKStorage::Unlimited(Vec::new())
        } else {
            TopKStorage::Bounded {
                max_results,
                heap: BinaryHeap::with_capacity(max_results.min(1024)),
            }
        };
        Self {
            storage,
            overflowed: false,
        }
    }

    pub(crate) fn push(&mut self, hit: SearchHit) {
        match &mut self.storage {
            TopKStorage::Unlimited(items) => {
                items.push(WorstFirstHit {
                    name_lower: hit.name.to_lowercase(),
                    hit,
                });
            }
            TopKStorage::Bounded { max_results, heap } => {
                if *max_results == 0 {
                    self.overflowed = true;
                    return;
                }
                let candidate = WorstFirstHit {
                    name_lower: hit.name.to_lowercase(),
                    hit,
                };
                if heap.len() < *max_results {
                    heap.push(candidate);
                    return;
                }
                self.overflowed = true;
                if let Some(mut worst) = heap.peek_mut() {
                    if candidate < *worst {
                        *worst = candidate;
                    }
                }
            }
        }
    }

    pub(crate) fn overflowed(&self) -> bool {
        self.overflowed
    }

    pub(crate) fn into_sorted_hits(self) -> Vec<SearchHit> {
        match self.storage {
            TopKStorage::Unlimited(mut items) => {
                items.sort_unstable();
                items.into_iter().map(|entry| entry.hit).collect()
            }
            TopKStorage::Bounded { heap, .. } => heap
                .into_sorted_vec()
                .into_iter()
                .map(|entry| entry.hit)
                .collect(),
        }
    }
}

/// Fast subsequence fuzzy match with prefix & word-boundary bonus.
pub fn fuzzy_score(query: &str, text: &str) -> Option<i32> {
    let q: Vec<char> = query.to_lowercase().chars().collect();
    if q.is_empty() {
        return Some(0);
    }
    let t: Vec<char> = text.to_lowercase().chars().collect();

    let mut qi = 0;
    let mut score = 0i32;
    let mut consecutive = 0i32;

    for (ti, &tc) in t.iter().enumerate() {
        if qi < q.len() && tc == q[qi] {
            score += 10 + consecutive * 6;
            if ti == 0 {
                score += 25;
            } else if matches!(t[ti - 1], '/' | '_' | '-' | '.' | ' ') {
                score += 15;
            }
            consecutive += 1;
            qi += 1;
        } else {
            consecutive = 0;
        }
    }

    if qi == q.len() {
        Some(score - (t.len() as i32 / 3))
    } else {
        None
    }
}

/// Filter an already-loaded slice of `EntryMeta` (current directory filter mode, zero directory walk).
pub fn filter_entries(
    entries: &[EntryMeta],
    selector: &Selector,
    ctx: &mut EvalContext,
) -> SearchOutcome {
    filter_entries_with_filter(entries, selector, ctx, None)
}

/// Filter an already-loaded slice of `EntryMeta`, optionally pre-filtering by [`EntryFilter`]
/// before entries count toward `budget.max_results`.
pub fn filter_entries_with_filter(
    entries: &[EntryMeta],
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
) -> SearchOutcome {
    filter_entries_with_filter_and_aliases(entries, None, selector, ctx, entry_filter)
}

/// Filter an already-loaded slice of `EntryMeta` with optional parallel display-name aliases
/// (`aliases[i]` corresponding to `entries[i]`).
pub fn filter_entries_with_filter_and_aliases(
    entries: &[EntryMeta],
    aliases: Option<&[Option<String>]>,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
) -> SearchOutcome {
    filter_entries_internal(entries, aliases, selector, ctx, entry_filter, false)
}

/// Filter an already-loaded slice of `EntryMeta` using strictly Stage-A metadata evaluation
/// (`Selector::eval_stage_a`, zero filesystem IO).
pub fn filter_entries_stage_a_only(
    entries: &[EntryMeta],
    aliases: Option<&[Option<String>]>,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
) -> SearchOutcome {
    filter_entries_internal(entries, aliases, selector, ctx, entry_filter, true)
}

fn filter_entries_internal(
    entries: &[EntryMeta],
    aliases: Option<&[Option<String>]>,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    stage_a_only: bool,
) -> SearchOutcome {
    let mut collector = TopKCollector::new(ctx.budget.max_results);
    let bare_terms = aliases.and_then(|_| selector.simple_bare_terms());

    for (idx, entry) in entries.iter().enumerate() {
        if ctx.is_cancelled() {
            break;
        }
        if ctx.visited_entries >= ctx.budget.max_visited_entries || ctx.budget.max_results == 0 {
            ctx.truncated = true;
            break;
        }
        ctx.visited_entries += 1;

        let is_dir = entry.kind == FileKind::Dir;
        if let Some(filter) = entry_filter {
            if !filter.matches_entry(&entry.name, is_dir) {
                continue;
            }
        }

        let verdict = if stage_a_only {
            selector.eval_stage_a(entry, ctx)
        } else {
            selector.eval_full(entry, ctx)
        };
        if ctx.is_cancelled() {
            break;
        }

        if verdict == TriBool::Unknown && !ctx.truncated {
            ctx.had_errors = true;
        }
        let mut matched = verdict == TriBool::True;
        let mut alias_score: Option<i32> = None;
        if !matched {
            if let (Some(terms), Some(Some(alias))) =
                (bare_terms, aliases.and_then(|slice| slice.get(idx)))
            {
                let alias_lower = alias.to_lowercase();
                if terms
                    .iter()
                    .all(|t| entry.name_lower.contains(t) || alias_lower.contains(t))
                {
                    matched = true;
                    let mut score = 0i32;
                    for t in terms {
                        if alias_lower == *t {
                            score += 100;
                        } else if alias_lower.starts_with(t) {
                            score += 60;
                        } else if alias_lower.contains(t) {
                            score += 30;
                        } else if let Some(fz) = fuzzy_score(t, &alias_lower) {
                            score += fz;
                        }
                    }
                    alias_score = Some(score);
                }
            }
        }
        if matched {
            let score = alias_score.unwrap_or_else(|| selector.relevance_score(entry));
            collector.push(SearchHit {
                name: entry.name.clone(),
                path: entry.path.clone(),
                kind: entry.kind,
                is_dir,
                is_hidden: entry.name.starts_with('.'),
                size: entry.size,
                modified: entry.modified,
                score,
            });
        }
    }

    finish_search(collector, ctx)
}

/// Recursively search under `root` on disk using `Selector` + `QueryBudget` + fair round-robin BFS.
pub fn recursive_search(
    root: &Path,
    selector: &Selector,
    options: &SearchOptions,
    cancel: Arc<AtomicU64>,
    generation: u64,
) -> SearchOutcome {
    recursive_search_with_index(None, root, selector, options, cancel, generation, None)
}

/// Recursively search under `root` on disk, applying an optional [`EntryFilter`] before hits count
/// toward `budget.max_results`.
pub fn recursive_search_with_filter(
    root: &Path,
    selector: &Selector,
    options: &SearchOptions,
    cancel: Arc<AtomicU64>,
    generation: u64,
    entry_filter: Option<&dyn EntryFilter>,
) -> SearchOutcome {
    recursive_search_with_index(
        None,
        root,
        selector,
        options,
        cancel,
        generation,
        entry_filter,
    )
}

/// Recursively search under `root`, consulting `index` first when provided and falling back to
/// fair round-robin BFS disk traversal when the active snapshot does not cover the query.
pub fn recursive_search_with_index(
    index: Option<&IndexManager>,
    root: &Path,
    selector: &Selector,
    options: &SearchOptions,
    cancel: Arc<AtomicU64>,
    generation: u64,
    entry_filter: Option<&dyn EntryFilter>,
) -> SearchOutcome {
    if let Some(mgr) = index {
        if let Some(outcome) = mgr.query_indexed_subtree(
            root,
            selector,
            options,
            Arc::clone(&cancel),
            generation,
            entry_filter,
        ) {
            return outcome;
        }
    }

    // Normalize spelling-only trailing slash or dot while preserving symlinked root path.
    let root: PathBuf = root.components().collect();
    let mut ctx =
        EvalContext::with_cancellation(root.clone(), options.budget.clone(), cancel, generation);
    let root = root.as_path();

    if ctx.is_cancelled() {
        return finish_search(TopKCollector::new(0), &ctx);
    }
    if ctx.budget.max_visited_entries == 0 || ctx.budget.max_results == 0 {
        ctx.truncated = true;
        return finish_search(TopKCollector::new(0), &ctx);
    }
    let effective_max_depth = match selector.max_depth_bound() {
        Some(bound) => options.max_depth.min(bound),
        None => options.max_depth,
    };
    if effective_max_depth == 0 || is_virtual_fs_path(root) {
        return finish_search(TopKCollector::new(0), &ctx);
    }
    // Follow the root itself if it is a symlink to a directory (preserving logical paths),
    // while keeping symlink non-following for all descendants to prevent symlink loops.
    let root_meta = match std::fs::metadata(root) {
        Ok(meta) => meta,
        Err(_) => {
            ctx.had_errors = true;
            return finish_search(TopKCollector::new(0), &ctx);
        }
    };
    if !root_meta.is_dir() {
        return finish_search(TopKCollector::new(0), &ctx);
    }
    // The requested root may reach a virtual filesystem through '..' or a symlink.
    if root.canonicalize().is_ok_and(|p| is_virtual_fs_path(&p)) {
        return finish_search(TopKCollector::new(0), &ctx);
    }

    let effective_show_hidden = options.show_hidden || selector.explicitly_targets_hidden();
    let exclude_set: HashSet<&str> = options.exclude_dirs.iter().map(String::as_str).collect();
    let deprioritize_set: HashSet<&str> = options
        .deprioritize_dirs
        .iter()
        .map(String::as_str)
        .collect();
    let root_in_excluded = path_has_dir_component(root, &exclude_set);
    let root_in_deprioritized = path_has_dir_component(root, &deprioritize_set);

    let mut collector = TopKCollector::new(ctx.budget.max_results);
    let mut disk_visited = 0usize;
    let params = FairBfsParams {
        norm_root: root,
        #[cfg(unix)]
        root_dev: root_meta.dev(),
        effective_max_depth,
        show_hidden: effective_show_hidden,
        exclude_set: &exclude_set,
        root_in_excluded,
        deprioritize_set: &deprioritize_set,
        root_in_deprioritized,
        disk_visit_budget: ctx.budget.max_visited_entries,
    };

    // Level 1: scan `root`'s direct entries first, collecting direct subdirectories into
    // priority-tiered top-level subtrees for fair round-robin BFS.
    let mut top_tiers: [Vec<BfsDir>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    match std::fs::read_dir(root) {
        Ok(rd) => {
            for item in rd {
                if ctx.is_cancelled() {
                    break;
                }
                let dir_entry = match item {
                    Ok(e) => e,
                    Err(_) => {
                        ctx.had_errors = true;
                        continue;
                    }
                };
                let file_name = dir_entry.file_name();
                let child_path = root.join(&file_name);
                let meta = match std::fs::symlink_metadata(&child_path) {
                    Ok(m) => m,
                    Err(_) => {
                        ctx.had_errors = true;
                        continue;
                    }
                };
                #[cfg(unix)]
                if meta.dev() != params.root_dev {
                    continue;
                }
                let name = file_name.to_string_lossy();
                let is_dir = meta.file_type().is_dir();
                if is_virtual_fs_path(&child_path)
                    || (!params.show_hidden && name.starts_with('.'))
                    || (!params.root_in_excluded
                        && is_dir
                        && params.exclude_set.contains(name.as_ref()))
                {
                    continue;
                }

                if disk_visited >= params.disk_visit_budget {
                    ctx.truncated = true;
                    break;
                }
                disk_visited += 1;
                ctx.visited_entries += 1;

                let child_in_deprioritized = is_dir
                    && !params.root_in_deprioritized
                    && params.deprioritize_set.contains(name.as_ref());

                if is_dir && 1 < params.effective_max_depth {
                    let tier = dir_priority_tier(
                        name.as_ref(),
                        params.deprioritize_set,
                        params.root_in_deprioritized,
                    );
                    top_tiers[tier as usize].push(BfsDir {
                        path: child_path.clone(),
                        depth: 1,
                        in_deprioritized: child_in_deprioritized,
                    });
                }

                evaluate_walk_entry(
                    child_path,
                    &meta,
                    child_in_deprioritized,
                    root,
                    selector,
                    &mut ctx,
                    entry_filter,
                    &mut collector,
                );
                if ctx.is_cancelled() {
                    break;
                }
            }
        }
        Err(_) => {
            ctx.had_errors = true;
        }
    }

    if !ctx.is_cancelled() && !ctx.truncated && effective_max_depth > 1 {
        let mut seeds =
            Vec::with_capacity(top_tiers[0].len() + top_tiers[1].len() + top_tiers[2].len());
        for tier_dirs in top_tiers {
            seeds.extend(tier_dirs);
        }
        walk_subtrees_fair_bfs_seeds(
            seeds,
            &params,
            &mut disk_visited,
            selector,
            &mut ctx,
            entry_filter,
            &mut collector,
        );
    }

    finish_search(collector, &ctx)
}

pub(crate) struct FairBfsParams<'a> {
    pub(crate) norm_root: &'a Path,
    #[cfg(unix)]
    pub(crate) root_dev: u64,
    pub(crate) effective_max_depth: usize,
    pub(crate) show_hidden: bool,
    pub(crate) exclude_set: &'a HashSet<&'a str>,
    pub(crate) root_in_excluded: bool,
    pub(crate) deprioritize_set: &'a HashSet<&'a str>,
    pub(crate) root_in_deprioritized: bool,
    pub(crate) disk_visit_budget: usize,
}

#[derive(Debug)]
pub(crate) struct BfsDir {
    pub(crate) path: PathBuf,
    pub(crate) depth: usize,
    pub(crate) in_deprioritized: bool,
}

struct ActiveDir {
    dir: BfsDir,
    reader: std::fs::ReadDir,
}

struct SubtreeBfs {
    active: Option<ActiveDir>,
    pending_level: VecDeque<BfsDir>,
    next_level_tiers: [Vec<BfsDir>; 3],
}

impl SubtreeBfs {
    fn new(root_dir: BfsDir) -> Self {
        let mut pending_level = VecDeque::with_capacity(1);
        pending_level.push_back(root_dir);
        Self {
            active: None,
            pending_level,
            next_level_tiers: [Vec::new(), Vec::new(), Vec::new()],
        }
    }

    fn has_more(&self) -> bool {
        self.active.is_some()
            || !self.pending_level.is_empty()
            || !self.next_level_tiers[0].is_empty()
            || !self.next_level_tiers[1].is_empty()
            || !self.next_level_tiers[2].is_empty()
    }

    fn pop_next_dir(&mut self) -> Option<BfsDir> {
        if let Some(dir) = self.pending_level.pop_front() {
            return Some(dir);
        }
        let next_len = self.next_level_tiers[0].len()
            + self.next_level_tiers[1].len()
            + self.next_level_tiers[2].len();
        if next_len == 0 {
            return None;
        }
        self.pending_level.reserve(next_len);
        for tier in &mut self.next_level_tiers {
            self.pending_level.extend(tier.drain(..));
        }
        self.pending_level.pop_front()
    }
}

enum SubtreeTurnStatus {
    Completed,
    Yielded,
    Stopped,
}

/// Fair round-robin BFS over seed directories (used by both cold recursive search and
/// index boundary continuation walks).
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk_subtrees_fair_bfs(
    seed_dirs: Vec<BfsDir>,
    params: &FairBfsParams<'_>,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
) {
    let mut disk_visited = 0usize;
    walk_subtrees_fair_bfs_seeds(
        seed_dirs,
        params,
        &mut disk_visited,
        selector,
        ctx,
        entry_filter,
        collector,
    );
}

#[allow(clippy::too_many_arguments)]
fn walk_subtrees_fair_bfs_seeds(
    seed_dirs: Vec<BfsDir>,
    params: &FairBfsParams<'_>,
    disk_visited: &mut usize,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
) {
    if seed_dirs.is_empty() || ctx.is_cancelled() {
        return;
    }

    let mut queue: VecDeque<SubtreeBfs> = seed_dirs.into_iter().map(SubtreeBfs::new).collect();
    let mut open_readdirs = 0usize;

    while let Some(mut subtree) = queue.pop_front() {
        if ctx.is_cancelled() {
            break;
        }
        match advance_subtree_slice(
            &mut subtree,
            params,
            disk_visited,
            &mut open_readdirs,
            selector,
            ctx,
            entry_filter,
            collector,
        ) {
            SubtreeTurnStatus::Completed => {}
            SubtreeTurnStatus::Yielded => {
                if subtree.has_more() {
                    queue.push_back(subtree);
                }
            }
            SubtreeTurnStatus::Stopped => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_subtree_slice(
    subtree: &mut SubtreeBfs,
    params: &FairBfsParams<'_>,
    disk_visited: &mut usize,
    open_readdirs: &mut usize,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
) -> SubtreeTurnStatus {
    let mut turn_visited = 0usize;

    loop {
        if ctx.is_cancelled() {
            return SubtreeTurnStatus::Stopped;
        }

        if subtree.active.is_none() {
            if turn_visited >= SUBTREE_ROUND_ROBIN_SLICE {
                return if subtree.has_more() {
                    SubtreeTurnStatus::Yielded
                } else {
                    SubtreeTurnStatus::Completed
                };
            }
            let Some(next_dir) = subtree.pop_next_dir() else {
                return SubtreeTurnStatus::Completed;
            };
            if next_dir.depth >= params.effective_max_depth {
                continue;
            }
            match std::fs::read_dir(&next_dir.path) {
                Ok(reader) => {
                    *open_readdirs += 1;
                    subtree.active = Some(ActiveDir {
                        dir: next_dir,
                        reader,
                    });
                }
                Err(_) => {
                    ctx.had_errors = true;
                    continue;
                }
            }
        }

        let Some(active) = subtree.active.as_mut() else {
            continue;
        };

        let next_item = active.reader.next();
        let Some(item) = next_item else {
            subtree.active = None;
            *open_readdirs = open_readdirs.saturating_sub(1);
            continue;
        };

        let dir_entry = match item {
            Ok(e) => e,
            Err(_) => {
                ctx.had_errors = true;
                continue;
            }
        };

        let file_name = dir_entry.file_name();
        let child_path = active.dir.path.join(&file_name);
        let meta = match std::fs::symlink_metadata(&child_path) {
            Ok(m) => m,
            Err(_) => {
                ctx.had_errors = true;
                continue;
            }
        };
        #[cfg(unix)]
        if meta.dev() != params.root_dev {
            continue;
        }
        let name = file_name.to_string_lossy();
        let is_dir = meta.file_type().is_dir();
        if is_virtual_fs_path(&child_path)
            || (!params.show_hidden && name.starts_with('.'))
            || (!params.root_in_excluded && is_dir && params.exclude_set.contains(name.as_ref()))
        {
            continue;
        }

        if *disk_visited >= params.disk_visit_budget {
            ctx.truncated = true;
            return SubtreeTurnStatus::Stopped;
        }
        *disk_visited += 1;
        ctx.visited_entries += 1;
        turn_visited += 1;

        let child_depth = active.dir.depth + 1;
        let child_in_deprioritized = active.dir.in_deprioritized
            || (is_dir
                && !params.root_in_deprioritized
                && params.deprioritize_set.contains(name.as_ref()));

        if is_dir && child_depth < params.effective_max_depth {
            let tier = dir_priority_tier(
                name.as_ref(),
                params.deprioritize_set,
                params.root_in_deprioritized,
            );
            subtree.next_level_tiers[tier as usize].push(BfsDir {
                path: child_path.clone(),
                depth: child_depth,
                in_deprioritized: child_in_deprioritized,
            });
        }

        evaluate_walk_entry(
            child_path,
            &meta,
            child_in_deprioritized,
            params.norm_root,
            selector,
            ctx,
            entry_filter,
            collector,
        );
        if ctx.is_cancelled() {
            return SubtreeTurnStatus::Stopped;
        }

        if turn_visited >= SUBTREE_ROUND_ROBIN_SLICE && *open_readdirs <= MAX_OPEN_PAUSED_READDIRS {
            return SubtreeTurnStatus::Yielded;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_walk_entry(
    child_path: PathBuf,
    meta: &std::fs::Metadata,
    in_deprioritized: bool,
    norm_root: &Path,
    selector: &Selector,
    ctx: &mut EvalContext,
    entry_filter: Option<&dyn EntryFilter>,
    collector: &mut TopKCollector,
) {
    let entry_meta = EntryMeta::from_metadata(child_path, Some(norm_root), meta);
    if let Some(filter) = entry_filter {
        if !filter.matches_entry(&entry_meta.name, entry_meta.kind == FileKind::Dir) {
            return;
        }
    }

    let verdict = selector.eval_full(&entry_meta, ctx);
    if ctx.is_cancelled() {
        return;
    }

    if verdict == TriBool::Unknown && !ctx.truncated {
        ctx.had_errors = true;
    }
    if verdict == TriBool::True {
        let is_dir = entry_meta.kind == FileKind::Dir;
        let display_name = entry_meta.normalized_rel_path(norm_root);
        let score = recursive_hit_score(
            selector.relevance_score(&entry_meta),
            entry_meta.depth,
            in_deprioritized,
        );
        collector.push(SearchHit {
            name: display_name,
            path: entry_meta.path,
            kind: entry_meta.kind,
            is_dir,
            is_hidden: entry_meta.name.starts_with('.'),
            size: entry_meta.size,
            modified: entry_meta.modified,
            score,
        });
    }
}

fn finish_search(collector: TopKCollector, ctx: &EvalContext) -> SearchOutcome {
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
mod tests {
    use super::*;
    use crate::fs_util::test_support::TestTempDir;
    use crate::presets::{linux_desktop_default_deprioritize_dirs, linux_desktop_default_excludes};
    use std::fs;

    #[test]
    fn entry_filter_runs_before_max_results_cap_in_filter_and_recursive_search() {
        let root = TestTempDir::new("search-filter");
        for i in 0..5 {
            fs::write(root.join(format!("a_{i}.txt")), b"x").unwrap();
        }
        fs::write(root.join("z_target.rs"), b"fn main() {}").unwrap();

        let rs_filter = |name: &str, is_dir: bool| is_dir || name.ends_with(".rs");
        let selector = Selector::parse("file:").unwrap();
        let budget = QueryBudget {
            max_results: 1,
            max_visited_entries: 100,
            ..QueryBudget::default()
        };

        let metas: Vec<EntryMeta> = (0..5)
            .map(|i| {
                EntryMeta::from_snapshot(
                    root.join(format!("a_{i}.txt")),
                    Some(&root),
                    FileKind::RegularFile,
                    1,
                    None,
                )
            })
            .chain(std::iter::once(EntryMeta::from_snapshot(
                root.join("z_target.rs"),
                Some(&root),
                FileKind::RegularFile,
                12,
                None,
            )))
            .collect();
        let mut ctx = EvalContext::new(root.to_path_buf(), budget.clone());
        let filter_out = filter_entries_with_filter(&metas, &selector, &mut ctx, Some(&rs_filter));
        assert_eq!(filter_out.hits.len(), 1);
        assert_eq!(filter_out.hits[0].name, "z_target.rs");

        let opts = SearchOptions {
            show_hidden: false,
            max_depth: 4,
            exclude_dirs: Vec::new(),
            deprioritize_dirs: Vec::new(),
            budget,
        };
        let cancel = Arc::new(AtomicU64::new(0));
        let rec_out =
            recursive_search_with_filter(&root, &selector, &opts, cancel, 0, Some(&rs_filter));
        assert_eq!(rec_out.hits.len(), 1);
        assert_eq!(rec_out.hits[0].name, "z_target.rs");
    }

    #[test]
    fn filter_bare_term_matches_display_alias_while_explicit_selectors_use_real_name() {
        let root = PathBuf::from("/tmp/koakuma-alias-filter-test");
        let metas = vec![
            EntryMeta::from_snapshot(root.join("Documents"), Some(&root), FileKind::Dir, 0, None),
            EntryMeta::from_snapshot(
                root.join("notes.txt"),
                Some(&root),
                FileKind::RegularFile,
                12,
                None,
            ),
        ];
        let aliases = vec![Some("个人文档".to_string()), Some("学习笔记".to_string())];

        let sel_alias = Selector::parse("文档").unwrap();
        let mut ctx = EvalContext::new(root.clone(), QueryBudget::default());
        let out = filter_entries_with_filter_and_aliases(
            &metas,
            Some(&aliases),
            &sel_alias,
            &mut ctx,
            None,
        );
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].name, "Documents");
        assert_eq!(out.hits[0].path, root.join("Documents"));

        let sel_real = Selector::parse("docu").unwrap();
        let mut ctx = EvalContext::new(root.clone(), QueryBudget::default());
        let out = filter_entries_with_filter_and_aliases(
            &metas,
            Some(&aliases),
            &sel_real,
            &mut ctx,
            None,
        );
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].name, "Documents");

        for query in ["name:文档", "path:文档", "ext:笔记", "name:笔记"] {
            let sel = Selector::parse(query).unwrap();
            let mut ctx = EvalContext::new(root.clone(), QueryBudget::default());
            let out = filter_entries_with_filter_and_aliases(
                &metas,
                Some(&aliases),
                &sel,
                &mut ctx,
                None,
            );
            assert!(
                out.hits.is_empty(),
                "explicit selector {query} must not match display_name aliases"
            );
        }
    }

    #[test]
    fn filter_stage_a_only_never_probes_filesystem_for_io_predicates() {
        let root = TestTempDir::new("stage-a");
        let sub = root.join("repo");
        fs::create_dir_all(sub.join(".git")).unwrap();
        let file = root.join("hello.txt");
        fs::write(&file, b"needle-token").unwrap();

        let metas = vec![
            EntryMeta::from_snapshot(sub.clone(), Some(&root), FileKind::Dir, 0, None),
            EntryMeta::from_snapshot(file.clone(), Some(&root), FileKind::RegularFile, 12, None),
        ];

        let sel_ext = Selector::parse("ext:txt").unwrap();
        let mut ctx = EvalContext::new(root.to_path_buf(), QueryBudget::default());
        let out = filter_entries_stage_a_only(&metas, None, &sel_ext, &mut ctx, None);
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].name, "hello.txt");

        for query in ["child:.git", "content:needle-token"] {
            let sel = Selector::parse(query).unwrap();
            let mut ctx = EvalContext::new(root.to_path_buf(), QueryBudget::default());
            let out = filter_entries_stage_a_only(&metas, None, &sel, &mut ctx, None);
            assert!(
                out.hits.is_empty(),
                "stage-A filter must not probe disk for {query}"
            );
        }
        let sel_not_content = Selector::parse("!content:needle-token").unwrap();
        let mut ctx = EvalContext::new(root.to_path_buf(), QueryBudget::default());
        let out = filter_entries_stage_a_only(&metas, None, &sel_not_content, &mut ctx, None);
        assert!(
            out.hits.iter().all(|h| h.name != "hello.txt"),
            "stage-A !content: must not misclassify regular files without reading them"
        );
    }

    #[test]
    fn recursive_search_ignores_root_slash_in_exclude_dirs_and_still_excludes_valid_dirs() {
        let root = TestTempDir::new("search-exclude-slash");
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::write(root.join(".git/HEAD"), b"ref: refs/heads/main\n").unwrap();
        fs::write(root.join("keep.rs"), b"fn main() {}\n").unwrap();

        let sel = Selector::parse("file:").unwrap();
        let opts = SearchOptions {
            show_hidden: true,
            max_depth: 4,
            exclude_dirs: vec!["/".to_string(), ".git".to_string()],
            deprioritize_dirs: Vec::new(),
            budget: QueryBudget::default(),
        };
        let cancel = Arc::new(AtomicU64::new(0));
        let out = recursive_search(&root, &sel, &opts, cancel, 0);
        let names: Vec<&str> = out.hits.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(names, vec!["keep.rs"]);
    }

    #[test]
    fn selector_explicitly_targets_hidden_handles_positive_negated_and_dotfile_patterns() {
        for query in [
            "hidden:",
            "!!hidden:",
            "file: hidden:",
            "ext:rs | hidden:",
            ".env",
            ".gitignore",
            "name:.bashrc",
            "name:.env*",
            "path:.github/workflows",
            "path:src/.env",
            r"regex:\.env$",
            r"regex:^\.git",
        ] {
            let sel = Selector::parse(query).unwrap();
            assert!(
                sel.explicitly_targets_hidden(),
                "query `{query}` should explicitly target hidden entries"
            );
        }

        for query in [
            "!hidden:",
            "file: !hidden:",
            "!.env",
            "!name:.bashrc",
            "path:./src/main.rs",
            "path:../other/file.rs",
            "file:",
            "ext:rs",
            "folder: child:.git",
            "config",
            "regex:.env",
        ] {
            let sel = Selector::parse(query).unwrap();
            assert!(
                !sel.explicitly_targets_hidden(),
                "query `{query}` must NOT trigger hidden auto-inclusion"
            );
        }
    }

    #[test]
    fn recursive_search_reveals_dotfiles_for_explicit_hidden_or_dotfile_queries_when_show_hidden_off(
    ) {
        let root = TestTempDir::new("search-hidden-auto");
        fs::create_dir_all(root.join(".config")).unwrap();
        fs::write(root.join(".env"), b"SECRET=1").unwrap();
        fs::write(root.join(".gitignore"), b"target/").unwrap();
        fs::write(root.join(".config/app.toml"), b"k=1").unwrap();
        fs::write(root.join("visible.txt"), b"ok").unwrap();

        let opts = SearchOptions {
            show_hidden: false,
            max_depth: 4,
            exclude_dirs: vec![".git".to_string()],
            deprioritize_dirs: Vec::new(),
            budget: QueryBudget::default(),
        };
        let run = |q: &str| -> Vec<String> {
            let sel = Selector::parse(q).unwrap();
            let out = recursive_search(&root, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
            out.hits.into_iter().map(|h| h.name).collect()
        };

        assert_eq!(run(".env"), vec![".env"]);
        assert_eq!(run(".gitignore"), vec![".gitignore"]);
        let hidden_hits = run("hidden:");
        assert!(hidden_hits.contains(&".env".to_string()));
        assert!(hidden_hits.contains(&".gitignore".to_string()));
        assert!(hidden_hits.contains(&".config".to_string()));
        assert!(!hidden_hits.contains(&"visible.txt".to_string()));

        assert_eq!(run("file:"), vec!["visible.txt"]);
        assert_eq!(run("!hidden: file:"), vec!["visible.txt"]);
    }

    #[test]
    fn top_k_collector_ranks_late_exact_match_above_earlier_partial_matches_within_cap() {
        let root = TestTempDir::new("search-topk");
        let mut metas = Vec::new();
        for i in 0..30 {
            let name = format!("aa_{i:02}_needle_suffix.txt");
            let p = root.join(&name);
            fs::write(&p, b"x").unwrap();
            metas.push(EntryMeta::from_snapshot(
                p,
                Some(&root),
                FileKind::RegularFile,
                1,
                None,
            ));
        }
        let exact = root.join("needle");
        fs::write(&exact, b"exact").unwrap();
        metas.push(EntryMeta::from_snapshot(
            exact.clone(),
            Some(&root),
            FileKind::RegularFile,
            5,
            None,
        ));

        let sel = Selector::parse("needle").unwrap();
        let budget = QueryBudget {
            max_results: 5,
            max_visited_entries: 1000,
            ..QueryBudget::default()
        };

        let mut ctx = EvalContext::new(root.to_path_buf(), budget.clone());
        let filter_out = filter_entries(&metas, &sel, &mut ctx);
        assert!(filter_out.truncated);
        assert_eq!(filter_out.hits.len(), 5);
        assert_eq!(filter_out.hits[0].name, "needle");

        let opts = SearchOptions {
            show_hidden: false,
            max_depth: 4,
            exclude_dirs: Vec::new(),
            deprioritize_dirs: Vec::new(),
            budget,
        };
        let rec_out = recursive_search(&root, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
        assert!(rec_out.truncated);
        assert_eq!(rec_out.hits.len(), 5);
        assert_eq!(rec_out.hits[0].name, "needle");

        let exact_cap_budget = QueryBudget {
            max_results: 31,
            max_visited_entries: 1000,
            ..QueryBudget::default()
        };
        let exact_cap_opts = SearchOptions {
            budget: exact_cap_budget,
            ..opts
        };
        let exact_out =
            recursive_search(&root, &sel, &exact_cap_opts, Arc::new(AtomicU64::new(0)), 0);
        assert_eq!(exact_out.hits.len(), 31);
        assert!(!exact_out.truncated);
    }

    #[cfg(unix)]
    #[test]
    fn recursive_search_traverses_symlinked_root_and_still_rejects_virtual_fs_target() {
        let root = TestTempDir::new("search-symlink-root");
        let real_dir = root.join("real");
        let nested = real_dir.join("sub");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("found.rs"), b"fn main() {}").unwrap();
        let loop_link = nested.join("back_loop");
        std::os::unix::fs::symlink(&real_dir, &loop_link).unwrap();

        let link_root = root.join("link_dir");
        std::os::unix::fs::symlink(&real_dir, &link_root).unwrap();

        let sel = Selector::parse("found.rs").unwrap();
        let opts = SearchOptions::default();
        let out = recursive_search(&link_root, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].name, "sub/found.rs");
        assert_eq!(out.hits[0].path, link_root.join("sub/found.rs"));
        assert!(!out.had_errors && !out.truncated);

        let proc_link = root.join("proc_link");
        std::os::unix::fs::symlink("/proc", &proc_link).unwrap();
        let proc_out = recursive_search(
            &proc_link,
            &Selector::parse("file:").unwrap(),
            &opts,
            Arc::new(AtomicU64::new(0)),
            0,
        );
        assert!(proc_out.hits.is_empty());
        assert_eq!(proc_out.visited, 0);
    }

    #[test]
    fn cold_disk_search_bfs_policy_ordering_and_round_robin_prevent_starvation() {
        let root = TestTempDir::new("search-fair-bfs");
        fs::create_dir_all(root.join(".local/share/icons")).unwrap();
        fs::create_dir_all(root.join("huge_unknown")).unwrap();
        fs::create_dir_all(root.join(".codex")).unwrap();
        fs::create_dir_all(root.join(".gemini")).unwrap();
        fs::create_dir_all(root.join("code")).unwrap();

        for i in 0..400 {
            fs::write(
                root.join(format!(".local/share/icons/icon_{i:04}.svg")),
                b"x",
            )
            .unwrap();
        }
        for i in 0..5 {
            fs::write(root.join(format!(".local/share/doc_{i}.md")), b"# local").unwrap();
        }
        for i in 0..600 {
            fs::write(root.join(format!("huge_unknown/item_{i:04}.dat")), b"d").unwrap();
        }
        fs::write(root.join(".codex/AGENTS.md"), b"# agents").unwrap();
        fs::write(root.join(".gemini/GEMINI.md"), b"# gemini").unwrap();
        fs::write(root.join("code/README.md"), b"# code").unwrap();

        let sel = Selector::parse("*.md").unwrap();
        let opts = SearchOptions {
            show_hidden: true,
            max_depth: 6,
            exclude_dirs: Vec::new(),
            deprioritize_dirs: vec![".local".to_string()],
            budget: QueryBudget {
                max_visited_entries: 450,
                max_results: 50,
                ..QueryBudget::default()
            },
        };
        let out = recursive_search(&root, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
        assert!(out.truncated, "tight budget must report truncated");

        let names: Vec<&str> = out.hits.iter().map(|h| h.name.as_str()).collect();
        assert!(names.contains(&"code/README.md"));
        assert!(names.contains(&".codex/AGENTS.md"));
        assert!(names.contains(&".gemini/GEMINI.md"));

        let min_normal_score = out
            .hits
            .iter()
            .filter(|h| !h.name.starts_with(".local/"))
            .map(|h| h.score)
            .min()
            .expect("normal hits present");
        for local_hit in out.hits.iter().filter(|h| h.name.starts_with(".local/")) {
            assert!(local_hit.score < min_normal_score);
        }
    }

    #[test]
    fn deprioritize_dirs_is_exempted_when_root_is_inside_deprioritized_dir() {
        let root = TestTempDir::new("search-deprio-exempt");
        let local_share = root.join(".local/share");
        fs::create_dir_all(&local_share).unwrap();
        fs::write(local_share.join("README.md"), b"# local readme").unwrap();
        fs::write(root.join("README.md"), b"# top readme").unwrap();

        let sel = Selector::parse("*.md").unwrap();
        let opts = SearchOptions {
            show_hidden: true,
            max_depth: 5,
            exclude_dirs: Vec::new(),
            deprioritize_dirs: vec![".local".to_string()],
            budget: QueryBudget::default(),
        };

        let from_root = recursive_search(&root, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
        assert_eq!(from_root.hits.len(), 2);
        assert_eq!(from_root.hits[0].name, "README.md");
        assert_eq!(from_root.hits[1].name, ".local/share/README.md");
        assert!(from_root.hits[1].score <= -DEPRIORITIZED_SCORE_PENALTY);

        let from_local =
            recursive_search(&local_share, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
        assert_eq!(from_local.hits.len(), 1);
        assert_eq!(from_local.hits[0].name, "README.md");
        assert_eq!(from_local.hits[0].score, 0);
    }

    #[test]
    fn top_k_collector_unlimited_returns_over_500_sorted_without_overflow() {
        let mut collector = TopKCollector::new(UNLIMITED_SEARCH_RESULTS);
        let root = PathBuf::from("/tmp/unlimited-collector-test");

        for i in 0..600 {
            collector.push(SearchHit {
                name: format!("code/doc_{i:04}.md"),
                path: root.join(format!("code/doc_{i:04}.md")),
                kind: FileKind::RegularFile,
                is_dir: false,
                is_hidden: false,
                size: i as u64,
                modified: None,
                score: -4,
            });
        }
        for i in 0..598 {
            collector.push(SearchHit {
                name: format!("notes/note_{i:04}.md"),
                path: root.join(format!("notes/note_{i:04}.md")),
                kind: FileKind::RegularFile,
                is_dir: false,
                is_hidden: false,
                size: 10,
                modified: None,
                score: -6,
            });
        }
        collector.push(SearchHit {
            name: ".codex/AGENTS.md".to_string(),
            path: root.join(".codex/AGENTS.md"),
            kind: FileKind::RegularFile,
            is_dir: false,
            is_hidden: false,
            size: 42,
            modified: None,
            score: 80,
        });
        collector.push(SearchHit {
            name: ".gemini/GEMINI.md".to_string(),
            path: root.join(".gemini/GEMINI.md"),
            kind: FileKind::RegularFile,
            is_dir: false,
            is_hidden: false,
            size: 42,
            modified: None,
            score: 120,
        });

        assert!(!collector.overflowed());
        let hits = collector.into_sorted_hits();
        assert_eq!(hits.len(), 1200);
        assert_eq!(hits[0].name, ".gemini/GEMINI.md");
        assert_eq!(hits[1].name, ".codex/AGENTS.md");
        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
    }

    #[test]
    fn recursive_search_unlimited_with_presets_returns_all_over_500_including_hidden_config_dirs() {
        let root = TestTempDir::new("search-unlimited-over500");
        let code_dir = root.join("code");
        let codex_dir = root.join(".codex");
        let gemini_dir = root.join(".gemini");
        fs::create_dir_all(&code_dir).unwrap();
        fs::create_dir_all(&codex_dir).unwrap();
        fs::create_dir_all(&gemini_dir).unwrap();

        for i in 0..600 {
            fs::write(code_dir.join(format!("doc_{i:04}.md")), b"# doc").unwrap();
        }
        fs::write(codex_dir.join("AGENTS.md"), b"# codex").unwrap();
        fs::write(gemini_dir.join("GEMINI.md"), b"# gemini").unwrap();

        let sel = Selector::parse("*.md").unwrap();
        let opts = SearchOptions {
            show_hidden: true,
            max_depth: 6,
            exclude_dirs: linux_desktop_default_excludes(),
            deprioritize_dirs: linux_desktop_default_deprioritize_dirs(),
            budget: QueryBudget {
                max_results: UNLIMITED_SEARCH_RESULTS,
                ..QueryBudget::default()
            },
        };
        let out = recursive_search(&root, &sel, &opts, Arc::new(AtomicU64::new(0)), 0);
        assert!(!out.truncated);
        assert_eq!(out.hits.len(), 602);
        assert!(out.hits.iter().any(|h| h.name == ".codex/AGENTS.md"));
        assert!(out.hits.iter().any(|h| h.name == ".gemini/GEMINI.md"));
    }

    #[test]
    fn search_options_default_is_policy_agnostic() {
        let opts = SearchOptions::default();
        assert!(opts.exclude_dirs.is_empty());
        assert!(opts.deprioritize_dirs.is_empty());
        assert!(!opts.show_hidden);
        assert_eq!(opts.max_depth, 8);
    }

    #[test]
    fn sort_search_hits_orders_folders_first_and_respects_keys() {
        let mut hits = vec![
            SearchHit {
                name: "b.txt".to_string(),
                path: PathBuf::from("/tmp/b.txt"),
                kind: FileKind::RegularFile,
                is_dir: false,
                is_hidden: false,
                size: 10,
                modified: None,
                score: 0,
            },
            SearchHit {
                name: "a.txt".to_string(),
                path: PathBuf::from("/tmp/a.txt"),
                kind: FileKind::RegularFile,
                is_dir: false,
                is_hidden: false,
                size: 100,
                modified: None,
                score: 0,
            },
            SearchHit {
                name: "z_dir".to_string(),
                path: PathBuf::from("/tmp/z_dir"),
                kind: FileKind::Dir,
                is_dir: true,
                is_hidden: false,
                size: 0,
                modified: None,
                score: 0,
            },
        ];
        sort_search_hits(
            &mut hits,
            &[HitSortKey {
                field: HitSortField::Size,
                ascending: false,
            }],
        );
        assert_eq!(hits[0].name, "z_dir");
        assert_eq!(hits[1].name, "a.txt");
        assert_eq!(hits[2].name, "b.txt");
    }
}
