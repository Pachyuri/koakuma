use super::manager::snapshot_covers_query;
use super::mutations::{path_covered_by_policy, replay_mutations};
use super::persistence::{
    decode_snapshot, fnv1a_64, lower_basename, normalize_path, write_lower_basename,
};
use super::snapshot::IndexSnapshotBuilder;
use super::*;
use crate::fs_util::test_support::TestTempDir;
use crate::matcher::{EntryMeta, EvalContext, FileKind, QueryBudget, Selector, TriBool};
use crate::search::SearchOptions;
use std::collections::{HashMap, HashSet};
#[cfg(unix)]
use std::ffi::OsStr;
use std::fs;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use walkdir::WalkDir;

fn make_isolated_manager(dir: &Path) -> IndexManager {
    IndexManager::new_in_dirs(&dir.join("cache"), &dir.join("data"))
}

#[test]
fn mutation_replay_prevents_deleted_and_renamed_entries_from_resurrecting() {
    let tmp = TestTempDir::new("mutation-replay");
    let root = tmp.join("workspace");
    let subdir = root.join("sub");
    fs::create_dir_all(&subdir).unwrap();

    let deleted_file = root.join("remove_me.txt");
    let renamed_from = root.join("old_name.rs");
    let renamed_to = root.join("new_name.rs");
    let deleted_dir = root.join("obsolete_dir");
    fs::create_dir_all(&deleted_dir).unwrap();
    let deleted_dir_child = deleted_dir.join("nested.txt");
    let created_file = subdir.join("fresh.rs");

    fs::write(&deleted_file, b"gone").unwrap();
    fs::write(&renamed_from, b"fn old() {}").unwrap();
    fs::write(&deleted_dir_child, b"nested").unwrap();
    fs::write(&created_file, b"fn fresh() {}").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 6,
        ..IndexPolicy::default()
    };

    let mut entries_map: HashMap<PathBuf, IndexedEntry> = HashMap::new();
    for p in [
        &deleted_file,
        &renamed_from,
        &deleted_dir,
        &deleted_dir_child,
    ] {
        let meta = fs::symlink_metadata(p).unwrap();
        entries_map.insert(p.clone(), IndexedEntry::from_metadata(p.clone(), &meta));
    }

    let ops = vec![
        MutationOp::Deleted(deleted_file.clone()),
        MutationOp::Deleted(deleted_dir.clone()),
        MutationOp::Renamed {
            from: renamed_from.clone(),
            to: renamed_to.clone(),
        },
        MutationOp::Created(created_file.clone()),
    ];

    assert!(!replay_mutations(&mut entries_map, &ops, &policy));

    assert!(!entries_map.contains_key(&deleted_file));
    assert!(!entries_map.contains_key(&deleted_dir));
    assert!(!entries_map.contains_key(&deleted_dir_child));
    assert!(!entries_map.contains_key(&renamed_from));
    assert!(entries_map.contains_key(&renamed_to));
    assert_eq!(entries_map[&renamed_to].name_lower, "new_name.rs");
    assert!(entries_map.contains_key(&created_file));
}

#[test]
fn post_publish_delete_and_rename_reflected_in_indexed_queries() {
    let tmp = TestTempDir::new("post-publish");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    let f1 = root.join("alpha.txt");
    let f2 = root.join("beta.txt");
    fs::write(&f1, b"hello").unwrap();
    fs::write(&f2, b"world").unwrap();

    let mgr = make_isolated_manager(&tmp);
    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let snap = mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();
    assert_eq!(snap.len(), 2);

    fs::remove_file(&f1).unwrap();
    mgr.record_deleted(f1.clone());
    let f3 = root.join("gamma.txt");
    fs::rename(&f2, &f3).unwrap();
    mgr.record_renamed(f2.clone(), f3.clone());

    let selector = Selector::parse("ext:txt").unwrap();
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    let out = mgr
        .query_indexed_subtree(&root, &selector, &opts, Arc::clone(&cancel), 1, None)
        .expect("indexed query should cover root");
    assert_eq!(out.hits.len(), 1);
    assert_eq!(out.hits[0].path, f3);
}

#[test]
fn disk_snapshot_cache_roundtrip_and_rejects_corrupt_truncated_or_mismatched() {
    let tmp = TestTempDir::new("disk-cache");
    let root = tmp.join("tree");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("doc.md"), b"# Title").unwrap();

    let mgr = make_isolated_manager(&tmp);
    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string(), "target".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let cancel = AtomicU64::new(0);
    let built = mgr.rebuild_from_disk(&policy, &cancel, 0).unwrap();
    assert_eq!(built.len(), 1);

    let mgr2 = make_isolated_manager(&tmp);
    let loaded = mgr2
        .try_load_cached_snapshot(&policy)
        .expect("valid snapshot should load");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded.get_path(0), root.join("doc.md"));

    let other_policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    assert!(mgr2.try_load_cached_snapshot(&other_policy).is_none());

    let cache_path = mgr.index_cache_path().to_path_buf();
    let raw = fs::read(&cache_path).unwrap();
    fs::write(&cache_path, &raw[..raw.len() - 5]).unwrap();
    assert!(mgr2.try_load_cached_snapshot(&policy).is_none());

    let mut corrupted = raw.clone();
    let mid = corrupted.len() / 2;
    corrupted[mid] ^= 0xff;
    fs::write(&cache_path, &corrupted).unwrap();
    assert!(mgr2.try_load_cached_snapshot(&policy).is_none());

    let mut bad_magic = raw;
    bad_magic[0] = b'X';
    fs::write(&cache_path, &bad_magic).unwrap();
    assert!(mgr2.try_load_cached_snapshot(&policy).is_none());
}

#[test]
fn indexed_subtree_query_supports_content_stage_b_fallback_and_cancellation() {
    let tmp = TestTempDir::new("subtree-query");
    let root = tmp.join("proj");
    let src = root.join("src");
    let hidden_dir = root.join(".secret");
    let excluded_dir = root.join("target");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&hidden_dir).unwrap();
    fs::create_dir_all(&excluded_dir).unwrap();

    let main_rs = src.join("main.rs");
    let lib_rs = src.join("lib.rs");
    let hidden_file = hidden_dir.join("token.rs");
    let target_file = excluded_dir.join("out.rs");

    fs::write(&main_rs, b"fn main() { // TODO: ship it }\n").unwrap();
    fs::write(&lib_rs, b"pub fn clean() {}\n").unwrap();
    fs::write(&hidden_file, b"// TODO: hidden\n").unwrap();
    fs::write(&target_file, b"// TODO: excluded\n").unwrap();

    let mgr = make_isolated_manager(&tmp);
    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec!["target".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(7));
    mgr.rebuild_from_disk(&policy, cancel.as_ref(), 7).unwrap();

    let selector = Selector::parse("ext:rs content:TODO").unwrap();
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 3,
        exclude_dirs: vec!["target".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    let out = mgr
        .query_indexed_subtree(&src, &selector, &opts, Arc::clone(&cancel), 7, None)
        .expect("src subtree should be covered by index");
    assert!(!out.cancelled);
    assert_eq!(out.hits.len(), 1);
    assert_eq!(out.hits[0].path, main_rs);

    let deep_opts = SearchOptions {
        max_depth: 10,
        ..opts.clone()
    };
    assert!(mgr
        .query_indexed_subtree(&src, &selector, &deep_opts, Arc::clone(&cancel), 7, None)
        .is_none());

    assert!(mgr
        .query_indexed_subtree(
            &excluded_dir,
            &selector,
            &opts,
            Arc::clone(&cancel),
            7,
            None
        )
        .is_none());

    let cancelled = mgr
        .query_indexed_subtree(&root, &selector, &opts, Arc::clone(&cancel), 999, None)
        .expect("covered root returns cancelled SearchOutcome");
    assert!(cancelled.cancelled);
    assert!(cancelled.hits.is_empty());
}

#[test]
fn path_marks_index_crud_and_persistence() {
    let tmp = TestTempDir::new("marks");
    let marks_path = tmp.join("data").join("marks.toml");
    let file_a = tmp.join("alpha.txt");
    let file_b = tmp.join("beta.txt");

    let mut marks = PathMarksIndex::new();
    assert!(marks.add_tag(file_a.clone(), "Important"));
    assert!(!marks.add_tag(file_a.clone(), "important"));
    assert!(marks.add_tag(file_a.clone(), "work"));
    assert!(marks.add_tag(file_b.clone(), "work"));
    assert!(!marks.add_tag(file_b.clone(), "   "));

    assert_eq!(
        marks.tags_for(&file_a),
        &["important".to_string(), "work".to_string()]
    );
    assert!(marks.has_tag(&file_a, "IMPORTANT"));
    assert_eq!(
        marks.paths_with_tag("work"),
        vec![file_a.clone(), file_b.clone()]
    );

    marks.save(&marks_path).unwrap();
    let mut reloaded = PathMarksIndex::load(&marks_path).unwrap();
    assert_eq!(reloaded.tags_for(&file_a), marks.tags_for(&file_a));
    assert_eq!(reloaded.paths_with_tag("important"), vec![file_a.clone()]);

    assert!(reloaded.remove_tag(&file_a, "work"));
    assert!(!reloaded.has_tag(&file_a, "work"));
    assert_eq!(reloaded.paths_with_tag("work"), vec![file_b.clone()]);

    let file_c = tmp.join("gamma.txt");
    assert!(reloaded.rename_path(&file_b, file_c.clone()));
    assert_eq!(reloaded.paths_with_tag("work"), vec![file_c]);
}

#[test]
fn rule_probe_cache_roundtrip_invalidation_and_corruption_handling() {
    let tmp = TestTempDir::new("rule-cache");
    let cache_path = tmp.join("cache").join("rule-cache.bin");
    let dir_a = tmp.join("repo_a");
    let dir_b = tmp.join("repo_b");

    let mut cache = RuleProbeCache::new();
    cache.insert(dir_a.clone(), 1_700_000_000_123, 0xdead_beef, Some(2));
    cache.insert(dir_b.clone(), 1_700_000_000_456, 0xdead_beef, None);

    assert_eq!(
        cache.get(&dir_a, 1_700_000_000_123, 0xdead_beef),
        Some(Some(2))
    );
    assert_eq!(
        cache.get(&dir_b, 1_700_000_000_456, 0xdead_beef),
        Some(None)
    );
    assert_eq!(cache.get(&dir_a, 1_700_000_000_999, 0xdead_beef), None);
    assert_eq!(cache.get(&dir_a, 1_700_000_000_123, 0xcafe_babe), None);

    cache.save_to(&cache_path).unwrap();
    let reloaded = RuleProbeCache::load_from(&cache_path).expect("valid rule cache loads");
    assert_eq!(reloaded.len(), 2);
    assert_eq!(
        reloaded.get(&dir_a, 1_700_000_000_123, 0xdead_beef),
        Some(Some(2))
    );
    assert_eq!(
        reloaded.get(&dir_b, 1_700_000_000_456, 0xdead_beef),
        Some(None)
    );

    let mut raw = fs::read(&cache_path).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    fs::write(&cache_path, &raw).unwrap();
    assert!(RuleProbeCache::load_from(&cache_path).is_none());
}

#[test]
fn try_load_cached_snapshot_replays_existing_mutation_log() {
    let tmp = TestTempDir::new("cache-replay-mutations");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    let f_keep = root.join("keep.txt");
    let f_del = root.join("remove.txt");
    let f_old = root.join("old.txt");
    let f_new = root.join("renamed.txt");
    fs::write(&f_keep, b"k").unwrap();
    fs::write(&f_del, b"d").unwrap();
    fs::write(&f_old, b"o").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));

    let mgr1 = make_isolated_manager(&tmp);
    mgr1.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let mgr2 = make_isolated_manager(&tmp);
    fs::remove_file(&f_del).unwrap();
    mgr2.record_deleted(f_del.clone());
    fs::rename(&f_old, &f_new).unwrap();
    mgr2.record_renamed(f_old.clone(), f_new.clone());

    let loaded = mgr2
        .try_load_cached_snapshot(&policy)
        .expect("cached snapshot should load and replay prior mutations");
    let paths: HashSet<PathBuf> = (0..loaded.len())
        .map(|i| loaded.get_path(i).to_path_buf())
        .collect();
    assert!(paths.contains(&f_keep));
    assert!(!paths.contains(&f_del));
    assert!(!paths.contains(&f_old));
    assert!(paths.contains(&f_new));

    let selector = Selector::parse("ext:txt").unwrap();
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    let out = mgr2
        .query_indexed_subtree(&root, &selector, &opts, Arc::clone(&cancel), 1, None)
        .expect("root should be covered");
    let hit_paths: HashSet<PathBuf> = out.hits.into_iter().map(|h| h.path).collect();
    assert!(hit_paths.contains(&f_keep));
    assert!(hit_paths.contains(&f_new));
    assert!(!hit_paths.contains(&f_del));
    assert!(!hit_paths.contains(&f_old));
}

#[test]
fn load_and_refresh_sync_reconciles_cross_session_disk_changes() {
    let tmp = TestTempDir::new("load-and-refresh");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    let initial = root.join("initial.txt");
    fs::write(&initial, b"a").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = AtomicU64::new(0);

    let mgr1 = make_isolated_manager(&tmp);
    mgr1.rebuild_from_disk(&policy, &cancel, 0).unwrap();

    let external = root.join("external.txt");
    fs::write(&external, b"b").unwrap();

    let mgr2 = make_isolated_manager(&tmp);
    let refreshed = mgr2
        .load_and_refresh_sync(&policy, &cancel, 0)
        .expect("refresh should succeed");
    let paths: HashSet<PathBuf> = (0..refreshed.len())
        .map(|i| refreshed.get_path(i).to_path_buf())
        .collect();
    assert!(paths.contains(&initial));
    assert!(paths.contains(&external));

    let disk_snap = load_snapshot_from_path(mgr2.index_cache_path(), policy.fingerprint())
        .expect("updated cache must be readable");
    assert!((0..disk_snap.len()).any(|i| disk_snap.get_path(i) == external));
}

#[test]
fn truncated_snapshot_and_symlink_ancestor_fall_back_to_disk_walk() {
    let tmp = TestTempDir::new("truncated-and-symlink");
    let root = tmp.join("root");
    let real_sub = root.join("real_sub");
    fs::create_dir_all(&real_sub).unwrap();
    fs::write(real_sub.join("note.txt"), b"hi").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 3,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    let selector = Selector::parse("ext:txt").unwrap();
    let cancel = Arc::new(AtomicU64::new(1));

    let mgr = make_isolated_manager(&tmp);
    let truncated_snap = IndexSnapshot::empty(
        policy.fingerprint(),
        vec![normalize_path(&root)],
        true,
        true,
        1,
    );
    save_snapshot_to_path(mgr.index_cache_path(), &truncated_snap).unwrap();
    let loaded = mgr
        .try_load_cached_snapshot(&policy)
        .expect("truncated snapshot should roundtrip");
    assert!(loaded.truncated);
    assert!(mgr
        .query_indexed_subtree(&root, &selector, &opts, Arc::clone(&cancel), 1, None)
        .is_none());

    #[cfg(unix)]
    {
        let link_sub = root.join("link_sub");
        std::os::unix::fs::symlink(&real_sub, &link_sub).unwrap();
        let mgr_ok = make_isolated_manager(&tmp);
        let _ = fs::remove_file(mgr_ok.index_cache_path());
        mgr_ok
            .rebuild_from_disk(&policy, cancel.as_ref(), 1)
            .unwrap();
        assert!(mgr_ok
            .query_indexed_subtree(&real_sub, &selector, &opts, Arc::clone(&cancel), 1, None)
            .is_some());
        assert!(mgr_ok
            .query_indexed_subtree(&link_sub, &selector, &opts, Arc::clone(&cancel), 1, None)
            .is_none());
    }
}

#[test]
fn replay_created_directory_and_cross_subtree_rename_preserve_descendants() {
    let tmp = TestTempDir::new("dir-replay");
    let root = tmp.join("root");
    let src_dir = root.join("src_dir");
    let dest_dir = root.join("dest_dir");
    let moved_pkg = src_dir.join("pkg");
    fs::create_dir_all(&moved_pkg).unwrap();
    fs::create_dir_all(&dest_dir).unwrap();
    let pkg_file = moved_pkg.join("inside.rs");
    fs::write(&pkg_file, b"pub fn a() {}").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec!["target".to_string()],
        max_depth: 6,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let extracted = dest_dir.join("extracted");
    let extracted_nested = extracted.join("sub");
    let excluded_nested = extracted.join("target");
    fs::create_dir_all(&extracted_nested).unwrap();
    fs::create_dir_all(&excluded_nested).unwrap();
    let extracted_file = extracted_nested.join("hello.rs");
    let excluded_file = excluded_nested.join("ignored.rs");
    fs::write(&extracted_file, b"fn hello() {}").unwrap();
    fs::write(&excluded_file, b"fn ignored() {}").unwrap();
    mgr.record_created(extracted.clone());

    let dest_pkg = dest_dir.join("pkg");
    fs::rename(&moved_pkg, &dest_pkg).unwrap();
    mgr.record_renamed(moved_pkg, dest_pkg.clone());

    let selector = Selector::parse("ext:rs").unwrap();
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: vec!["target".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    let out = mgr
        .query_indexed_subtree(&dest_dir, &selector, &opts, Arc::clone(&cancel), 1, None)
        .expect("dest_dir should be covered");
    let hits: HashSet<PathBuf> = out.hits.into_iter().map(|h| h.path).collect();
    assert!(hits.contains(&extracted_file));
    assert!(!hits.contains(&excluded_file));
    assert!(hits.contains(&dest_pkg.join("inside.rs")));
}

#[test]
fn path_covered_by_policy_does_not_exclude_regular_file_matching_exclude_dir_name() {
    let tmp = TestTempDir::new("exclude-file-name");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec!["target".to_string(), "dist".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let exclude_set: HashSet<&str> = policy.exclude_dirs.iter().map(String::as_str).collect();

    let file_named_target = root.join("target");
    assert!(path_covered_by_policy(
        &file_named_target,
        false,
        &policy,
        &exclude_set
    ));
    assert!(!path_covered_by_policy(
        &file_named_target,
        true,
        &policy,
        &exclude_set
    ));
    let file_under_target_dir = root.join("target").join("app.bin");
    assert!(!path_covered_by_policy(
        &file_under_target_dir,
        false,
        &policy,
        &exclude_set
    ));
}

#[test]
fn path_marks_index_preserves_non_utf8_paths_and_rejects_bad_version() {
    let tmp = TestTempDir::new("marks-hex-version");
    let marks_path = tmp.join("data").join("marks.toml");

    #[cfg(unix)]
    {
        let non_utf8_name = OsStr::from_bytes(b"bad_\xff_name.txt");
        let non_utf8_path = tmp.join(non_utf8_name);
        let utf8_path = tmp.join("normal.txt");

        let mut marks = PathMarksIndex::new();
        assert!(marks.add_tag(non_utf8_path.clone(), "raw"));
        assert!(marks.add_tag(utf8_path.clone(), "utf8"));
        marks.save(&marks_path).unwrap();

        let reloaded = PathMarksIndex::load(&marks_path).unwrap();
        assert!(reloaded.has_tag(&non_utf8_path, "raw"));
        assert!(reloaded.has_tag(&utf8_path, "utf8"));
    }

    fs::create_dir_all(marks_path.parent().unwrap()).unwrap();
    fs::write(&marks_path, "version = 99\n").unwrap();
    assert!(PathMarksIndex::load(&marks_path).is_err());
}

#[test]
fn clear_snapshot_drops_active_index() {
    let tmp = TestTempDir::new("clear-snapshot");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("a.txt"), b"x").unwrap();

    let policy = IndexPolicy {
        roots: vec![root],
        exclude_dirs: Vec::new(),
        max_depth: 3,
        ..IndexPolicy::default()
    };
    let cancel = AtomicU64::new(0);
    let mgr = make_isolated_manager(&tmp);
    mgr.rebuild_from_disk(&policy, &cancel, 0).unwrap();
    assert!(mgr.current_snapshot().is_some());

    mgr.clear_snapshot();
    assert!(mgr.current_snapshot().is_none());
}

#[cfg(unix)]
#[test]
fn flat_arena_preserves_non_utf8_paths_across_memory_and_v2_disk_roundtrip() {
    let tmp = TestTempDir::new("flat-arena-non-utf8");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();

    let non_utf8_name = OsStr::from_bytes(b"Raw_\xff_\xfe_Doc.TXT");
    let non_utf8_path = root.join(non_utf8_name);
    let utf8_path = root.join("MixedCase.rs");
    fs::write(&non_utf8_path, b"raw bytes").unwrap();
    fs::write(&utf8_path, b"fn main() {}").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: Vec::new(),
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = AtomicU64::new(0);
    let mgr = make_isolated_manager(&tmp);
    let snap = mgr.rebuild_from_disk(&policy, &cancel, 0).unwrap();
    assert_eq!(snap.len(), 2);

    let raw_idx = (0..snap.len())
        .find(|&i| snap.get_path(i) == non_utf8_path.as_path())
        .expect("non-UTF-8 path must be stored losslessly in flat arena");
    assert_eq!(
        snap.get_path(raw_idx).as_os_str().as_bytes(),
        non_utf8_path.as_os_str().as_bytes()
    );
    assert_eq!(snap.get_name_lower(raw_idx), lower_basename(&non_utf8_path));
    assert_eq!(snap.get_indexed_entry(raw_idx).path, non_utf8_path);
    assert_eq!(snap.get_entry_meta(raw_idx, &root).path, non_utf8_path);

    let disk = load_snapshot_from_path(mgr.index_cache_path(), policy.fingerprint())
        .expect("v2 disk cache should reload non-UTF-8 path");
    assert_eq!(disk.len(), 2);
    let disk_raw_idx = (0..disk.len())
        .find(|&i| disk.get_path(i) == non_utf8_path.as_path())
        .expect("reloaded flat arena must preserve raw Unix bytes");
    assert_eq!(
        disk.get_path(disk_raw_idx).as_os_str().as_bytes(),
        non_utf8_path.as_os_str().as_bytes()
    );
    assert_eq!(
        disk.get_name_lower(disk_raw_idx),
        lower_basename(&non_utf8_path)
    );
}

#[test]
fn flat_arena_disk_v2_format_is_wire_compatible_and_roundtrips_all_fields() {
    let tmp = TestTempDir::new("flat-arena-v2-wire");
    let cache_path = tmp.join("index.bin");
    let root = tmp.join("workspace");
    let entries = vec![
        IndexedEntry {
            path: root.join("src/main.rs"),
            name_lower: "main.rs".to_string(),
            kind: FileKind::RegularFile,
            size: 4096,
            modified_secs: Some(1_700_000_123),
        },
        IndexedEntry {
            path: root.join("src"),
            name_lower: "src".to_string(),
            kind: FileKind::Dir,
            size: 0,
            modified_secs: None,
        },
        IndexedEntry {
            path: root.join("link_a"),
            name_lower: "link_a".to_string(),
            kind: FileKind::Symlink,
            size: 12,
            modified_secs: Some(-42),
        },
    ];

    let fp = 0x1234_5678_9abc_def0;
    let snap = IndexSnapshot::from_entries(fp, vec![root.clone()], &entries, false, false, 999);
    save_snapshot_to_path(&cache_path, &snap).unwrap();

    let raw = fs::read(&cache_path).unwrap();
    assert_eq!(&raw[0..8], INDEX_CACHE_MAGIC);
    assert_eq!(
        u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        INDEX_CACHE_VERSION
    );
    assert_eq!(u64::from_le_bytes(raw[12..20].try_into().unwrap()), fp);

    let decoded = load_snapshot_from_path(&cache_path, fp).expect("v2 snapshot should decode");
    assert_eq!(decoded.policy_fingerprint, fp);
    assert_eq!(decoded.roots, vec![root]);
    assert_eq!(decoded.built_at_secs, 999);
    assert_eq!(decoded.len(), entries.len());
    assert_eq!(decoded.to_entries(), entries);
}

#[test]
fn flat_arena_bulk_100k_records_compact_memory_and_zero_overflow() {
    assert_eq!(std::mem::size_of::<CompactIndexRecord>(), 40);

    const COUNT: usize = 100_000;
    let mut builder = IndexSnapshotBuilder::with_capacity(COUNT, COUNT * 40, COUNT * 16);
    let mut scratch = String::with_capacity(32);
    let mut path_buf = String::with_capacity(64);
    for i in 0..COUNT {
        path_buf.clear();
        use std::fmt::Write as _;
        let _ = write!(&mut path_buf, "/home/user/proj/dir_{}/File_{i}.rs", i / 100);
        let p = Path::new(&path_buf);
        write_lower_basename(p, &mut scratch);
        assert!(builder.try_push_raw(
            path_buf.as_bytes(),
            &scratch,
            FileKind::RegularFile,
            (i as u64) * 17,
            Some(1_700_000_000 + i as i64),
        ));
    }
    let snap = builder.finish(42, vec![PathBuf::from("/home/user/proj")], false, false, 1);
    assert_eq!(snap.len(), COUNT);
    assert!(!snap.is_empty());

    let records_bytes = std::mem::size_of_val(snap.records());
    assert_eq!(records_bytes, COUNT * 40);
    assert!(
        snap.estimated_heap_bytes() < 12 * 1024 * 1024,
        "unexpectedly large flat arena heap: {} bytes",
        snap.estimated_heap_bytes()
    );
    for idx in [0, 54_321, COUNT - 1] {
        let expected_path = format!("/home/user/proj/dir_{}/File_{idx}.rs", idx / 100);
        let expected_lower = format!("file_{idx}.rs");
        assert_eq!(snap.get_path(idx), Path::new(&expected_path));
        assert_eq!(snap.get_name_lower(idx), expected_lower);
        let rec = snap.record_at(idx).unwrap();
        assert_eq!(rec.size, (idx as u64) * 17);
        assert_eq!(rec.modified_secs(), Some(1_700_000_000 + idx as i64));
        assert_eq!(rec.kind, FileKind::RegularFile);
    }
}

#[test]
fn flat_arena_search_matches_walkdir_equivalently() {
    let tmp = TestTempDir::new("flat-arena-search-eq");
    let root = tmp.join("ws");
    let sub = root.join("src");
    let docs = root.join("docs");
    fs::create_dir_all(&sub).unwrap();
    fs::create_dir_all(&docs).unwrap();

    fs::write(sub.join("Alpha.rs"), b"pub fn alpha() { // MATCH_TOKEN }\n").unwrap();
    fs::write(sub.join("beta.rs"), b"pub fn beta() {}\n").unwrap();
    fs::write(docs.join("README.md"), b"# Alpha Guide\n").unwrap();
    fs::write(root.join(".hidden.rs"), b"// MATCH_TOKEN\n").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };

    for query in [
        "alpha",
        "ext:rs",
        "ext:rs content:MATCH_TOKEN",
        "path:src/ ext:rs",
        "size:>20",
        "folder:",
    ] {
        let sel = Selector::parse(query).unwrap();
        let indexed = mgr
            .query_indexed_subtree(&root, &sel, &opts, Arc::clone(&cancel), 1, None)
            .expect("query should use flat-arena index");
        let mut expected_paths: Vec<PathBuf> = Vec::new();
        let mut eval_ctx = EvalContext::new(root.clone(), opts.budget.clone());
        for entry in WalkDir::new(&root).min_depth(1).max_depth(opts.max_depth) {
            let ent = entry.unwrap();
            let rel = ent.path().strip_prefix(&root).unwrap();
            if rel
                .components()
                .any(|c| c.as_os_str().to_string_lossy().starts_with('.'))
            {
                continue;
            }
            let meta = EntryMeta::from_path(ent.path(), Some(&root)).unwrap();
            if sel.eval_full(&meta, &mut eval_ctx) == TriBool::True {
                expected_paths.push(ent.path().to_path_buf());
            }
        }
        expected_paths.sort();
        let mut actual_paths: Vec<PathBuf> = indexed.hits.into_iter().map(|h| h.path).collect();
        actual_paths.sort();
        assert_eq!(
            actual_paths, expected_paths,
            "flat-arena query `{query}` must match direct evaluation"
        );
    }
}

#[test]
fn flat_arena_multi_root_deduplicates_overlapping_roots() {
    let tmp = TestTempDir::new("flat-arena-multi-root");
    let root = tmp.join("root");
    let nested = root.join("nested");
    fs::create_dir_all(&nested).unwrap();
    let f1 = root.join("top.txt");
    let f2 = nested.join("deep.txt");
    fs::write(&f1, b"1").unwrap();
    fs::write(&f2, b"22").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone(), nested.clone()],
        exclude_dirs: Vec::new(),
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let cancel = AtomicU64::new(0);
    let mgr = make_isolated_manager(&tmp);
    let snap = mgr.rebuild_from_disk(&policy, &cancel, 0).unwrap();

    assert_eq!(snap.len(), 3);
    let deep_count = (0..snap.len())
        .filter(|&i| snap.get_path(i) == f2.as_path())
        .count();
    assert_eq!(deep_count, 1);
}

#[test]
fn take_snapshot_detaches_without_dropping_and_clear_on_empty_is_noop() {
    let tmp = TestTempDir::new("take-snapshot");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("note.txt"), b"hello").unwrap();

    let policy = IndexPolicy {
        roots: vec![root],
        exclude_dirs: Vec::new(),
        max_depth: 3,
        ..IndexPolicy::default()
    };
    let cancel = AtomicU64::new(0);
    let mgr = make_isolated_manager(&tmp);
    assert!(mgr.take_snapshot().is_none());
    mgr.clear_snapshot();

    let built = mgr.rebuild_from_disk(&policy, &cancel, 0).unwrap();
    let taken = mgr
        .take_snapshot()
        .expect("take_snapshot must return active snapshot");
    assert!(Arc::ptr_eq(&built, &taken));
    assert!(mgr.current_snapshot().is_none());
    assert!(mgr.take_snapshot().is_none());
}

#[test]
fn exclude_dirs_containing_root_slash_does_not_disable_snapshot_coverage() {
    let tmp = TestTempDir::new("exclude-root-slash-index");
    let root = tmp.join("ws");
    fs::create_dir_all(root.join(".git")).unwrap();
    fs::write(root.join(".git/config"), b"secret").unwrap();
    fs::write(root.join("visible.rs"), b"fn main() {}").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec!["/".to_string(), ".git".to_string()],
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    let snap = mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let opts = SearchOptions {
        show_hidden: true,
        max_depth: 4,
        exclude_dirs: vec!["/".to_string(), ".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    assert!(snapshot_covers_query(&snap, &policy, &root, 4, &opts));

    let sel = Selector::parse("file:").unwrap();
    let out = mgr
        .query_indexed_subtree(&root, &sel, &opts, Arc::clone(&cancel), 1, None)
        .expect("indexed query should remain active despite '/' in exclude_dirs");
    let names: Vec<&str> = out.hits.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, vec!["visible.rs"]);
}

#[test]
fn decode_snapshot_rejects_inflated_entry_count_before_preallocation() {
    let fp: u64 = 0xfeed_face_cafe_babe;
    let mut payload = Vec::new();
    payload.extend_from_slice(INDEX_CACHE_MAGIC);
    payload.extend_from_slice(&INDEX_CACHE_VERSION.to_le_bytes());
    payload.extend_from_slice(&fp.to_le_bytes());
    payload.extend_from_slice(&[0u8, 0u8]);
    payload.extend_from_slice(&1_700_000_000u64.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&500_000u32.to_le_bytes());
    let checksum = fnv1a_64(&payload);
    payload.extend_from_slice(&checksum.to_le_bytes());

    assert!(decode_snapshot(&payload, fp).is_none());
}

#[test]
fn subdirectory_under_indexed_root_uses_snapshot_with_default_max_depth_and_walks_boundary() {
    let tmp = TestTempDir::new("b1-subdir-default-depth");
    let home = tmp.join("home");
    let sub = home.join("projects");
    let shallow_dir = sub.join("app");
    fs::create_dir_all(&shallow_dir).unwrap();
    let shallow_file = shallow_dir.join("main.rs");
    fs::write(&shallow_file, b"fn main() {}").unwrap();

    let deep_dir = sub.join("d1").join("d2").join("d3");
    fs::create_dir_all(&deep_dir).unwrap();
    let deep_file = deep_dir.join("deep.rs");
    fs::write(&deep_file, b"fn deep() {}").unwrap();

    let policy = IndexPolicy {
        roots: vec![home.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    let snap = mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    assert!(snapshot_covers_query(&snap, &policy, &sub, 4, &opts));

    let sel = Selector::parse("ext:rs").unwrap();
    let out = mgr
        .query_indexed_subtree(&sub, &sel, &opts, Arc::clone(&cancel), 1, None)
        .expect("subdirectory query must hit indexed path");
    let hit_paths: HashSet<PathBuf> = out.hits.into_iter().map(|h| h.path).collect();
    assert!(hit_paths.contains(&shallow_file));
    assert!(hit_paths.contains(&deep_file));

    let sel_depth2 = Selector::parse("ext:rs depth:<=2").unwrap();
    let out_d2 = mgr
        .query_indexed_subtree(&sub, &sel_depth2, &opts, Arc::clone(&cancel), 1, None)
        .expect("depth:<=2 query should use snapshot");
    assert_eq!(out_d2.hits.len(), 1);
    assert_eq!(out_d2.hits[0].path, shallow_file);

    assert!(!snapshot_covers_query(&snap, &policy, &deep_dir, 4, &opts));
    assert!(mgr
        .query_indexed_subtree(&deep_dir, &sel, &opts, Arc::clone(&cancel), 1, None)
        .is_none());
}

#[cfg(unix)]
#[test]
fn symlinked_index_root_builds_and_queries_cleanly_while_symlink_descendant_falls_back() {
    let tmp = TestTempDir::new("b2-symlink-index-root");
    let real_root = tmp.join("real_root");
    let sub = real_root.join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("hello.rs"), b"fn hi() {}").unwrap();

    let link_root = tmp.join("link_root");
    std::os::unix::fs::symlink(&real_root, &link_root).unwrap();

    let policy = IndexPolicy {
        roots: vec![link_root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 5,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    let snap = mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();
    assert!(snap.len() >= 2);

    let sel = Selector::parse("ext:rs").unwrap();
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 5,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    let out = mgr
        .query_indexed_subtree(&link_root, &sel, &opts, Arc::clone(&cancel), 1, None)
        .expect("symlinked index root itself should be queryable from snapshot");
    assert_eq!(out.hits.len(), 1);
    assert_eq!(out.hits[0].path, link_root.join("sub/hello.rs"));
}

#[test]
fn indexed_query_ranks_late_high_relevance_hit_into_top_k_when_truncated() {
    let tmp = TestTempDir::new("b3-indexed-topk");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    for i in 0..25 {
        fs::write(root.join(format!("aa_{i:02}_target_suffix.txt")), b"x").unwrap();
    }
    let exact = root.join("target");
    fs::write(&exact, b"exact").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: Vec::new(),
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let sel = Selector::parse("target").unwrap();
    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: Vec::new(),
        budget: QueryBudget {
            max_results: 3,
            max_visited_entries: 1000,
            ..QueryBudget::default()
        },
        ..SearchOptions::default()
    };
    let out = mgr
        .query_indexed_subtree(&root, &sel, &opts, Arc::clone(&cancel), 1, None)
        .expect("indexed query should cover root");
    assert!(out.truncated);
    assert_eq!(out.hits.len(), 3);
    assert_eq!(out.hits[0].path, exact);
}

#[test]
fn indexed_query_reveals_dotfiles_for_explicit_hidden_and_dotfile_queries_when_show_hidden_off() {
    let tmp = TestTempDir::new("b4-indexed-hidden");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    let env_file = root.join(".env");
    let visible_file = root.join("readme.md");
    fs::write(&env_file, b"KEY=1").unwrap();
    fs::write(&visible_file, b"# hi").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        max_depth: 4,
        ..IndexPolicy::default()
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();

    let opts = SearchOptions {
        show_hidden: false,
        max_depth: 4,
        exclude_dirs: vec![".git".to_string()],
        budget: QueryBudget::default(),
        ..SearchOptions::default()
    };
    for q in [".env", "hidden:"] {
        let sel = Selector::parse(q).unwrap();
        let out = mgr
            .query_indexed_subtree(&root, &sel, &opts, Arc::clone(&cancel), 1, None)
            .expect("indexed query should cover root");
        assert_eq!(out.hits.len(), 1, "query `{q}`");
        assert_eq!(out.hits[0].path, env_file, "query `{q}`");
    }
    let non_hidden = mgr
        .query_indexed_subtree(
            &root,
            &Selector::parse("!hidden: file:").unwrap(),
            &opts,
            Arc::clone(&cancel),
            1,
            None,
        )
        .expect("indexed query should cover root");
    assert_eq!(non_hidden.hits.len(), 1);
    assert_eq!(non_hidden.hits[0].path, visible_file);
}

#[test]
fn stage_a_indexed_query_scans_past_max_visited_entries_while_stage_b_obeys_budget() {
    let tmp = TestTempDir::new("stage-a-unlimited-vs-stage-b");
    let root = tmp.join("home");
    fs::create_dir_all(root.join(".local/share/plugins")).unwrap();
    fs::create_dir_all(root.join(".codex")).unwrap();
    fs::create_dir_all(root.join(".gemini")).unwrap();
    fs::create_dir_all(root.join("code")).unwrap();

    for i in 0..120 {
        fs::write(
            root.join(format!(".local/share/plugins/item_{i:03}.txt")),
            b"local data",
        )
        .unwrap();
    }
    for i in 0..8 {
        fs::write(
            root.join(format!(".local/share/plugins/readme_{i}.md")),
            b"# needle local",
        )
        .unwrap();
    }
    let codex_md = root.join(".codex/AGENTS.md");
    let gemini_md = root.join(".gemini/GEMINI.md");
    let code_md = root.join("code/README.md");
    fs::write(&codex_md, b"# needle codex").unwrap();
    fs::write(&gemini_md, b"# needle gemini").unwrap();
    fs::write(&code_md, b"# needle code").unwrap();

    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: vec![".git".to_string()],
        deprioritize_dirs: vec![".local".to_string()],
        max_depth: 6,
        max_index_entries: 0,
    };
    let cancel = Arc::new(AtomicU64::new(1));
    let mgr = make_isolated_manager(&tmp);
    let snap = mgr.rebuild_from_disk(&policy, cancel.as_ref(), 1).unwrap();
    assert!(!snap.truncated);
    assert!(snap.len() > 130);

    let opts = SearchOptions {
        show_hidden: true,
        max_depth: 6,
        exclude_dirs: vec![".git".to_string()],
        deprioritize_dirs: vec![".local".to_string()],
        budget: QueryBudget {
            max_visited_entries: 20,
            max_results: 50,
            ..QueryBudget::default()
        },
    };
    let stage_a_sel = Selector::parse("*.md").unwrap();
    assert!(!stage_a_sel.has_io_predicate());
    let out_a = mgr
        .query_indexed_subtree(&root, &stage_a_sel, &opts, Arc::clone(&cancel), 1, None)
        .expect("root should be covered");
    assert!(!out_a.truncated);
    assert!(out_a.visited > 130);
    assert_eq!(out_a.hits.len(), 11);

    let top3_paths: HashSet<PathBuf> = out_a.hits[..3].iter().map(|h| h.path.clone()).collect();
    assert!(top3_paths.contains(&codex_md));
    assert!(top3_paths.contains(&gemini_md));
    assert!(top3_paths.contains(&code_md));
    let min_top3_score = out_a.hits[..3].iter().map(|h| h.score).min().unwrap();
    let max_local_score = out_a.hits[3..].iter().map(|h| h.score).max().unwrap();
    assert!(min_top3_score > max_local_score);

    let local_share = root.join(".local/share");
    let out_local = mgr
        .query_indexed_subtree(
            &local_share,
            &stage_a_sel,
            &opts,
            Arc::clone(&cancel),
            1,
            None,
        )
        .expect(".local/share subtree should be covered");
    assert_eq!(out_local.hits.len(), 8);
    assert!(out_local.hits.iter().all(|h| h.score > -20));

    let stage_b_sel = Selector::parse("ext:md content:needle").unwrap();
    assert!(stage_b_sel.has_io_predicate());
    let stage_b_opts = SearchOptions {
        budget: QueryBudget {
            max_visited_entries: 10,
            max_results: 50,
            ..QueryBudget::default()
        },
        ..opts
    };
    let out_b = mgr
        .query_indexed_subtree(
            &root,
            &stage_b_sel,
            &stage_b_opts,
            Arc::clone(&cancel),
            1,
            None,
        )
        .expect("root should be covered");
    assert!(out_b.truncated);
    assert_eq!(out_b.visited, 10);
}

#[test]
fn max_index_entries_zero_is_unlimited_and_positive_cap_uses_bfs_policy_priority() {
    let tmp = TestTempDir::new("max-index-entries-cap");
    let root = tmp.join("home");
    fs::create_dir_all(root.join("code")).unwrap();
    fs::create_dir_all(root.join(".codex")).unwrap();
    fs::create_dir_all(root.join(".local/share")).unwrap();

    let code_file = root.join("code/app.rs");
    let codex_file = root.join(".codex/AGENTS.md");
    fs::write(&code_file, b"fn main() {}").unwrap();
    fs::write(&codex_file, b"# agents").unwrap();
    for i in 0..30 {
        fs::write(root.join(format!(".local/share/junk_{i:02}.dat")), b"x").unwrap();
    }

    let unlimited_policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: Vec::new(),
        deprioritize_dirs: vec![".local".to_string()],
        max_depth: 5,
        max_index_entries: 0,
    };
    let capped_policy = IndexPolicy {
        max_index_entries: 7,
        ..unlimited_policy.clone()
    };
    assert_ne!(unlimited_policy.fingerprint(), capped_policy.fingerprint());
    let other_deprio_policy = IndexPolicy {
        deprioritize_dirs: vec![".var".to_string()],
        ..unlimited_policy.clone()
    };
    assert_ne!(
        unlimited_policy.fingerprint(),
        other_deprio_policy.fingerprint()
    );

    let cancel = AtomicU64::new(0);
    let mgr = make_isolated_manager(&tmp);
    let snap_unlimited = mgr
        .rebuild_from_disk(&unlimited_policy, &cancel, 0)
        .unwrap();
    assert!(!snap_unlimited.truncated);
    assert_eq!(snap_unlimited.len(), 36);

    let snap_capped = mgr.rebuild_from_disk(&capped_policy, &cancel, 0).unwrap();
    assert!(snap_capped.truncated);
    assert_eq!(snap_capped.len(), 7);
    let indexed_paths: HashSet<PathBuf> = (0..snap_capped.len())
        .map(|i| snap_capped.get_path(i).to_path_buf())
        .collect();
    assert!(indexed_paths.contains(&code_file));
    assert!(indexed_paths.contains(&codex_file));
}

#[test]
fn publish_seq_increments_monotonically_and_skips_redundant_cache_load() {
    let tmp = TestTempDir::new("idx-publish-seq");
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("alpha.md"), b"hello").unwrap();

    let policy = IndexPolicy {
        roots: vec![root],
        exclude_dirs: Vec::new(),
        deprioritize_dirs: Vec::new(),
        max_depth: 4,
        max_index_entries: 0,
    };
    let cancel = AtomicU64::new(0);
    let mgr = make_isolated_manager(&tmp);
    assert_eq!(mgr.current_publish_seq(), 0);

    let mut notified = Vec::new();
    let snap1 = mgr
        .rebuild_from_disk_with_notify(&policy, &cancel, 0, |snap, seq| {
            notified.push((snap.truncated, seq));
        })
        .unwrap();
    assert!(!snap1.truncated);
    assert_eq!(mgr.current_publish_seq(), 1);
    assert_eq!(notified, vec![(false, 1)]);

    let kept = mgr.try_load_cached_snapshot(&policy).unwrap();
    assert_eq!(kept.len(), snap1.len());
    assert_eq!(mgr.current_publish_seq(), 1);

    mgr.clear_snapshot();
    assert_eq!(mgr.current_publish_seq(), 1);

    notified.clear();
    let snap3 = mgr
        .load_and_refresh_sync_with_notify(&policy, &cancel, 0, |snap, seq| {
            notified.push((snap.truncated, seq));
        })
        .unwrap();
    assert!(!snap3.truncated);
    assert_eq!(mgr.current_publish_seq(), 3);
    assert_eq!(notified, vec![(false, 2), (false, 3)]);
}

#[test]
fn index_manager_search_falls_back_to_disk_when_uncovered() {
    let tmp = TestTempDir::new("search-fallback");
    let root = tmp.join("uncovered");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("hello.md"), b"# hi").unwrap();

    let mgr = make_isolated_manager(&tmp);
    let sel = Selector::parse("*.md").unwrap();
    let out = mgr.search(
        &root,
        &sel,
        &SearchOptions::default(),
        Arc::new(AtomicU64::new(0)),
        0,
        None,
    );
    assert_eq!(out.hits.len(), 1);
    assert_eq!(out.hits[0].name, "hello.md");
}
