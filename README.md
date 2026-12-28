# koakuma

Lightweight, pure-Rust flat-arena file indexing, selector matching, and fair round-robin BFS search engine extracted from [Pachyuri](https://github.com/pachyuri/pachyuri).

- **Zero GUI / async runtime dependencies** — no GTK, GLib, or Tokio; millisecond cold start suitable for file managers, desktop launchers, and CLI runners.
- **Flat-arena snapshots (`IndexSnapshot`)** — stores all paths, lowercased basenames, and fixed-size metadata records in 3 contiguous buffers with atomic checksummed binary persistence.
- **Two-stage Kleene 3-valued selector engine (`matcher::Selector`)** — pure metadata Stage A (`name:`, `ext:`, `path:`, `size:`, `dm:`, `depth:`, `file:`, `folder:`, `symlink:`, `hidden:`, `type:`, boolean `|`, `!`, `(...)`, `case:`, `regex:`) plus bounded on-demand Stage B I/O (`content:`, `child:`, `empty:`).
- **Policy-agnostic by default** — `IndexPolicy` and `SearchOptions` default to empty exclusion/deprioritization lists; opt-in Linux desktop helpers live in `koakuma::presets`.

## Quick Start (Launcher / Runner Example)

```rust,no_run
use koakuma::fs_util::expand_tilde;
use koakuma::indexer::{IndexManager, IndexPolicy};
use koakuma::matcher::{QueryBudget, Selector};
use koakuma::presets::{linux_desktop_default_deprioritize_dirs, linux_desktop_default_excludes};
use koakuma::search::{recursive_search_with_index, SearchOptions};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cache_dir = PathBuf::from("/tmp/my-runner-cache");
    let data_dir = PathBuf::from("/tmp/my-runner-data");
    let manager = IndexManager::new(
        cache_dir.join("index.bin"),
        data_dir.join("marks.toml"),
        cache_dir.join("rule-cache.bin"),
    );

    let root = expand_tilde("~");
    let policy = IndexPolicy {
        roots: vec![root.clone()],
        exclude_dirs: linux_desktop_default_excludes(),
        deprioritize_dirs: linux_desktop_default_deprioritize_dirs(),
        max_depth: 8,
        max_index_entries: 0, // unlimited (bounded by 256 MiB arena safety guard)
    };

    let cancel = Arc::new(AtomicU64::new(0));
    // Load existing snapshot if valid, then refresh from disk.
    let _ = manager.try_load_cached_snapshot(&policy);
    let _ = manager.rebuild_from_disk(&policy, cancel.as_ref(), 0);

    let selector = Selector::parse("*.md")?;
    let options = SearchOptions {
        show_hidden: true,
        max_depth: 8,
        exclude_dirs: policy.exclude_dirs.clone(),
        deprioritize_dirs: policy.deprioritize_dirs.clone(),
        budget: QueryBudget {
            max_results: 50,
            ..QueryBudget::default()
        },
    };

    let outcome = recursive_search_with_index(
        Some(&manager),
        &root,
        &selector,
        &options,
        Arc::clone(&cancel),
        0,
        None,
    );
    for hit in outcome.hits {
        println!("[{:>4}] {}", hit.score, hit.path.display());
    }
    Ok(())
}
```

## License

Apache-2.0
