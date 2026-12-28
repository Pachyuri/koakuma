//! Optional policy presets for desktop environments.
//!
//! The core engine (`IndexPolicy::default()`, `SearchOptions::default()`) is policy-agnostic and
//! leaves `exclude_dirs` and `deprioritize_dirs` empty. Callers targeting a Linux desktop can
//! opt into these helpers or build custom lists.

/// Suggested single-segment directory names to exclude from background indexing and recursive
/// search on a Linux desktop.
pub const LINUX_DESKTOP_DEFAULT_EXCLUDES: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    ".cache",
    "dist",
    ".cargo",
    ".rustup",
    ".gradle",
    ".npm",
    ".pub-cache",
    ".m2",
    "vendor",
    "Trash",
    ".pnpm-store",
];

/// Suggested single-segment directory names to visit last during BFS traversal and mildly
/// deprioritize in search ranking (automatically exempted when searching inside one of them).
pub const LINUX_DESKTOP_DEFAULT_DEPRIORITIZE_DIRS: &[&str] =
    &[".local", ".var", ".steam", ".mozilla", ".wine"];

/// Returns [`LINUX_DESKTOP_DEFAULT_EXCLUDES`] as owned `String` values.
pub fn linux_desktop_default_excludes() -> Vec<String> {
    LINUX_DESKTOP_DEFAULT_EXCLUDES
        .iter()
        .map(|dir| (*dir).to_string())
        .collect()
}

/// Returns [`LINUX_DESKTOP_DEFAULT_DEPRIORITIZE_DIRS`] as owned `String` values.
pub fn linux_desktop_default_deprioritize_dirs() -> Vec<String> {
    LINUX_DESKTOP_DEFAULT_DEPRIORITIZE_DIRS
        .iter()
        .map(|dir| (*dir).to_string())
        .collect()
}
