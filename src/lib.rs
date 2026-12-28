//! Lightweight flat-arena file indexing, selector matching, and fair BFS search engine.

pub mod fs_util;
pub mod indexer;
pub mod matcher;
pub mod presets;
pub mod search;

pub use indexer::{
    CompactIndexRecord, IndexManager, IndexPolicy, IndexSnapshot, IndexedEntry, MutationOp,
    PathMarksIndex, RuleProbeCache,
};
pub use matcher::{
    ByteSizeError, EntryMeta, EntryMetaRef, EvalContext, FileKind, ParseError, ParseErrorKind,
    QueryBudget, Selector, TriBool, UnexpectedToken, UNLIMITED_SEARCH_RESULTS,
};
pub use search::{EntryFilter, HitSortField, HitSortKey, SearchHit, SearchOptions, SearchOutcome};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctest {}
