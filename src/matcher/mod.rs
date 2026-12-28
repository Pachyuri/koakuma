//! Two-stage Kleene three-valued file selector matcher.

mod ast;
mod eval;
mod parser;

use ast::{
    collect_flags, expr_explicitly_targets_hidden, expr_is_simple_bare_terms, expr_max_depth_bound,
    Expr,
};
use chrono::{DateTime, Local};
use eval::{
    eval_expr_full, eval_expr_stage_a, eval_expr_stage_a_ref, relevance_score_for_terms,
    relevance_score_for_terms_ref, EntryIoCache,
};
use parser::parse_query;
use std::borrow::Cow;
use std::fmt;
use std::fs::{self, Metadata};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::SystemTime;

#[cfg(unix)]
use std::os::unix::fs::FileTypeExt;

pub use parser::{is_selector_prefix, parse_byte_size};

pub const MAX_QUERY_LEN: usize = 1024;
pub const MAX_AST_NODES: usize = 128;
pub const MAX_NESTING_DEPTH: usize = 16;
pub const REGEX_SIZE_LIMIT: usize = 4 * 1024 * 1024;

/// Offending token reported by [`ParseErrorKind::UnexpectedToken`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnexpectedToken {
    LParen,
    RParen,
    Pipe,
    Bang,
    Term,
}

impl fmt::Display for UnexpectedToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LParen => f.write_str("'('"),
            Self::RParen => f.write_str("')'"),
            Self::Pipe => f.write_str("'|'"),
            Self::Bang => f.write_str("'!'"),
            Self::Term => f.write_str("term"),
        }
    }
}

/// Structured error returned by [`parse_byte_size`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ByteSizeError {
    Empty,
    InvalidNumber { value: String },
    Overflow { value: String },
    UnknownUnit { unit: String },
    U64Overflow { value: String },
}

impl fmt::Display for ByteSizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("Empty size value"),
            Self::InvalidNumber { value } => write!(f, "Invalid size number: '{value}'"),
            Self::Overflow { value } => write!(f, "Size value overflow or invalid: '{value}'"),
            Self::UnknownUnit { unit } => write!(f, "Unknown size unit: '{unit}'"),
            Self::U64Overflow { value } => write!(f, "Size value overflows u64: '{value}'"),
        }
    }
}

impl std::error::Error for ByteSizeError {}

impl From<ByteSizeError> for ParseErrorKind {
    fn from(err: ByteSizeError) -> Self {
        match err {
            ByteSizeError::Empty => Self::EmptySize,
            ByteSizeError::InvalidNumber { value } => Self::InvalidSizeNumber { value },
            ByteSizeError::Overflow { value } => Self::SizeOverflow { value },
            ByteSizeError::UnknownUnit { unit } => Self::UnknownSizeUnit { unit },
            ByteSizeError::U64Overflow { value } => Self::SizeU64Overflow { value },
        }
    }
}

/// Structured selector syntax error category carrying exact offending tokens/values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseErrorKind {
    QueryTooLong { max: usize },
    EmptyQuery,
    UnexpectedToken { token: UnexpectedToken },
    MissingDelimAfterQuote,
    UnclosedQuote,
    InvalidQuotePosition,
    AstTooLarge { max: usize },
    MissingRhsOr,
    MissingExprAfterNot,
    ExpectedExprEof,
    NestingTooDeep { max: usize },
    EmptyParens,
    UnclosedParen,
    ExtraRParen,
    MissingLhsOr,
    UnexpectedBang,
    MissingTermAfterModifier,
    UnsupportedRegex { name: String },
    NoArgAllowed { name: String },
    MissingArg { name: String },
    UnknownFileType { value: String },
    EmptyExtItem,
    InvalidExt,
    UnknownFunction { name: String },
    InvalidRegex { err: String },
    InvalidGlob { err: String },
    EmptySize,
    InvalidSizeNumber { value: String },
    SizeOverflow { value: String },
    UnknownSizeUnit { unit: String },
    SizeU64Overflow { value: String },
    EmptySizeRange,
    InvertedSizeRange,
    InvalidDepth { value: String },
    EmptyDepthRange,
    InvertedDepthRange,
    InvalidTimeExpr { value: String },
    TimeOverflow { value: String },
    UnknownTimeUnit { unit: String },
    TimeOutOfRange { value: String },
}

impl fmt::Display for ParseErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueryTooLong { max } => write!(f, "Query length exceeds limit ({max} bytes)"),
            Self::EmptyQuery => f.write_str("Empty query"),
            Self::UnexpectedToken { token } => write!(f, "Unexpected token: {token}"),
            Self::MissingDelimAfterQuote => {
                f.write_str("Missing token delimiter after closing quote")
            }
            Self::UnclosedQuote => f.write_str("Unclosed double quote"),
            Self::InvalidQuotePosition => {
                f.write_str("Invalid quote position; wrap the entire argument in quotes")
            }
            Self::AstTooLarge { max } => write!(f, "AST node count exceeds limit ({max})"),
            Self::MissingRhsOr => f.write_str("Missing expression after '|'"),
            Self::MissingExprAfterNot => f.write_str("Missing expression after '!'"),
            Self::ExpectedExprEof => f.write_str("Expected expression, reached end of query"),
            Self::NestingTooDeep { max } => {
                write!(f, "Parentheses nesting depth exceeds limit ({max})")
            }
            Self::EmptyParens => f.write_str("Empty parentheses expression"),
            Self::UnclosedParen => f.write_str("Unclosed parenthesis, missing ')'"),
            Self::ExtraRParen => f.write_str("Unexpected ')'"),
            Self::MissingLhsOr => f.write_str("Missing expression before '|'"),
            Self::UnexpectedBang => f.write_str("Unexpected '!'"),
            Self::MissingTermAfterModifier => {
                f.write_str("Missing term or function after modifier")
            }
            Self::UnsupportedRegex { name } => {
                write!(f, "{name} does not support regex: modifier")
            }
            Self::NoArgAllowed { name } => write!(f, "{name} does not accept an argument"),
            Self::MissingArg { name } => write!(f, "{name} requires an argument"),
            Self::UnknownFileType { value } => write!(f, "Unknown file type: '{value}'"),
            Self::EmptyExtItem => f.write_str("ext: contains an empty extension entry"),
            Self::InvalidExt => f.write_str("Invalid extension"),
            Self::UnknownFunction { name } => write!(f, "Unknown function: '{name}:'"),
            Self::InvalidRegex { err } => write!(f, "Invalid regular expression: {err}"),
            Self::InvalidGlob { err } => write!(f, "Invalid wildcard pattern: {err}"),
            Self::EmptySize => f.write_str("Empty size value"),
            Self::InvalidSizeNumber { value } => write!(f, "Invalid size number: '{value}'"),
            Self::SizeOverflow { value } => {
                write!(f, "Size value overflow or invalid: '{value}'")
            }
            Self::UnknownSizeUnit { unit } => write!(f, "Unknown size unit: '{unit}'"),
            Self::SizeU64Overflow { value } => write!(f, "Size value overflows u64: '{value}'"),
            Self::EmptySizeRange => f.write_str("size: range cannot be empty"),
            Self::InvertedSizeRange => f.write_str("size: lower bound exceeds upper bound"),
            Self::InvalidDepth { value } => write!(f, "Invalid depth value: '{value}'"),
            Self::EmptyDepthRange => f.write_str("depth: range cannot be empty"),
            Self::InvertedDepthRange => f.write_str("depth: lower bound exceeds upper bound"),
            Self::InvalidTimeExpr { value } => write!(
                f,
                "Invalid time expression: '{value}' (examples: today, 30m, 24h, 7d)"
            ),
            Self::TimeOverflow { value } => write!(f, "Time value overflow: '{value}'"),
            Self::UnknownTimeUnit { unit } => {
                write!(f, "Unknown time unit: '{unit}' (supported: s/m/h/d/w)")
            }
            Self::TimeOutOfRange { value } => write!(f, "Time value out of range: '{value}'"),
        }
    }
}

/// Parse error with byte offset into the query string and structured [`ParseErrorKind`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub offset: usize,
    pub kind: ParseErrorKind,
}

impl ParseError {
    pub fn new(offset: usize, kind: ParseErrorKind) -> Self {
        Self { offset, kind }
    }

    /// Return the English diagnostic message for [`Self::kind`].
    pub fn message(&self) -> String {
        self.kind.to_string()
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Syntax error at offset {}: {}", self.offset, self.kind)
    }
}

impl std::error::Error for ParseError {}

/// Kleene three-valued logic for two-stage evaluation and conservative IO error handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriBool {
    True,
    False,
    Unknown,
}

impl TriBool {
    #[inline]
    pub fn from_bool(b: bool) -> Self {
        if b {
            TriBool::True
        } else {
            TriBool::False
        }
    }

    #[inline]
    pub fn is_true(self) -> bool {
        self == TriBool::True
    }

    #[inline]
    pub fn is_unknown(self) -> bool {
        self == TriBool::Unknown
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Self {
        match self {
            TriBool::True => TriBool::False,
            TriBool::False => TriBool::True,
            TriBool::Unknown => TriBool::Unknown,
        }
    }

    #[inline]
    pub fn and(self, rhs: Self) -> Self {
        match (self, rhs) {
            (TriBool::False, _) | (_, TriBool::False) => TriBool::False,
            (TriBool::True, TriBool::True) => TriBool::True,
            _ => TriBool::Unknown,
        }
    }

    #[inline]
    pub fn or(self, rhs: Self) -> Self {
        match (self, rhs) {
            (TriBool::True, _) | (_, TriBool::True) => TriBool::True,
            (TriBool::False, TriBool::False) => TriBool::False,
            _ => TriBool::Unknown,
        }
    }
}

impl std::ops::Not for TriBool {
    type Output = Self;
    fn not(self) -> Self::Output {
        TriBool::not(self)
    }
}

/// Strict file kind detected via `symlink_metadata` (never following symlinks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    RegularFile,
    Dir,
    Symlink,
    Fifo,
    Socket,
    CharDevice,
    BlockDevice,
    Other,
}

impl FileKind {
    pub fn from_file_type(ft: &fs::FileType) -> Self {
        if ft.is_symlink() {
            return FileKind::Symlink;
        }
        if ft.is_file() {
            return FileKind::RegularFile;
        }
        if ft.is_dir() {
            return FileKind::Dir;
        }
        #[cfg(unix)]
        {
            if ft.is_fifo() {
                return FileKind::Fifo;
            }
            if ft.is_socket() {
                return FileKind::Socket;
            }
            if ft.is_char_device() {
                return FileKind::CharDevice;
            }
            if ft.is_block_device() {
                return FileKind::BlockDevice;
            }
        }
        FileKind::Other
    }

    pub fn from_path(path: &Path) -> std::io::Result<Self> {
        let meta = fs::symlink_metadata(path)?;
        Ok(Self::from_file_type(&meta.file_type()))
    }
}

/// Metadata snapshot of a filesystem entry used by the selector engine.
#[derive(Debug, Clone)]
pub struct EntryMeta {
    pub path: PathBuf,
    pub rel_path: Option<PathBuf>,
    pub name: String,
    pub name_lower: String,
    pub kind: FileKind,
    pub size: u64,
    pub modified: Option<SystemTime>,
    pub depth: usize,
}

impl EntryMeta {
    pub fn from_path(path: &Path, root: Option<&Path>) -> std::io::Result<Self> {
        let meta = fs::symlink_metadata(path)?;
        Ok(Self::from_metadata(path.to_path_buf(), root, &meta))
    }

    pub fn from_metadata(path: PathBuf, root: Option<&Path>, meta: &Metadata) -> Self {
        let kind = FileKind::from_file_type(&meta.file_type());
        let size = if kind == FileKind::Dir { 0 } else { meta.len() };
        Self::from_snapshot(path, root, kind, size, meta.modified().ok())
    }

    pub fn from_snapshot(
        path: PathBuf,
        root: Option<&Path>,
        kind: FileKind,
        size: u64,
        modified: Option<SystemTime>,
    ) -> Self {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        let name_lower = name.to_lowercase();
        let (rel_path, depth) = match root.and_then(|r| path.strip_prefix(r).ok()) {
            Some(rel) => {
                let d = rel.components().count();
                (Some(rel.to_path_buf()), d)
            }
            None => (None, 0),
        };
        Self {
            path,
            rel_path,
            name,
            name_lower,
            kind,
            size,
            modified,
            depth,
        }
    }

    pub fn normalized_rel_path(&self, root: &Path) -> String {
        if let Some(ref rel) = self.rel_path {
            return normalize_slashes(&rel.to_string_lossy());
        }
        if let Ok(rel) = self.path.strip_prefix(root) {
            return normalize_slashes(&rel.to_string_lossy());
        }
        normalize_slashes(&self.path.to_string_lossy())
    }

    pub fn normalized_abs_path(&self) -> String {
        normalize_slashes(&self.path.to_string_lossy())
    }

    pub fn as_meta_ref(&self) -> EntryMetaRef<'_> {
        EntryMetaRef {
            path: &self.path,
            rel_path: self.rel_path.as_deref(),
            name: &self.name,
            name_lower: &self.name_lower,
            kind: self.kind,
            size: self.size,
            modified: self.modified,
            depth: self.depth,
        }
    }
}

/// Zero-copy borrowed metadata view used on the indexed Stage A search hot path.
#[derive(Debug, Clone, Copy)]
pub struct EntryMetaRef<'a> {
    pub path: &'a Path,
    pub rel_path: Option<&'a Path>,
    pub name: &'a str,
    pub name_lower: &'a str,
    pub kind: FileKind,
    pub size: u64,
    pub modified: Option<SystemTime>,
    pub depth: usize,
}

impl<'a> EntryMetaRef<'a> {
    pub fn normalized_rel_path(&self, root: &Path) -> Cow<'a, str> {
        if let Some(rel) = self.rel_path {
            return normalize_slashes_cow(rel.to_string_lossy());
        }
        if let Ok(rel) = self.path.strip_prefix(root) {
            return normalize_slashes_cow(rel.to_string_lossy());
        }
        normalize_slashes_cow(self.path.to_string_lossy())
    }

    pub fn normalized_abs_path(&self) -> Cow<'a, str> {
        normalize_slashes_cow(self.path.to_string_lossy())
    }

    pub fn to_owned_meta(&self) -> EntryMeta {
        EntryMeta {
            path: self.path.to_path_buf(),
            rel_path: self.rel_path.map(Path::to_path_buf),
            name: self.name.to_string(),
            name_lower: self.name_lower.to_string(),
            kind: self.kind,
            size: self.size,
            modified: self.modified,
            depth: self.depth,
        }
    }
}

pub(super) fn normalize_slashes(s: &str) -> String {
    if cfg!(windows) {
        s.replace('\\', "/")
    } else {
        s.to_string()
    }
}

pub(super) fn normalize_slashes_cow(s: Cow<'_, str>) -> Cow<'_, str> {
    if cfg!(windows) {
        Cow::Owned(s.replace('\\', "/"))
    } else {
        s
    }
}

/// Sentinel value for `QueryBudget::max_results` indicating unlimited search results.
pub const UNLIMITED_SEARCH_RESULTS: usize = usize::MAX;

/// Multi-dimensional safety budget for a query execution.
#[derive(Debug, Clone)]
pub struct QueryBudget {
    pub max_visited_entries: usize,
    pub max_content_file_size: u64,
    pub max_content_read_per_file: usize,
    pub max_content_read_per_query: usize,
    pub max_results: usize,
}

impl Default for QueryBudget {
    fn default() -> Self {
        Self {
            max_visited_entries: 50_000,
            max_content_file_size: 2 * 1024 * 1024, // 2 MiB
            max_content_read_per_file: 256 * 1024,  // 256 KiB
            max_content_read_per_query: 64 * 1024 * 1024, // 64 MiB
            max_results: 500,
        }
    }
}

/// Mutable evaluation context tracking root, budget, cancellation, and truncation/errors.
pub struct EvalContext {
    pub root: PathBuf,
    pub budget: QueryBudget,
    pub cancel: Arc<AtomicU64>,
    pub generation: u64,
    pub now: DateTime<Local>,
    pub visited_entries: usize,
    pub content_bytes_read: usize,
    pub truncated: bool,
    pub had_errors: bool,
}

impl EvalContext {
    pub fn new(root: PathBuf, budget: QueryBudget) -> Self {
        Self {
            root,
            budget,
            cancel: Arc::new(AtomicU64::new(0)),
            generation: 0,
            now: Local::now(),
            visited_entries: 0,
            content_bytes_read: 0,
            truncated: false,
            had_errors: false,
        }
    }

    pub fn with_cancellation(
        root: PathBuf,
        budget: QueryBudget,
        cancel: Arc<AtomicU64>,
        generation: u64,
    ) -> Self {
        Self {
            root,
            budget,
            cancel,
            generation,
            now: Local::now(),
            visited_entries: 0,
            content_bytes_read: 0,
            truncated: false,
            had_errors: false,
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) != self.generation
    }
}

/// Compiled selector expression ready for two-stage evaluation.
#[derive(Debug, Clone)]
pub struct Selector {
    root: Expr,
    bare_terms: Vec<String>,
    has_content: bool,
    has_child: bool,
    has_empty: bool,
}

impl Selector {
    pub fn parse(query: &str) -> Result<Self, ParseError> {
        let (root, bare_terms) = parse_query(query)?;

        let mut has_content = false;
        let mut has_child = false;
        let mut has_empty = false;
        collect_flags(&root, &mut has_content, &mut has_child, &mut has_empty);

        Ok(Selector {
            root,
            bare_terms,
            has_content,
            has_child,
            has_empty,
        })
    }

    pub fn has_content_predicate(&self) -> bool {
        self.has_content
    }

    pub fn has_io_predicate(&self) -> bool {
        self.has_content || self.has_child || self.has_empty
    }

    /// Safely derive a maximum traversal depth bound from the full AST, if one exists.
    pub fn max_depth_bound(&self) -> Option<usize> {
        expr_max_depth_bound(&self.root)
    }

    /// Stage A: pure metadata evaluation (no filesystem IO).
    /// Directory `empty:`, `child:`, and RegularFile `content:` yield `TriBool::Unknown`.
    pub fn eval_stage_a(&self, entry: &EntryMeta, ctx: &EvalContext) -> TriBool {
        eval_expr_stage_a(&self.root, entry, ctx)
    }

    /// Zero-copy Stage A evaluation against a borrowed metadata view (no heap allocations
    /// for UTF-8 paths on Unix).
    pub fn eval_stage_a_ref(&self, entry: &EntryMetaRef<'_>, ctx: &EvalContext) -> TriBool {
        eval_expr_stage_a_ref(&self.root, entry, ctx)
    }

    /// Full evaluation (Stage A + on-demand Stage B IO with per-entry caching and budget checks).
    pub fn eval_full(&self, entry: &EntryMeta, ctx: &mut EvalContext) -> TriBool {
        let stage_a = eval_expr_stage_a(&self.root, entry, ctx);
        if stage_a != TriBool::Unknown {
            return stage_a;
        }
        let mut cache = EntryIoCache::default();
        eval_expr_full(&self.root, entry, ctx, &mut cache)
    }

    /// Optional relevance score for sorting matched results using non-glob bare terms.
    pub fn relevance_score(&self, entry: &EntryMeta) -> i32 {
        relevance_score_for_terms(&self.bare_terms, entry)
    }

    /// Zero-copy relevance score for a borrowed metadata view.
    pub fn relevance_score_ref(&self, entry: &EntryMetaRef<'_>) -> i32 {
        relevance_score_for_terms_ref(&self.bare_terms, entry)
    }

    /// Returns `true` when the selector positively targets hidden entries (e.g. `hidden:`,
    /// `.env`, `.gitignore`, `name:.bashrc`, `path:.github/workflows`) without triggering on
    /// negated forms such as `!hidden:` or `!.env`.
    pub fn explicitly_targets_hidden(&self) -> bool {
        expr_explicitly_targets_hidden(&self.root)
    }

    /// If the entire query consists solely of simple case-insensitive bare substring terms
    /// (no explicit `name:`/`ext:`/`path:`/`child:` predicates, no wildcards/regex/boolean ops),
    /// returns those lowercased bare terms so current-directory filter mode can also match
    /// display-name aliases without altering strict selector semantics.
    pub fn simple_bare_terms(&self) -> Option<&[String]> {
        if !self.bare_terms.is_empty() && expr_is_simple_bare_terms(&self.root) {
            Some(&self.bare_terms)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_errors_carry_structured_kinds_and_offsets() {
        assert_eq!(
            Selector::parse("").unwrap_err(),
            ParseError::new(0, ParseErrorKind::EmptyQuery)
        );
        assert_eq!(
            Selector::parse("foo unknown:bar").unwrap_err(),
            ParseError::new(
                4,
                ParseErrorKind::UnknownFunction {
                    name: "unknown".to_string()
                }
            )
        );
        assert_eq!(
            Selector::parse("regex:size:1k").unwrap_err(),
            ParseError::new(
                6,
                ParseErrorKind::UnsupportedRegex {
                    name: "size:".to_string()
                }
            )
        );
        let err = Selector::parse("foo)").unwrap_err();
        assert_eq!(
            err,
            ParseError::new(
                3,
                ParseErrorKind::UnexpectedToken {
                    token: UnexpectedToken::RParen
                }
            )
        );
        assert!(err.to_string().contains("offset 3"));
    }

    #[test]
    fn parse_byte_size_handles_units_and_structured_errors() {
        assert_eq!(parse_byte_size("1024"), Ok(1024));
        assert_eq!(parse_byte_size("2MiB"), Ok(2 * 1024 * 1024));
        assert_eq!(parse_byte_size(""), Err(ByteSizeError::Empty));
        assert_eq!(
            parse_byte_size("12zz"),
            Err(ByteSizeError::UnknownUnit {
                unit: "zz".to_string()
            })
        );
    }
}
