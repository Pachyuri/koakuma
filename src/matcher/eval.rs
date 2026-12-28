use super::ast::{ContentMatcher, Expr, Predicate, TimeSpec};
use super::{EntryMeta, EntryMetaRef, EvalContext, FileKind, TriBool};
use chrono::{DateTime, Duration, Local, NaiveTime, TimeZone, Weekday};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::Path;
use std::time::SystemTime;

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;

const MAX_DIR_CHILD_SCAN: usize = 10_000;

// =============================================================================
// Per-entry IO cache (merges dir child/empty scans and file content reads)
// =============================================================================

enum DirReadState {
    Loaded { names: Vec<String>, complete: bool },
    Error,
}

enum FileContentState {
    Text {
        text: String,
        text_lower: Option<String>,
    },
    Unknown,
}

#[derive(Default)]
pub(super) struct EntryIoCache {
    dir_state: Option<DirReadState>,
    content_state: Option<FileContentState>,
}

impl EntryIoCache {
    fn ensure_dir_loaded(&mut self, dir: &Path, ctx: &mut EvalContext) -> &DirReadState {
        if self.dir_state.is_none() {
            let state = match fs::read_dir(dir) {
                Ok(rd) => {
                    let mut names = Vec::new();
                    let mut complete = true;
                    let mut had_err = false;
                    for item in rd {
                        if ctx.is_cancelled() {
                            complete = false;
                            break;
                        }
                        match item {
                            Ok(_) if names.len() == MAX_DIR_CHILD_SCAN => {
                                complete = false;
                                ctx.truncated = true;
                                break;
                            }
                            Ok(ent) => {
                                names.push(ent.file_name().to_string_lossy().into_owned());
                            }
                            Err(_) => {
                                had_err = true;
                                complete = false;
                                ctx.had_errors = true;
                            }
                        }
                    }
                    if had_err && names.is_empty() {
                        DirReadState::Error
                    } else {
                        DirReadState::Loaded { names, complete }
                    }
                }
                Err(_) => {
                    ctx.had_errors = true;
                    DirReadState::Error
                }
            };
            self.dir_state = Some(state);
        }
        self.dir_state.as_ref().unwrap()
    }

    fn ensure_content_loaded(
        &mut self,
        entry: &EntryMeta,
        ctx: &mut EvalContext,
        need_lower: bool,
    ) -> &FileContentState {
        if self.content_state.is_none() {
            let state = load_file_content(entry, ctx);
            self.content_state = Some(state);
        }
        if need_lower {
            if let Some(FileContentState::Text {
                text, text_lower, ..
            }) = self.content_state.as_mut()
            {
                if text_lower.is_none() {
                    *text_lower = Some(text.to_lowercase());
                }
            }
        }
        self.content_state.as_ref().unwrap()
    }
}

fn load_file_content(entry: &EntryMeta, ctx: &mut EvalContext) -> FileContentState {
    if ctx.is_cancelled() {
        return FileContentState::Unknown;
    }
    if entry.kind != FileKind::RegularFile {
        return FileContentState::Unknown;
    }
    if entry.size > ctx.budget.max_content_file_size
        || entry.size > ctx.budget.max_content_read_per_file as u64
    {
        ctx.truncated = true;
        return FileContentState::Unknown;
    }
    if ctx.content_bytes_read >= ctx.budget.max_content_read_per_query {
        ctx.truncated = true;
        return FileContentState::Unknown;
    }

    let remaining_query = ctx
        .budget
        .max_content_read_per_query
        .saturating_sub(ctx.content_bytes_read);
    let max_to_read = ctx.budget.max_content_read_per_file.min(remaining_query);
    if max_to_read == 0 || entry.size > max_to_read as u64 {
        ctx.truncated = true;
        return FileContentState::Unknown;
    }

    let mut file = match open_regular_file_safe(&entry.path) {
        Ok(f) => f,
        Err(_) => {
            ctx.had_errors = true;
            return FileContentState::Unknown;
        }
    };

    // Re-verify open fd metadata to close TOCTOU window
    let fd_meta = match file.metadata() {
        Ok(m) => m,
        Err(_) => {
            ctx.had_errors = true;
            return FileContentState::Unknown;
        }
    };
    if !fd_meta.file_type().is_file() {
        return FileContentState::Unknown;
    }
    if fd_meta.len() > ctx.budget.max_content_file_size || fd_meta.len() > max_to_read as u64 {
        ctx.truncated = true;
        return FileContentState::Unknown;
    }

    let mut buf = Vec::with_capacity(max_to_read.min(64 * 1024));
    let mut chunk = [0u8; 16 * 1024];

    loop {
        if ctx.is_cancelled() {
            return FileContentState::Unknown;
        }
        let left = max_to_read - buf.len();
        if left == 0 {
            // At the byte cap, verify the length on the opened descriptor without an extra read.
            match file.metadata() {
                Ok(meta) if meta.len() == buf.len() as u64 => break,
                Ok(_) => {
                    ctx.truncated = true;
                    return FileContentState::Unknown;
                }
                Err(_) => {
                    ctx.had_errors = true;
                    return FileContentState::Unknown;
                }
            }
        }
        let want = left.min(chunk.len());
        match file.read(&mut chunk[..want]) {
            Ok(0) => break,
            Ok(n) => {
                ctx.content_bytes_read += n;
                if chunk[..n].contains(&0u8) {
                    return FileContentState::Unknown;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                ctx.had_errors = true;
                return FileContentState::Unknown;
            }
        }
    }

    if ctx.is_cancelled() {
        return FileContentState::Unknown;
    }
    let text = String::from_utf8_lossy(&buf).into_owned();
    FileContentState::Text {
        text,
        text_lower: None,
    }
}

fn open_regular_file_safe(path: &Path) -> std::io::Result<File> {
    if !path.symlink_metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "content path is no longer a regular file",
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    opts.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    opts.open(path)
}

// =============================================================================
// Two-Stage Three-Valued Evaluation & Relevance Scoring
// =============================================================================

pub(super) fn eval_expr_stage_a(expr: &Expr, entry: &EntryMeta, ctx: &EvalContext) -> TriBool {
    let meta_ref = entry.as_meta_ref();
    eval_expr_stage_a_ref(expr, &meta_ref, ctx)
}

pub(super) fn eval_expr_stage_a_ref(
    expr: &Expr,
    entry: &EntryMetaRef<'_>,
    ctx: &EvalContext,
) -> TriBool {
    match expr {
        Expr::And(a, b) => {
            let lhs = eval_expr_stage_a_ref(a, entry, ctx);
            if lhs == TriBool::False {
                return TriBool::False;
            }
            lhs.and(eval_expr_stage_a_ref(b, entry, ctx))
        }
        Expr::Or(a, b) => {
            let lhs = eval_expr_stage_a_ref(a, entry, ctx);
            if lhs == TriBool::True {
                return TriBool::True;
            }
            lhs.or(eval_expr_stage_a_ref(b, entry, ctx))
        }
        Expr::Not(inner) => eval_expr_stage_a_ref(inner, entry, ctx).not(),
        Expr::Pred(pred) => eval_pred_stage_a_ref(pred, entry, ctx),
    }
}

fn eval_pred_stage_a(pred: &Predicate, entry: &EntryMeta, ctx: &EvalContext) -> TriBool {
    let meta_ref = entry.as_meta_ref();
    eval_pred_stage_a_ref(pred, &meta_ref, ctx)
}

fn eval_pred_stage_a_ref(pred: &Predicate, entry: &EntryMetaRef<'_>, ctx: &EvalContext) -> TriBool {
    match pred {
        Predicate::Kind(k) => TriBool::from_bool(entry.kind == *k),
        Predicate::Hidden => TriBool::from_bool(entry.name.starts_with('.')),
        Predicate::Empty => match entry.kind {
            FileKind::RegularFile => TriBool::from_bool(entry.size == 0),
            FileKind::Dir => TriBool::Unknown,
            _ => TriBool::False,
        },
        Predicate::Name { matcher, .. } => {
            TriBool::from_bool(matcher.matches(entry.name, Some(entry.name_lower)))
        }
        Predicate::Ext {
            exts,
            case_sensitive,
        } => {
            if entry.kind == FileKind::Dir {
                return TriBool::False;
            }
            match extract_extension(entry.name) {
                Some(ext) => {
                    if *case_sensitive
                        || (ext.is_ascii() && ext.bytes().all(|b| !b.is_ascii_uppercase()))
                    {
                        TriBool::from_bool(exts.contains(ext))
                    } else {
                        TriBool::from_bool(exts.contains(&ext.to_lowercase()))
                    }
                }
                None => TriBool::False,
            }
        }
        Predicate::Path {
            matcher,
            match_absolute,
        } => {
            let target = if *match_absolute {
                entry.normalized_abs_path()
            } else {
                entry.normalized_rel_path(&ctx.root)
            };
            TriBool::from_bool(matcher.matches(target.as_ref(), None))
        }
        Predicate::Child(_) => {
            if entry.kind != FileKind::Dir {
                TriBool::False
            } else {
                TriBool::Unknown
            }
        }
        Predicate::Content(_) => {
            if entry.kind != FileKind::RegularFile {
                TriBool::False
            } else {
                TriBool::Unknown
            }
        }
        Predicate::Size(cmp) => {
            if entry.kind == FileKind::Dir {
                TriBool::False
            } else {
                TriBool::from_bool(cmp.matches(entry.size))
            }
        }
        Predicate::Mtime(spec) => eval_mtime(*spec, entry.modified, ctx.now),
        Predicate::Depth(cmp) => TriBool::from_bool(cmp.matches(entry.depth)),
    }
}

pub(super) fn eval_expr_full(
    expr: &Expr,
    entry: &EntryMeta,
    ctx: &mut EvalContext,
    cache: &mut EntryIoCache,
) -> TriBool {
    if ctx.is_cancelled() {
        return TriBool::Unknown;
    }
    match expr {
        Expr::And(a, b) => {
            let lhs = eval_expr_full(a, entry, ctx, cache);
            if lhs == TriBool::False {
                return TriBool::False;
            }
            lhs.and(eval_expr_full(b, entry, ctx, cache))
        }
        Expr::Or(a, b) => {
            let lhs = eval_expr_full(a, entry, ctx, cache);
            if lhs == TriBool::True {
                return TriBool::True;
            }
            lhs.or(eval_expr_full(b, entry, ctx, cache))
        }
        Expr::Not(inner) => eval_expr_full(inner, entry, ctx, cache).not(),
        Expr::Pred(pred) => eval_pred_full(pred, entry, ctx, cache),
    }
}

fn eval_pred_full(
    pred: &Predicate,
    entry: &EntryMeta,
    ctx: &mut EvalContext,
    cache: &mut EntryIoCache,
) -> TriBool {
    match pred {
        Predicate::Empty if entry.kind == FileKind::Dir => {
            match cache.ensure_dir_loaded(&entry.path, ctx) {
                DirReadState::Error => TriBool::Unknown,
                DirReadState::Loaded { names, complete } => {
                    if !names.is_empty() {
                        TriBool::False
                    } else if *complete {
                        TriBool::True
                    } else {
                        TriBool::Unknown
                    }
                }
            }
        }
        Predicate::Child(matcher) => {
            if entry.kind != FileKind::Dir {
                return TriBool::False;
            }
            match cache.ensure_dir_loaded(&entry.path, ctx) {
                DirReadState::Error => TriBool::Unknown,
                DirReadState::Loaded { names, complete } => {
                    if names.iter().any(|n| matcher.matches(n)) {
                        TriBool::True
                    } else if *complete {
                        TriBool::False
                    } else {
                        TriBool::Unknown
                    }
                }
            }
        }
        Predicate::Content(matcher) => {
            if entry.kind != FileKind::RegularFile {
                return TriBool::False;
            }
            let need_lower = matches!(
                matcher,
                ContentMatcher::Substring {
                    case_sensitive: false,
                    ..
                }
            );
            match cache.ensure_content_loaded(entry, ctx, need_lower) {
                FileContentState::Unknown => TriBool::Unknown,
                FileContentState::Text { text, text_lower } => {
                    TriBool::from_bool(matcher.matches(text, text_lower.as_deref()))
                }
            }
        }
        _ => eval_pred_stage_a(pred, entry, ctx),
    }
}

fn extract_extension(name: &str) -> Option<&str> {
    let ext = Path::new(name).extension()?.to_str()?;
    if ext.is_empty() {
        None
    } else {
        Some(ext)
    }
}

fn eval_mtime(spec: TimeSpec, modified: Option<SystemTime>, now: DateTime<Local>) -> TriBool {
    let Some(st) = modified else {
        return TriBool::Unknown;
    };
    let dt: DateTime<Local> = st.into();
    let matched = match spec {
        TimeSpec::Today => dt.date_naive() == now.date_naive(),
        TimeSpec::Yesterday => dt.date_naive() == (now.date_naive() - Duration::days(1)),
        TimeSpec::ThisWeek => {
            let week_start_date = now.date_naive().week(Weekday::Mon).first_day();
            let week_start_naive = week_start_date.and_time(NaiveTime::MIN);
            let week_start = Local
                .from_local_datetime(&week_start_naive)
                .earliest()
                .unwrap_or(now);
            dt >= week_start && dt.date_naive() <= now.date_naive()
        }
        TimeSpec::Within(dur) => now.signed_duration_since(dt) <= dur,
        TimeSpec::OlderThan(dur) => now.signed_duration_since(dt) > dur,
        TimeSpec::OlderOrEqual(dur) => now.signed_duration_since(dt) >= dur,
    };
    TriBool::from_bool(matched)
}

pub(super) fn relevance_score_for_terms(bare_terms: &[String], entry: &EntryMeta) -> i32 {
    let meta_ref = entry.as_meta_ref();
    relevance_score_for_terms_ref(bare_terms, &meta_ref)
}

pub(super) fn relevance_score_for_terms_ref(
    bare_terms: &[String],
    entry: &EntryMetaRef<'_>,
) -> i32 {
    if bare_terms.is_empty() {
        return 0;
    }
    let mut total = 0i32;
    for term in bare_terms {
        if entry.name_lower == *term {
            total += 120;
        } else if entry.name_lower.starts_with(term.as_str()) {
            total += 80;
        } else if let Some(pos) = entry.name_lower.find(term.as_str()) {
            total += 40 - (pos.min(30) as i32);
        }
    }
    total - (entry.name.len().min(60) as i32 / 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs_util::test_support::TestTempDir;
    use crate::matcher::{QueryBudget, Selector};

    #[test]
    fn content_read_short_circuits_at_zero_bytes_when_size_exceeds_per_file_budget() {
        let dir = TestTempDir::new("eval-budget");
        let file = dir.join("big.txt");
        fs::write(&file, b"0123456789abcdef").unwrap();

        let entry = EntryMeta::from_path(&file, Some(&dir)).unwrap();
        let selector = Selector::parse("content:0123").unwrap();
        let mut ctx = EvalContext::new(
            dir.to_path_buf(),
            QueryBudget {
                max_content_read_per_file: 4,
                ..QueryBudget::default()
            },
        );
        assert_eq!(selector.eval_full(&entry, &mut ctx), TriBool::Unknown);
        assert!(ctx.truncated);
        assert_eq!(
            ctx.content_bytes_read, 0,
            "oversized file relative to per-file budget must short-circuit with 0 bytes read"
        );

        // Also verify post-fstat short-circuit when file grows after EntryMeta snapshot.
        let small_entry = EntryMeta { size: 2, ..entry };
        let mut ctx2 = EvalContext::new(
            dir.to_path_buf(),
            QueryBudget {
                max_content_read_per_file: 4,
                ..QueryBudget::default()
            },
        );
        assert_eq!(
            selector.eval_full(&small_entry, &mut ctx2),
            TriBool::Unknown
        );
        assert!(ctx2.truncated);
        assert_eq!(
            ctx2.content_bytes_read, 0,
            "file that grew past max_to_read before fstat must short-circuit with 0 bytes read"
        );
    }
}
