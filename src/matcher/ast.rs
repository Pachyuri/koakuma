use super::FileKind;
use chrono::Duration;
use globset::GlobMatcher;
use regex::Regex;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub(super) enum Expr {
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    Pred(Predicate),
}

#[derive(Debug, Clone)]
pub(super) enum TextMatcher {
    Substring {
        needle: String,
        case_sensitive: bool,
    },
    Glob(GlobMatcher),
    Regex(Regex),
}

impl TextMatcher {
    pub(super) fn matches(&self, text: &str, text_lower: Option<&str>) -> bool {
        match self {
            TextMatcher::Substring {
                needle,
                case_sensitive,
            } => {
                if *case_sensitive {
                    text.contains(needle.as_str())
                } else if let Some(lower) = text_lower {
                    lower.contains(needle.as_str())
                } else {
                    text.to_lowercase().contains(needle.as_str())
                }
            }
            TextMatcher::Glob(g) => g.is_match(text),
            TextMatcher::Regex(re) => re.is_match(text),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum ChildMatcher {
    Exact {
        target: String,
        target_lower: String,
        case_sensitive: bool,
    },
    Glob(GlobMatcher),
    Regex(Regex),
}

impl ChildMatcher {
    pub(super) fn matches(&self, name: &str) -> bool {
        match self {
            ChildMatcher::Exact {
                target,
                target_lower,
                case_sensitive,
            } => {
                if *case_sensitive {
                    name == target
                } else {
                    name.to_lowercase() == *target_lower
                }
            }
            ChildMatcher::Glob(g) => g.is_match(name),
            ChildMatcher::Regex(re) => re.is_match(name),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum ContentMatcher {
    Substring {
        needle: String,
        case_sensitive: bool,
    },
    LineGlob(GlobMatcher),
    Regex(Regex),
}

impl ContentMatcher {
    pub(super) fn matches(&self, text: &str, text_lower: Option<&str>) -> bool {
        match self {
            ContentMatcher::Substring {
                needle,
                case_sensitive,
            } => {
                if *case_sensitive {
                    text.contains(needle.as_str())
                } else if let Some(lower) = text_lower {
                    lower.contains(needle.as_str())
                } else {
                    text.to_lowercase().contains(needle.as_str())
                }
            }
            ContentMatcher::LineGlob(g) => text.lines().any(|line| g.is_match(line)),
            ContentMatcher::Regex(re) => re.is_match(text),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum NumCmp<T> {
    Eq(T),
    Gt(T),
    Ge(T),
    Lt(T),
    Le(T),
    Range(Option<T>, Option<T>), // inclusive [min, max]
}

impl<T: PartialOrd + Copy> NumCmp<T> {
    pub(super) fn matches(&self, val: T) -> bool {
        match *self {
            NumCmp::Eq(x) => val == x,
            NumCmp::Gt(x) => val > x,
            NumCmp::Ge(x) => val >= x,
            NumCmp::Lt(x) => val < x,
            NumCmp::Le(x) => val <= x,
            NumCmp::Range(min, max) => {
                min.map_or(true, |lo| val >= lo) && max.map_or(true, |hi| val <= hi)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum TimeSpec {
    Today,
    Yesterday,
    ThisWeek,
    Within(Duration),       // dm:7d, dm:<7d, dm:<=7d
    OlderThan(Duration),    // dm:>7d
    OlderOrEqual(Duration), // dm:>=7d
}

#[derive(Debug, Clone)]
pub(super) enum Predicate {
    Kind(FileKind),
    Hidden,
    Empty,
    Name {
        matcher: TextMatcher,
        is_bare: bool,
    },
    Ext {
        exts: HashSet<String>,
        case_sensitive: bool,
    },
    Path {
        matcher: TextMatcher,
        match_absolute: bool,
    },
    Child(ChildMatcher),
    Content(ContentMatcher),
    Size(NumCmp<u64>),
    Mtime(TimeSpec),
    Depth(NumCmp<usize>),
}

pub(super) fn collect_flags(
    expr: &Expr,
    has_content: &mut bool,
    has_child: &mut bool,
    has_empty: &mut bool,
) {
    match expr {
        Expr::And(a, b) | Expr::Or(a, b) => {
            collect_flags(a, has_content, has_child, has_empty);
            collect_flags(b, has_content, has_child, has_empty);
        }
        Expr::Not(inner) => collect_flags(inner, has_content, has_child, has_empty),
        Expr::Pred(p) => match p {
            Predicate::Content(_) => *has_content = true,
            Predicate::Child(_) => *has_child = true,
            Predicate::Empty => *has_empty = true,
            _ => {}
        },
    }
}

pub(super) fn expr_max_depth_bound(expr: &Expr) -> Option<usize> {
    match expr {
        Expr::Pred(Predicate::Depth(cmp)) => match *cmp {
            NumCmp::Eq(n) | NumCmp::Le(n) => Some(n),
            NumCmp::Lt(n) => Some(n.saturating_sub(1)),
            NumCmp::Range(_, Some(hi)) => Some(hi),
            _ => None,
        },
        Expr::Pred(_) => None,
        Expr::Not(_) => None,
        Expr::And(a, b) => match (expr_max_depth_bound(a), expr_max_depth_bound(b)) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        },
        Expr::Or(a, b) => match (expr_max_depth_bound(a), expr_max_depth_bound(b)) {
            (Some(x), Some(y)) => Some(x.max(y)),
            _ => None,
        },
    }
}

pub(super) fn expr_is_simple_bare_terms(expr: &Expr) -> bool {
    match expr {
        Expr::Pred(Predicate::Name {
            matcher:
                TextMatcher::Substring {
                    case_sensitive: false,
                    ..
                },
            is_bare: true,
        }) => true,
        Expr::And(a, b) => expr_is_simple_bare_terms(a) && expr_is_simple_bare_terms(b),
        _ => false,
    }
}

fn pattern_starts_with_dotfile_name(pat: &str) -> bool {
    pat.starts_with('.') && pat != "." && pat != ".."
}

fn pattern_targets_hidden_path_segment(pat: &str) -> bool {
    pat.split('/').any(pattern_starts_with_dotfile_name)
}

fn regex_targets_dotfile_name(pat: &str) -> bool {
    pat.starts_with(r"\.") || pat.starts_with(r"^\.")
}

fn regex_targets_hidden_path_segment(pat: &str) -> bool {
    regex_targets_dotfile_name(pat) || pat.contains(r"/\.")
}

pub(super) fn expr_explicitly_targets_hidden(expr: &Expr) -> bool {
    fn walk(expr: &Expr, negated: bool) -> bool {
        match expr {
            Expr::And(a, b) | Expr::Or(a, b) => walk(a, negated) || walk(b, negated),
            Expr::Not(inner) => walk(inner, !negated),
            Expr::Pred(pred) => {
                if negated {
                    return false;
                }
                match pred {
                    Predicate::Hidden => true,
                    Predicate::Name { matcher, .. } => match matcher {
                        TextMatcher::Substring { needle, .. } => {
                            pattern_starts_with_dotfile_name(needle)
                        }
                        TextMatcher::Glob(g) => pattern_starts_with_dotfile_name(g.glob().glob()),
                        TextMatcher::Regex(re) => regex_targets_dotfile_name(re.as_str()),
                    },
                    Predicate::Path { matcher, .. } => match matcher {
                        TextMatcher::Substring { needle, .. } => {
                            pattern_targets_hidden_path_segment(needle)
                        }
                        TextMatcher::Glob(g) => {
                            pattern_targets_hidden_path_segment(g.glob().glob())
                        }
                        TextMatcher::Regex(re) => regex_targets_hidden_path_segment(re.as_str()),
                    },
                    _ => false,
                }
            }
        }
    }
    walk(expr, false)
}
