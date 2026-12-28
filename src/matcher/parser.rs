use super::ast::{ChildMatcher, ContentMatcher, Expr, NumCmp, Predicate, TextMatcher, TimeSpec};
use super::{
    normalize_slashes, ByteSizeError, FileKind, ParseError, ParseErrorKind, UnexpectedToken,
    MAX_AST_NODES, MAX_NESTING_DEPTH, MAX_QUERY_LEN, REGEX_SIZE_LIMIT,
};
use chrono::Duration;
use globset::{GlobBuilder, GlobMatcher};
use regex::{Regex, RegexBuilder};
use std::collections::HashSet;

pub(super) fn parse_query(query: &str) -> Result<(Expr, Vec<String>), ParseError> {
    if query.len() > MAX_QUERY_LEN {
        return Err(ParseError::new(
            MAX_QUERY_LEN,
            ParseErrorKind::QueryTooLong { max: MAX_QUERY_LEN },
        ));
    }
    let tokens = tokenize(query)?;
    if tokens.is_empty() {
        return Err(ParseError::new(0, ParseErrorKind::EmptyQuery));
    }

    let mut parser = Parser::new(tokens);
    let root = parser.parse_expr()?;
    if let Some(tok) = parser.peek() {
        return Err(ParseError::new(
            tok.offset(),
            ParseErrorKind::UnexpectedToken {
                token: tok.unexpected_kind(),
            },
        ));
    }
    Ok((root, parser.bare_terms))
}

// =============================================================================
// Lexer
// =============================================================================

#[derive(Debug, Clone)]
enum Token {
    LParen(usize),
    RParen(usize),
    Pipe(usize),
    Bang(usize),
    Atom(RawAtom),
}

#[derive(Debug, Clone)]
struct RawAtom {
    offset: usize,
    /// Unquoted `ident:` prefixes collected before the value (e.g. `["case", "content"]`).
    prefixes: Vec<(String, usize)>,
    value: String,
    value_offset: usize,
    value_quoted: bool,
}

impl Token {
    fn offset(&self) -> usize {
        match self {
            Token::LParen(o) | Token::RParen(o) | Token::Pipe(o) | Token::Bang(o) => *o,
            Token::Atom(a) => a.offset,
        }
    }

    fn unexpected_kind(&self) -> UnexpectedToken {
        match self {
            Token::LParen(_) => UnexpectedToken::LParen,
            Token::RParen(_) => UnexpectedToken::RParen,
            Token::Pipe(_) => UnexpectedToken::Pipe,
            Token::Bang(_) => UnexpectedToken::Bang,
            Token::Atom(_) => UnexpectedToken::Term,
        }
    }
}

fn tokenize(input: &str) -> Result<Vec<Token>, ParseError> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        match ch {
            '(' => {
                tokens.push(Token::LParen(i));
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen(i));
                i += 1;
            }
            '|' => {
                tokens.push(Token::Pipe(i));
                i += 1;
            }
            '!' => {
                tokens.push(Token::Bang(i));
                i += 1;
            }
            '"' => {
                let start = i;
                let (val, next_i) = read_quoted(input, i)?;
                i = next_i;
                tokens.push(Token::Atom(RawAtom {
                    offset: start,
                    prefixes: Vec::new(),
                    value: val,
                    value_offset: start,
                    value_quoted: true,
                }));
            }
            _ => {
                let (atom, next_i) = read_atom(input, i)?;
                i = next_i;
                tokens.push(Token::Atom(atom));
            }
        }
    }
    Ok(tokens)
}

fn read_quoted(input: &str, start: usize) -> Result<(String, usize), ParseError> {
    let mut out = String::new();
    let mut i = start + 1; // skip opening '"'
    let bytes = input.as_bytes();
    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        if ch == '"' {
            let end = i + 1;
            if input[end..]
                .chars()
                .next()
                .is_some_and(|next| !next.is_whitespace() && !matches!(next, '(' | ')' | '|'))
            {
                return Err(ParseError::new(end, ParseErrorKind::MissingDelimAfterQuote));
            }
            return Ok((out, end));
        }
        if ch == '\\' {
            i += 1;
            if i >= bytes.len() {
                return Err(ParseError::new(start, ParseErrorKind::UnclosedQuote));
            }
            let next_ch = input[i..].chars().next().unwrap();
            match next_ch {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
            i += next_ch.len_utf8();
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Err(ParseError::new(start, ParseErrorKind::UnclosedQuote))
}

fn is_prefix_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Returns `true` when `name` is a built-in selector modifier or predicate prefix.
pub fn is_selector_prefix(name: &str) -> bool {
    is_modifier(name)
        || matches!(
            name,
            "folder"
                | "file"
                | "symlink"
                | "hidden"
                | "empty"
                | "type"
                | "name"
                | "ext"
                | "path"
                | "child"
                | "has"
                | "content"
                | "contains"
                | "size"
                | "dm"
                | "mtime"
                | "depth"
        )
}

fn is_modifier(name: &str) -> bool {
    matches!(name, "case" | "regex")
}

fn read_atom(input: &str, start: usize) -> Result<(RawAtom, usize), ParseError> {
    let mut prefixes: Vec<(String, usize)> = Vec::new();
    let mut i = start;
    let bytes = input.as_bytes();

    // Parse zero or more `ident:` prefixes while we haven't seen a non-modifier function yet.
    loop {
        let seg_start = i;
        let mut colon_pos = None;
        let mut scan = i;
        while scan < bytes.len() {
            let ch = input[scan..].chars().next().unwrap();
            if ch.is_whitespace() || matches!(ch, '(' | ')' | '|' | '"') {
                break;
            }
            if ch == ':' {
                colon_pos = Some(scan);
                break;
            }
            scan += ch.len_utf8();
        }

        if let Some(cpos) = colon_pos {
            let ident = &input[seg_start..cpos];
            if is_prefix_ident(ident) {
                let lower = ident.to_ascii_lowercase();
                prefixes.push((lower.clone(), seg_start));
                i = cpos + 1;
                if is_modifier(&lower) {
                    // Could be followed by another modifier or a function name
                    continue;
                } else {
                    // Function name consumed; everything after `:` is the value
                    break;
                }
            }
        }
        break;
    }

    let value_offset = i;
    if i < bytes.len() && bytes[i] == b'"' {
        let (val, next_i) = read_quoted(input, i)?;
        return Ok((
            RawAtom {
                offset: start,
                prefixes,
                value: val,
                value_offset,
                value_quoted: true,
            },
            next_i,
        ));
    }

    let mut value = String::new();
    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        if ch.is_whitespace() || matches!(ch, '(' | ')' | '|') {
            break;
        }
        if ch == '"' {
            return Err(ParseError::new(i, ParseErrorKind::InvalidQuotePosition));
        }
        value.push(ch);
        i += ch.len_utf8();
    }

    Ok((
        RawAtom {
            offset: start,
            prefixes,
            value,
            value_offset,
            value_quoted: false,
        },
        i,
    ))
}

// =============================================================================
// Recursive-Descent Parser
// =============================================================================

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    node_count: usize,
    nesting_depth: usize,
    bare_terms: Vec<String>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            node_count: 0,
            nesting_depth: 0,
            bare_terms: Vec::new(),
        }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn bump_node(&mut self, offset: usize) -> Result<(), ParseError> {
        self.node_count += 1;
        if self.node_count > MAX_AST_NODES {
            return Err(ParseError::new(
                offset,
                ParseErrorKind::AstTooLarge { max: MAX_AST_NODES },
            ));
        }
        Ok(())
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and()?;
        while let Some(Token::Pipe(off)) = self.peek() {
            let pipe_off = *off;
            self.next();
            if self.peek().is_none()
                || matches!(self.peek(), Some(Token::RParen(_) | Token::Pipe(_)))
            {
                return Err(ParseError::new(pipe_off, ParseErrorKind::MissingRhsOr));
            }
            let rhs = self.parse_and()?;
            self.bump_node(pipe_off)?;
            lhs = Expr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_not()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Pipe(_) | Token::RParen(_) => break,
                _ => {
                    let off = tok.offset();
                    let rhs = self.parse_not()?;
                    self.bump_node(off)?;
                    lhs = Expr::And(Box::new(lhs), Box::new(rhs));
                }
            }
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr, ParseError> {
        if let Some(Token::Bang(off)) = self.peek() {
            let bang_off = *off;
            self.next();
            if self.peek().is_none()
                || matches!(self.peek(), Some(Token::RParen(_) | Token::Pipe(_)))
            {
                return Err(ParseError::new(
                    bang_off,
                    ParseErrorKind::MissingExprAfterNot,
                ));
            }
            let inner = self.parse_not()?;
            self.bump_node(bang_off)?;
            return Ok(Expr::Not(Box::new(inner)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let Some(tok) = self.next() else {
            return Err(ParseError::new(0, ParseErrorKind::ExpectedExprEof));
        };
        match tok {
            Token::LParen(off) => {
                self.nesting_depth += 1;
                if self.nesting_depth > MAX_NESTING_DEPTH {
                    return Err(ParseError::new(
                        off,
                        ParseErrorKind::NestingTooDeep {
                            max: MAX_NESTING_DEPTH,
                        },
                    ));
                }
                if matches!(self.peek(), Some(Token::RParen(_))) {
                    return Err(ParseError::new(off, ParseErrorKind::EmptyParens));
                }
                let inner = self.parse_expr()?;
                match self.next() {
                    Some(Token::RParen(_)) => {
                        self.nesting_depth -= 1;
                        Ok(inner)
                    }
                    _ => Err(ParseError::new(off, ParseErrorKind::UnclosedParen)),
                }
            }
            Token::RParen(off) => Err(ParseError::new(off, ParseErrorKind::ExtraRParen)),
            Token::Pipe(off) => Err(ParseError::new(off, ParseErrorKind::MissingLhsOr)),
            Token::Bang(off) => Err(ParseError::new(off, ParseErrorKind::UnexpectedBang)),
            Token::Atom(atom) => {
                let off = atom.offset;
                let pred = self.compile_atom(atom)?;
                self.bump_node(off)?;
                Ok(Expr::Pred(pred))
            }
        }
    }

    fn compile_atom(&mut self, atom: RawAtom) -> Result<Predicate, ParseError> {
        let mut case_sensitive = false;
        let mut use_regex = false;
        let mut func: Option<(String, usize)> = None;

        for (p, off) in &atom.prefixes {
            match p.as_str() {
                "case" => case_sensitive = true,
                "regex" => use_regex = true,
                _ => {
                    func = Some((p.clone(), *off));
                }
            }
        }

        let Some((fn_name, fn_off)) = func else {
            // Bare term
            if atom.value.is_empty() && !atom.value_quoted {
                return Err(ParseError::new(
                    atom.value_offset,
                    ParseErrorKind::MissingTermAfterModifier,
                ));
            }
            if !use_regex && !has_wildcards(&atom.value) {
                self.bare_terms.push(atom.value.to_lowercase());
            }
            let matcher = compile_text_matcher(
                &atom.value,
                case_sensitive,
                use_regex,
                false,
                atom.value_offset,
            )?;
            return Ok(Predicate::Name {
                matcher,
                is_bare: true,
            });
        };

        match fn_name.as_str() {
            "folder" => {
                reject_value_and_regex(&atom, use_regex, "folder:")?;
                Ok(Predicate::Kind(FileKind::Dir))
            }
            "file" => {
                reject_value_and_regex(&atom, use_regex, "file:")?;
                Ok(Predicate::Kind(FileKind::RegularFile))
            }
            "symlink" => {
                reject_value_and_regex(&atom, use_regex, "symlink:")?;
                Ok(Predicate::Kind(FileKind::Symlink))
            }
            "hidden" => {
                reject_value_and_regex(&atom, use_regex, "hidden:")?;
                Ok(Predicate::Hidden)
            }
            "empty" => {
                reject_value_and_regex(&atom, use_regex, "empty:")?;
                Ok(Predicate::Empty)
            }
            "type" => {
                if use_regex {
                    return Err(ParseError::new(
                        fn_off,
                        ParseErrorKind::UnsupportedRegex {
                            name: "type:".to_string(),
                        },
                    ));
                }
                require_value(&atom, "type:")?;
                let kind = match atom.value.to_ascii_lowercase().as_str() {
                    "dir" | "folder" => FileKind::Dir,
                    "file" => FileKind::RegularFile,
                    "symlink" | "link" => FileKind::Symlink,
                    "fifo" => FileKind::Fifo,
                    "socket" => FileKind::Socket,
                    "char" | "chardevice" => FileKind::CharDevice,
                    "block" | "blockdevice" => FileKind::BlockDevice,
                    other => {
                        return Err(ParseError::new(
                            atom.value_offset,
                            ParseErrorKind::UnknownFileType {
                                value: other.to_string(),
                            },
                        ))
                    }
                };
                Ok(Predicate::Kind(kind))
            }
            "name" => {
                require_value(&atom, "name:")?;
                let matcher = compile_text_matcher(
                    &atom.value,
                    case_sensitive,
                    use_regex,
                    false,
                    atom.value_offset,
                )?;
                Ok(Predicate::Name {
                    matcher,
                    is_bare: false,
                })
            }
            "ext" => {
                if use_regex {
                    return Err(ParseError::new(
                        fn_off,
                        ParseErrorKind::UnsupportedRegex {
                            name: "ext:".to_string(),
                        },
                    ));
                }
                require_value(&atom, "ext:")?;
                let mut exts = HashSet::new();
                for part in atom.value.split([';', ',']) {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        return Err(ParseError::new(
                            atom.value_offset,
                            ParseErrorKind::EmptyExtItem,
                        ));
                    }
                    let clean = trimmed.strip_prefix('.').unwrap_or(trimmed);
                    if clean.is_empty() {
                        return Err(ParseError::new(
                            atom.value_offset,
                            ParseErrorKind::InvalidExt,
                        ));
                    }
                    if case_sensitive {
                        exts.insert(clean.to_string());
                    } else {
                        exts.insert(clean.to_lowercase());
                    }
                }
                Ok(Predicate::Ext {
                    exts,
                    case_sensitive,
                })
            }
            "path" => {
                require_value(&atom, "path:")?;
                let pattern = if use_regex {
                    atom.value
                } else {
                    normalize_slashes(&atom.value)
                };
                let match_absolute =
                    pattern.starts_with('/') || (use_regex && pattern.starts_with("^/"));
                let matcher = compile_text_matcher(
                    &pattern,
                    case_sensitive,
                    use_regex,
                    true, // literal_separator = true: * doesn't cross /, ** crosses /
                    atom.value_offset,
                )?;
                Ok(Predicate::Path {
                    matcher,
                    match_absolute,
                })
            }
            "child" | "has" => {
                require_value(&atom, &format!("{fn_name}:"))?;
                let matcher = if use_regex {
                    ChildMatcher::Regex(compile_regex(
                        &atom.value,
                        case_sensitive,
                        atom.value_offset,
                    )?)
                } else if has_wildcards(&atom.value) {
                    ChildMatcher::Glob(compile_glob(
                        &atom.value,
                        case_sensitive,
                        false,
                        atom.value_offset,
                    )?)
                } else {
                    ChildMatcher::Exact {
                        target_lower: atom.value.to_lowercase(),
                        target: atom.value,
                        case_sensitive,
                    }
                };
                Ok(Predicate::Child(matcher))
            }
            "content" | "contains" => {
                require_value(&atom, &format!("{fn_name}:"))?;
                let matcher = if use_regex {
                    ContentMatcher::Regex(compile_regex(
                        &atom.value,
                        case_sensitive,
                        atom.value_offset,
                    )?)
                } else if has_wildcards(&atom.value) {
                    ContentMatcher::LineGlob(compile_glob(
                        &atom.value,
                        case_sensitive,
                        false,
                        atom.value_offset,
                    )?)
                } else {
                    let needle = if case_sensitive {
                        atom.value
                    } else {
                        atom.value.to_lowercase()
                    };
                    ContentMatcher::Substring {
                        needle,
                        case_sensitive,
                    }
                };
                Ok(Predicate::Content(matcher))
            }
            "size" => {
                if use_regex {
                    return Err(ParseError::new(
                        fn_off,
                        ParseErrorKind::UnsupportedRegex {
                            name: "size:".to_string(),
                        },
                    ));
                }
                require_value(&atom, "size:")?;
                let cmp = parse_size_cmp(&atom.value, atom.value_offset)?;
                Ok(Predicate::Size(cmp))
            }
            "dm" | "mtime" => {
                let label = format!("{fn_name}:");
                if use_regex {
                    return Err(ParseError::new(
                        fn_off,
                        ParseErrorKind::UnsupportedRegex { name: label },
                    ));
                }
                require_value(&atom, &label)?;
                let spec = parse_time_spec(&atom.value, atom.value_offset)?;
                Ok(Predicate::Mtime(spec))
            }
            "depth" => {
                if use_regex {
                    return Err(ParseError::new(
                        fn_off,
                        ParseErrorKind::UnsupportedRegex {
                            name: "depth:".to_string(),
                        },
                    ));
                }
                require_value(&atom, "depth:")?;
                let cmp = parse_depth_cmp(&atom.value, atom.value_offset)?;
                Ok(Predicate::Depth(cmp))
            }
            unknown => Err(ParseError::new(
                fn_off,
                ParseErrorKind::UnknownFunction {
                    name: unknown.to_string(),
                },
            )),
        }
    }
}

fn reject_value_and_regex(atom: &RawAtom, use_regex: bool, name: &str) -> Result<(), ParseError> {
    if use_regex {
        return Err(ParseError::new(
            atom.offset,
            ParseErrorKind::UnsupportedRegex {
                name: name.to_string(),
            },
        ));
    }
    if !atom.value.is_empty() || atom.value_quoted {
        return Err(ParseError::new(
            atom.value_offset,
            ParseErrorKind::NoArgAllowed {
                name: name.to_string(),
            },
        ));
    }
    Ok(())
}

fn require_value(atom: &RawAtom, name: &str) -> Result<(), ParseError> {
    if atom.value.is_empty() {
        return Err(ParseError::new(
            atom.value_offset,
            ParseErrorKind::MissingArg {
                name: name.to_string(),
            },
        ));
    }
    Ok(())
}

fn has_wildcards(s: &str) -> bool {
    s.contains('*') || s.contains('?')
}

fn compile_regex(pat: &str, case_sensitive: bool, offset: usize) -> Result<Regex, ParseError> {
    RegexBuilder::new(pat)
        .case_insensitive(!case_sensitive)
        .size_limit(REGEX_SIZE_LIMIT)
        .build()
        .map_err(|e| ParseError::new(offset, ParseErrorKind::InvalidRegex { err: e.to_string() }))
}

fn compile_glob(
    pat: &str,
    case_sensitive: bool,
    literal_separator: bool,
    offset: usize,
) -> Result<GlobMatcher, ParseError> {
    GlobBuilder::new(pat)
        .case_insensitive(!case_sensitive)
        .literal_separator(literal_separator)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| ParseError::new(offset, ParseErrorKind::InvalidGlob { err: e.to_string() }))
}

fn compile_text_matcher(
    pat: &str,
    case_sensitive: bool,
    use_regex: bool,
    literal_separator: bool,
    offset: usize,
) -> Result<TextMatcher, ParseError> {
    if use_regex {
        Ok(TextMatcher::Regex(compile_regex(
            pat,
            case_sensitive,
            offset,
        )?))
    } else if has_wildcards(pat) {
        Ok(TextMatcher::Glob(compile_glob(
            pat,
            case_sensitive,
            literal_separator,
            offset,
        )?))
    } else {
        let needle = if case_sensitive {
            pat.to_string()
        } else {
            pat.to_lowercase()
        };
        Ok(TextMatcher::Substring {
            needle,
            case_sensitive,
        })
    }
}

/// Parse a human-readable byte size like `"256K"`, `"2M"`, `"100mb"`, `"64g"`, `"512b"`, `"1024"`.
/// Uses 1024-based binary units and checked `u64` arithmetic.
pub fn parse_byte_size(s: &str) -> Result<u64, ByteSizeError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ByteSizeError::Empty);
    }
    let split_idx = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let num_part = &trimmed[..split_idx];
    let unit_part = trimmed[split_idx..].trim().to_ascii_lowercase();

    if num_part.is_empty() {
        return Err(ByteSizeError::InvalidNumber {
            value: s.to_string(),
        });
    }
    let base: u64 = num_part.parse().map_err(|_| ByteSizeError::Overflow {
        value: s.to_string(),
    })?;

    let mult: u64 = match unit_part.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024u64 * 1024,
        "g" | "gb" | "gib" => 1024u64 * 1024 * 1024,
        "t" | "tb" | "tib" => 1024u64 * 1024 * 1024 * 1024,
        _ => return Err(ByteSizeError::UnknownUnit { unit: unit_part }),
    };

    base.checked_mul(mult)
        .ok_or_else(|| ByteSizeError::U64Overflow {
            value: s.to_string(),
        })
}

fn parse_size_cmp(expr: &str, offset: usize) -> Result<NumCmp<u64>, ParseError> {
    if let Some((lo_s, hi_s)) = expr.split_once("..") {
        if lo_s.is_empty() && hi_s.is_empty() {
            return Err(ParseError::new(offset, ParseErrorKind::EmptySizeRange));
        }
        let lo = if lo_s.is_empty() {
            None
        } else {
            Some(parse_byte_size(lo_s).map_err(|e| ParseError::new(offset, e.into()))?)
        };
        let hi = if hi_s.is_empty() {
            None
        } else {
            Some(parse_byte_size(hi_s).map_err(|e| ParseError::new(offset, e.into()))?)
        };
        if let (Some(a), Some(b)) = (lo, hi) {
            if a > b {
                return Err(ParseError::new(offset, ParseErrorKind::InvertedSizeRange));
            }
        }
        return Ok(NumCmp::Range(lo, hi));
    }

    if let Some(rest) = expr.strip_prefix(">=") {
        let v = parse_byte_size(rest).map_err(|e| ParseError::new(offset, e.into()))?;
        Ok(NumCmp::Ge(v))
    } else if let Some(rest) = expr.strip_prefix("<=") {
        let v = parse_byte_size(rest).map_err(|e| ParseError::new(offset, e.into()))?;
        Ok(NumCmp::Le(v))
    } else if let Some(rest) = expr.strip_prefix('>') {
        let v = parse_byte_size(rest).map_err(|e| ParseError::new(offset, e.into()))?;
        Ok(NumCmp::Gt(v))
    } else if let Some(rest) = expr.strip_prefix('<') {
        let v = parse_byte_size(rest).map_err(|e| ParseError::new(offset, e.into()))?;
        Ok(NumCmp::Lt(v))
    } else if let Some(rest) = expr.strip_prefix('=') {
        let v = parse_byte_size(rest).map_err(|e| ParseError::new(offset, e.into()))?;
        Ok(NumCmp::Eq(v))
    } else {
        let v = parse_byte_size(expr).map_err(|e| ParseError::new(offset, e.into()))?;
        Ok(NumCmp::Eq(v))
    }
}

fn parse_depth_cmp(expr: &str, offset: usize) -> Result<NumCmp<usize>, ParseError> {
    let parse_u = |s: &str| -> Result<usize, ParseError> {
        s.trim().parse::<usize>().map_err(|_| {
            ParseError::new(
                offset,
                ParseErrorKind::InvalidDepth {
                    value: s.to_string(),
                },
            )
        })
    };

    if let Some((lo_s, hi_s)) = expr.split_once("..") {
        if lo_s.is_empty() && hi_s.is_empty() {
            return Err(ParseError::new(offset, ParseErrorKind::EmptyDepthRange));
        }
        let lo = if lo_s.is_empty() {
            None
        } else {
            Some(parse_u(lo_s)?)
        };
        let hi = if hi_s.is_empty() {
            None
        } else {
            Some(parse_u(hi_s)?)
        };
        if let (Some(a), Some(b)) = (lo, hi) {
            if a > b {
                return Err(ParseError::new(offset, ParseErrorKind::InvertedDepthRange));
            }
        }
        return Ok(NumCmp::Range(lo, hi));
    }

    if let Some(rest) = expr.strip_prefix(">=") {
        Ok(NumCmp::Ge(parse_u(rest)?))
    } else if let Some(rest) = expr.strip_prefix("<=") {
        Ok(NumCmp::Le(parse_u(rest)?))
    } else if let Some(rest) = expr.strip_prefix('>') {
        Ok(NumCmp::Gt(parse_u(rest)?))
    } else if let Some(rest) = expr.strip_prefix('<') {
        Ok(NumCmp::Lt(parse_u(rest)?))
    } else if let Some(rest) = expr.strip_prefix('=') {
        Ok(NumCmp::Eq(parse_u(rest)?))
    } else {
        Ok(NumCmp::Eq(parse_u(expr)?))
    }
}

fn parse_relative_duration(s: &str, offset: usize) -> Result<Duration, ParseError> {
    let trimmed = s.trim();
    let split_idx = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let num_part = &trimmed[..split_idx];
    let unit_part = trimmed[split_idx..].trim().to_ascii_lowercase();

    if num_part.is_empty() || unit_part.is_empty() {
        return Err(ParseError::new(
            offset,
            ParseErrorKind::InvalidTimeExpr {
                value: s.to_string(),
            },
        ));
    }
    let val: i64 = num_part.parse().map_err(|_| {
        ParseError::new(
            offset,
            ParseErrorKind::TimeOverflow {
                value: s.to_string(),
            },
        )
    })?;

    let secs_per_unit: i64 = match unit_part.as_str() {
        "s" => 1,
        "m" => 60,
        "h" => 3600,
        "d" => 86_400,
        "w" => 7 * 86_400,
        _ => {
            return Err(ParseError::new(
                offset,
                ParseErrorKind::UnknownTimeUnit { unit: unit_part },
            ))
        }
    };

    let total_secs = val.checked_mul(secs_per_unit).ok_or_else(|| {
        ParseError::new(
            offset,
            ParseErrorKind::TimeOverflow {
                value: s.to_string(),
            },
        )
    })?;

    Duration::try_seconds(total_secs).ok_or_else(|| {
        ParseError::new(
            offset,
            ParseErrorKind::TimeOutOfRange {
                value: s.to_string(),
            },
        )
    })
}

fn parse_time_spec(expr: &str, offset: usize) -> Result<TimeSpec, ParseError> {
    let lower = expr.trim().to_ascii_lowercase();
    match lower.as_str() {
        "today" => return Ok(TimeSpec::Today),
        "yesterday" => return Ok(TimeSpec::Yesterday),
        "thisweek" => return Ok(TimeSpec::ThisWeek),
        _ => {}
    }

    if let Some(rest) = lower.strip_prefix(">=") {
        Ok(TimeSpec::OlderOrEqual(parse_relative_duration(
            rest, offset,
        )?))
    } else if let Some(rest) = lower.strip_prefix('>') {
        Ok(TimeSpec::OlderThan(parse_relative_duration(rest, offset)?))
    } else if let Some(rest) = lower.strip_prefix("<=") {
        Ok(TimeSpec::Within(parse_relative_duration(rest, offset)?))
    } else if let Some(rest) = lower.strip_prefix('<') {
        Ok(TimeSpec::Within(parse_relative_duration(rest, offset)?))
    } else {
        Ok(TimeSpec::Within(parse_relative_duration(&lower, offset)?))
    }
}
