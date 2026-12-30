use crate::diag::{Diagnostic, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Fn,
    Let,
    Var,
    Const,
    Struct,
    Enum,
    Trait,
    Effect,
    Perform,
    Handle,
    Impl,
    Match,
    Table,
    Shared,
    If,
    Else,
    While,
    For,
    In,
    Par,
    Gpu,
    Reduce,
    Use,
    Return,
    Become,
    Assert,
    Break,
    Continue,
    True,
    False,
    Mut,
    Take,
    Ref,
    Of,
    With,
    Requires,
    Ensures,
    As,
    Pub,

    // Literals & Identifiers
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    FStr(String),

    // Punctuation & Operators
    At,         // @
    Question,   // ?
    LParen,     // (
    RParen,     // )
    LBrace,     // {
    RBrace,     // }
    LBracket,   // [
    RBracket,   // ]
    Comma,      // ,
    Colon,      // :
    ColonColon, // ::
    Semi,       // ;
    Dot,        // .
    DotDot,     // ..
    DotDotEq,   // ..=
    Arrow,      // ->
    FatArrow,   // =>
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    PlusEq,     // +=
    MinusEq,    // -=
    StarEq,     // *=
    SlashEq,    // /=
    Eq,         // =
    EqEq,       // ==
    Bang,       // !
    BangEq,     // !=
    Lt,         // <
    Le,         // <=
    Gt,         // >
    Ge,         // >=
    Amp,        // &
    AmpAmp,     // &&
    Pipe,       // |
    PipePipe,   // ||
    Caret,      // ^
    Tilde,      // ~
    Shl,        // <<
    Shr,        // >>

    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, Vec<Diagnostic>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut col = 1u32;
    let mut tokens = Vec::with_capacity(src.len() / 4 + 16);
    let mut errors = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];

        // Whitespace
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }

        // Line comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            col += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }

        // Nested block comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            let start_line = line;
            let start_col = col;
            i += 2;
            col += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                    col += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                    col += 2;
                } else if bytes[i] == b'\n' {
                    i += 1;
                    line += 1;
                    col = 1;
                } else {
                    i += 1;
                    col += 1;
                }
            }
            if depth > 0 {
                errors.push(Diagnostic::error(
                    "E0001",
                    "unterminated block comment",
                    Span::new(start, i, start_line, start_col),
                ));
            }
            continue;
        }

        let start = i;
        let start_line = line;
        let start_col = col;

        // F-string interpolation literal: `f"hello {name}, x = {a + b}"`
        if b == b'f' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            i += 2;
            col += 2;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'"' {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                if c == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    col += 1;
                    let esc = bytes[i];
                    match esc {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'0' => s.push('\0'),
                        b'{' => s.push_str("{{"),
                        b'}' => s.push_str("}}"),
                        other => s.push(other as char),
                    }
                    i += 1;
                    col += 1;
                } else if c == b'\n' {
                    s.push('\n');
                    i += 1;
                    line += 1;
                    col = 1;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    let len = ch.len_utf8();
                    i += len;
                    col += 1;
                }
            }
            if !closed {
                errors.push(Diagnostic::error(
                    "E0002",
                    "unterminated interpolated string literal",
                    Span::new(start, i, start_line, start_col),
                ));
            } else {
                tokens.push(Token {
                    kind: TokenKind::FStr(s),
                    span: Span::new(start, i, start_line, start_col),
                });
            }
            continue;
        }

        // String literal
        if b == b'"' {
            i += 1;
            col += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'"' {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                if c == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    col += 1;
                    let esc = bytes[i];
                    match esc {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'0' => s.push('\0'),
                        other => s.push(other as char),
                    }
                    i += 1;
                    col += 1;
                } else if c == b'\n' {
                    s.push('\n');
                    i += 1;
                    line += 1;
                    col = 1;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    let len = ch.len_utf8();
                    i += len;
                    col += 1;
                }
            }
            if !closed {
                errors.push(Diagnostic::error(
                    "E0002",
                    "unterminated string literal",
                    Span::new(start, i, start_line, start_col),
                ));
            } else {
                tokens.push(Token {
                    kind: TokenKind::Str(s),
                    span: Span::new(start, i, start_line, start_col),
                });
            }
            continue;
        }

        // Number literal
        if b.is_ascii_digit() {
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                col += 2;
                let mut val: u64 = 0;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    if bytes[i] != b'_' {
                        let d = match bytes[i] {
                            b'0'..=b'9' => (bytes[i] - b'0') as u64,
                            b'a'..=b'f' => (bytes[i] - b'a' + 10) as u64,
                            b'A'..=b'F' => (bytes[i] - b'A' + 10) as u64,
                            _ => 0,
                        };
                        val = val.wrapping_mul(16).wrapping_add(d);
                    }
                    i += 1;
                    col += 1;
                }
                tokens.push(Token {
                    kind: TokenKind::Int(val as i64),
                    span: Span::new(start, i, start_line, start_col),
                });
                continue;
            }

            let mut is_float = false;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                col += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                col += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                    col += 1;
                }
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
            }
            let raw: String = src[start..i].chars().filter(|&c| c != '_').collect();
            let span = Span::new(start, i, start_line, start_col);
            if is_float {
                match raw.parse::<f64>() {
                    Ok(v) => tokens.push(Token { kind: TokenKind::Float(v), span }),
                    Err(_) => errors.push(Diagnostic::error("E0003", format!("invalid float literal `{}`", raw), span)),
                }
            } else {
                match raw.parse::<i64>() {
                    Ok(v) => tokens.push(Token { kind: TokenKind::Int(v), span }),
                    Err(_) => match raw.parse::<u64>() {
                        Ok(u) => tokens.push(Token { kind: TokenKind::Int(u as i64), span }),
                        Err(_) => errors.push(Diagnostic::error("E0004", format!("invalid integer literal `{}`", raw), span)),
                    },
                }
            }
            continue;
        }

        // Identifier / Keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let word = &src[start..i];
            let kind = match word {
                "fn" => TokenKind::Fn,
                "let" => TokenKind::Let,
                "var" => TokenKind::Var,
                "const" => TokenKind::Const,
                "struct" => TokenKind::Struct,
                "enum" => TokenKind::Enum,
                "trait" => TokenKind::Trait,
                "effect" => TokenKind::Effect,
                "perform" => TokenKind::Perform,
                "handle" => TokenKind::Handle,
                "impl" => TokenKind::Impl,
                "match" => TokenKind::Match,
                "table" => TokenKind::Table,
                "shared" => TokenKind::Shared,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "while" => TokenKind::While,
                "for" => TokenKind::For,
                "in" => TokenKind::In,
                "par" => TokenKind::Par,
                "gpu" => TokenKind::Gpu,
                "reduce" => TokenKind::Reduce,
                "use" => TokenKind::Use,
                "return" => TokenKind::Return,
                "become" => TokenKind::Become,
                "assert" => TokenKind::Assert,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "true" => TokenKind::True,
                "false" => TokenKind::False,
                "mut" => TokenKind::Mut,
                "take" => TokenKind::Take,
                "ref" => TokenKind::Ref,
                "of" => TokenKind::Of,
                "with" => TokenKind::With,
                "requires" => TokenKind::Requires,
                "ensures" => TokenKind::Ensures,
                "as" => TokenKind::As,
                "pub" => TokenKind::Pub,
                _ => TokenKind::Ident(word.to_string()),
            };
            tokens.push(Token {
                kind,
                span: Span::new(start, i, start_line, start_col),
            });
            continue;
        }

        // Operators & delimiters
        let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
        let next2 = if i + 2 < bytes.len() { bytes[i + 2] } else { 0 };
        let (kind, adv) = match (b, next, next2) {
            (b'.', b'.', b'=') => (TokenKind::DotDotEq, 3),
            (b'.', b'.', _) => (TokenKind::DotDot, 2),
            (b':', b':', _) => (TokenKind::ColonColon, 2),
            (b'-', b'>', _) => (TokenKind::Arrow, 2),
            (b'=', b'>', _) => (TokenKind::FatArrow, 2),
            (b'+', b'=', _) => (TokenKind::PlusEq, 2),
            (b'-', b'=', _) => (TokenKind::MinusEq, 2),
            (b'*', b'=', _) => (TokenKind::StarEq, 2),
            (b'/', b'=', _) => (TokenKind::SlashEq, 2),
            (b'=', b'=', _) => (TokenKind::EqEq, 2),
            (b'!', b'=', _) => (TokenKind::BangEq, 2),
            (b'<', b'=', _) => (TokenKind::Le, 2),
            (b'>', b'=', _) => (TokenKind::Ge, 2),
            (b'<', b'<', _) => (TokenKind::Shl, 2),
            (b'>', b'>', _) => (TokenKind::Shr, 2),
            (b'&', b'&', _) => (TokenKind::AmpAmp, 2),
            (b'|', b'|', _) => (TokenKind::PipePipe, 2),
            (b'@', _, _) => (TokenKind::At, 1),
            (b'?', _, _) => (TokenKind::Question, 1),
            (b'(', _, _) => (TokenKind::LParen, 1),
            (b')', _, _) => (TokenKind::RParen, 1),
            (b'{', _, _) => (TokenKind::LBrace, 1),
            (b'}', _, _) => (TokenKind::RBrace, 1),
            (b'[', _, _) => (TokenKind::LBracket, 1),
            (b']', _, _) => (TokenKind::RBracket, 1),
            (b',', _, _) => (TokenKind::Comma, 1),
            (b':', _, _) => (TokenKind::Colon, 1),
            (b';', _, _) => (TokenKind::Semi, 1),
            (b'.', _, _) => (TokenKind::Dot, 1),
            (b'+', _, _) => (TokenKind::Plus, 1),
            (b'-', _, _) => (TokenKind::Minus, 1),
            (b'*', _, _) => (TokenKind::Star, 1),
            (b'/', _, _) => (TokenKind::Slash, 1),
            (b'%', _, _) => (TokenKind::Percent, 1),
            (b'=', _, _) => (TokenKind::Eq, 1),
            (b'!', _, _) => (TokenKind::Bang, 1),
            (b'<', _, _) => (TokenKind::Lt, 1),
            (b'>', _, _) => (TokenKind::Gt, 1),
            (b'&', _, _) => (TokenKind::Amp, 1),
            (b'|', _, _) => (TokenKind::Pipe, 1),
            (b'^', _, _) => (TokenKind::Caret, 1),
            (b'~', _, _) => (TokenKind::Tilde, 1),
            _ => {
                errors.push(Diagnostic::error(
                    "E0005",
                    format!("unexpected character `{}`", b as char),
                    Span::new(start, i + 1, start_line, start_col),
                ));
                i += 1;
                col += 1;
                continue;
            }
        };
        i += adv;
        col += adv as u32;
        tokens.push(Token {
            kind,
            span: Span::new(start, i, start_line, start_col),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(i, i, line, col),
    });

    if errors.is_empty() {
        Ok(tokens)
    } else {
        Err(errors)
    }
}
