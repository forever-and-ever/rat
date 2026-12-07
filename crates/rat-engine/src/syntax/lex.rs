use super::{At, Code, Diagnostic, Diagnostics, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Punct {
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    LeftBrace,
    RightBrace,
    Comma,
    Colon,
    Range,
    Tilde,
    Assign,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Bang,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    And,
    Or,
    Bar,
}

impl Punct {
    const TABLE: &'static [(&'static str, Self)] = &[
        ("..=", Self::Range),
        ("=>", Self::Arrow),
        ("<=", Self::LessEqual),
        (">=", Self::GreaterEqual),
        ("==", Self::Equal),
        ("!=", Self::NotEqual),
        ("&&", Self::And),
        ("||", Self::Or),
        ("(", Self::LeftParen),
        (")", Self::RightParen),
        ("[", Self::LeftBracket),
        ("]", Self::RightBracket),
        ("{", Self::LeftBrace),
        ("}", Self::RightBrace),
        (",", Self::Comma),
        (":", Self::Colon),
        ("~", Self::Tilde),
        ("=", Self::Assign),
        ("+", Self::Plus),
        ("-", Self::Minus),
        ("*", Self::Star),
        ("/", Self::Slash),
        ("^", Self::Caret),
        ("!", Self::Bang),
        ("<", Self::Less),
        (">", Self::Greater),
        ("|", Self::Bar),
    ];

    pub(super) fn text(self) -> &'static str {
        Self::TABLE
            .iter()
            .find(|(_, kind)| *kind == self)
            .map_or("", |(text, _)| text)
    }
}

#[derive(Clone, Debug)]
pub(super) enum Token<'a> {
    Name(&'a str),
    Family(&'a str),
    Number(&'a str),
    String(String),
    Punct(Punct),
    End,
}

pub(super) const RESERVED: &[&str] = &[
    "question",
    "unit",
    "plate",
    "rows",
    "column",
    "target",
    "omit",
    "gloss",
    "because",
    "source",
    "by",
    "data",
    "reference",
    "judgment",
    "owner",
    "agent",
    "from",
    "if",
    "else",
    "match",
    "true",
    "false",
    "centred",
    "set",
    "prior",
    "observe",
];

pub(super) fn valid_name(name: &str) -> bool {
    name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        && !RESERVED.contains(&name)
}

pub(super) fn lex(source: &str) -> (Vec<At<Token<'_>>>, Diagnostics) {
    let mut rest = source;
    let mut position = Span::default();
    let mut tokens = Vec::new();
    let mut diagnostics = Vec::new();
    while let Some(first) = rest.chars().next() {
        let mut span = position;
        let (len, result) = if first.is_whitespace() {
            (first.len_utf8(), Ok(None))
        } else if first == '"' {
            let (len, result) = string(rest);
            (len, result.map(|text| Some(Token::String(text))))
        } else if first.is_ascii_digit() {
            let (len, valid) = number(rest.as_bytes());
            (
                len,
                if valid {
                    Ok(Some(Token::Number(&rest[..len])))
                } else {
                    Err("invalid exponent")
                },
            )
        } else if first.is_ascii_lowercase() {
            let len = count(rest.as_bytes(), |b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'
            });
            (len, Ok(Some(Token::Name(&rest[..len]))))
        } else if first.is_ascii_uppercase() {
            let len = count(rest.as_bytes(), |b| b.is_ascii_alphanumeric());
            (len, Ok(Some(Token::Family(&rest[..len]))))
        } else if let Some(&(text, kind)) =
            Punct::TABLE.iter().find(|(text, _)| rest.starts_with(text))
        {
            (text.len(), Ok(Some(Token::Punct(kind))))
        } else {
            (first.len_utf8(), Err("invalid token"))
        };
        span.end = position.start + len;
        match result {
            Ok(Some(value)) => tokens.push(At::new(span, value)),
            Ok(None) => {}
            Err(text) => diagnostics.push(Diagnostic::new(span, Code::Token, text)),
        }
        for c in rest[..len].chars() {
            if c == '\n' {
                position.line += 1;
                position.column = 1;
            } else {
                position.column += 1;
            }
        }
        position.start = span.end;
        position.end = span.end;
        rest = &rest[len..];
    }
    tokens.push(At::new(position, Token::End));
    (tokens, diagnostics)
}

fn count(bytes: &[u8], predicate: impl Fn(u8) -> bool) -> usize {
    bytes.iter().copied().take_while(|b| predicate(*b)).count()
}

fn number(bytes: &[u8]) -> (usize, bool) {
    let digits = |b: u8| b.is_ascii_digit() || b == b'_';
    let mut len = count(bytes, digits);
    if bytes.get(len) == Some(&b'.') && bytes.get(len + 1).is_some_and(u8::is_ascii_digit) {
        len += 1 + count(&bytes[len + 1..], digits);
    }
    if matches!(bytes.get(len), Some(b'e' | b'E')) {
        len += 1;
        if matches!(bytes.get(len), Some(b'+' | b'-')) {
            len += 1;
        }
        let exponent = count(&bytes[len..], |b| b.is_ascii_digit());
        return (len + exponent, exponent != 0);
    }
    (len, true)
}

fn string(rest: &str) -> (usize, Result<String, &'static str>) {
    let mut value = String::new();
    let mut escaped = false;
    let mut valid = true;
    for (offset, c) in rest.char_indices().skip(1) {
        if matches!(c, '\n' | '\r') {
            return (offset, Err("string must fit on one line"));
        }
        if escaped {
            valid &= matches!(c, '"' | '\\');
            value.push(c);
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            return (
                offset + 1,
                if valid {
                    Ok(value)
                } else {
                    Err("invalid string escape")
                },
            );
        } else {
            value.push(c);
        }
    }
    (rest.len(), Err("unterminated string"))
}
