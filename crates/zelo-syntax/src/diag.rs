use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: u32,
    pub col: u32,
}

impl Span {
    pub fn new(start: usize, end: usize, line: u32, col: u32) -> Self {
        Self { start, end, line, col }
    }

    pub fn merge(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
            line: self.line.min(other.line),
            col: if self.line <= other.line { self.col } else { other.col },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixEdit {
    pub start: usize,
    pub end: usize,
    pub replacement: String,
    pub title: String,
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub code: String,
    pub severity: Severity,
    pub message: String,
    pub span: Span,
    pub hint: Option<String>,
    pub counterexample: Option<String>,
    pub fix: Option<FixEdit>,
}

impl Diagnostic {
    pub fn error(code: impl Into<String>, message: impl Into<String>, span: Span) -> Self {
        Self {
            code: code.into(),
            severity: Severity::Error,
            message: message.into(),
            span,
            hint: None,
            counterexample: None,
            fix: None,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn with_counterexample(mut self, cex: impl Into<String>) -> Self {
        self.counterexample = Some(cex.into());
        self
    }

    pub fn with_fix(mut self, fix: FixEdit) -> Self {
        self.fix = Some(fix);
        self
    }

    pub fn to_json(&self) -> String {
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        };
        let hint_json = match &self.hint {
            Some(h) => format!("\"{}\"", escape_json(h)),
            None => "null".to_string(),
        };
        let cex_json = match &self.counterexample {
            Some(c) => format!("\"{}\"", escape_json(c)),
            None => "null".to_string(),
        };
        let fix_json = match &self.fix {
            Some(fx) => format!(
                "{{\"start\":{},\"end\":{},\"replacement\":\"{}\",\"title\":\"{}\"}}",
                fx.start,
                fx.end,
                escape_json(&fx.replacement),
                escape_json(&fx.title)
            ),
            None => "null".to_string(),
        };
        format!(
            "{{\"code\":\"{}\",\"severity\":\"{}\",\"message\":\"{}\",\"line\":{},\"col\":{},\"start\":{},\"end\":{},\"hint\":{},\"counterexample\":{},\"fix\":{}}}",
            escape_json(&self.code),
            sev,
            escape_json(&self.message),
            self.span.line,
            self.span.col,
            self.span.start,
            self.span.end,
            hint_json,
            cex_json,
            fix_json
        )
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        };
        write!(
            f,
            "{}[{}] at {}:{}: {}",
            sev, self.code, self.span.line, self.span.col, self.message
        )?;
        if let Some(c) = &self.counterexample {
            write!(f, "\n  counterexample: {}", c)?;
        }
        if let Some(h) = &self.hint {
            write!(f, "\n  hint: {}", h)?;
        }
        if let Some(fx) = &self.fix {
            write!(f, "\n  fix: {} (run `zelo fix`)", fx.title)?;
        }
        Ok(())
    }
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
