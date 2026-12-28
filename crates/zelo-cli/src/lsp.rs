use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};

use zelo_syntax::diag::escape_json;
use zelo_syntax::{lower_and_monomorphize, parse_program, Diagnostic, STD_MODULES};
use zelo_verify::verify_program;

/// Zero-dependency LSP 3.17 JSON-RPC 2.0 Language Server for Zelo (`zelo lsp`).
///
/// Capabilities:
/// - Real-time diagnostics (syntax, monomorphization, Octagon/DBM OOB/div0, capabilities, ownership)
/// - `textDocument/hover` showing function signatures, `table` SoA layouts, and Octagon DBM proof witnesses
/// - `textDocument/completion` for keywords (`table`, `par for`, `gpu for`, `gpu reduce`, `@specialize`, `become`),
///   embedded `std.*` modules/functions, and document symbols
/// - `textDocument/documentSymbol` for functions, structs, tables, and constants
/// - `textDocument/inlayHint` annotating statically proved array/table bounds (`✓ DBM proved`)
pub fn run_lsp_stdio() -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut server = LspServer::new();

    loop {
        let Some(msg) = read_lsp_message(&mut reader) else {
            break;
        };
        let responses = server.handle_message(&msg);
        for resp in responses {
            if write_lsp_message(&mut writer, &resp).is_err() {
                return 0;
            }
        }
        if server.should_exit {
            break;
        }
    }
    0
}

pub struct LspServer {
    docs: HashMap<String, String>,
    pub should_exit: bool,
}

impl Default for LspServer {
    fn default() -> Self {
        Self::new()
    }
}

impl LspServer {
    pub fn new() -> Self {
        Self {
            docs: HashMap::new(),
            should_exit: false,
        }
    }

    pub fn handle_message(&mut self, msg: &str) -> Vec<String> {
        let method = json_get_str(msg, "method").unwrap_or_default();
        let id = json_get_raw(msg, "id");

        match method.as_str() {
            "initialize" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"capabilities\":{{\"textDocumentSync\":1,\"hoverProvider\":true,\"documentSymbolProvider\":true,\"inlayHintProvider\":true,\"completionProvider\":{{\"triggerCharacters\":[\".\",\":\"]}}}},\"serverInfo\":{{\"name\":\"zelo-lsp\",\"version\":\"0.1.0\"}}}}}}",
                    id_str
                )]
            }
            "initialized" => Vec::new(),
            "shutdown" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                vec![format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}", id_str)]
            }
            "exit" => {
                self.should_exit = true;
                Vec::new()
            }
            "textDocument/didOpen" => {
                if let (Some(uri), Some(text)) = (json_get_str(msg, "uri"), json_get_str(msg, "text")) {
                    self.docs.insert(uri.clone(), text.clone());
                    return vec![publish_diagnostics(&uri, &text)];
                }
                Vec::new()
            }
            "textDocument/didChange" => {
                if let (Some(uri), Some(text)) = (json_get_str(msg, "uri"), json_get_str(msg, "text")) {
                    self.docs.insert(uri.clone(), text.clone());
                    return vec![publish_diagnostics(&uri, &text)];
                }
                Vec::new()
            }
            "textDocument/hover" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = json_get_str(msg, "uri").unwrap_or_default();
                let line = json_get_u32(msg, "line").unwrap_or(0) + 1; // 1-indexed
                let result = self
                    .docs
                    .get(&uri)
                    .and_then(|src| compute_hover(src, line))
                    .map(|md| format!("{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}", escape_json(&md)))
                    .unwrap_or_else(|| "null".to_string());
                vec![format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}", id_str, result)]
            }
            "textDocument/completion" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = json_get_str(msg, "uri").unwrap_or_default();
                let src = self.docs.get(&uri).map(|s| s.as_str()).unwrap_or("");
                let items = build_completions(src);
                vec![format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":[{}]}}", id_str, items.join(","))]
            }
            "textDocument/documentSymbol" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = json_get_str(msg, "uri").unwrap_or_default();
                let syms = self
                    .docs
                    .get(&uri)
                    .map(|src| build_document_symbols(src))
                    .unwrap_or_default();
                vec![format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":[{}]}}", id_str, syms.join(","))]
            }
            "textDocument/inlayHint" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = json_get_str(msg, "uri").unwrap_or_default();
                let hints = self
                    .docs
                    .get(&uri)
                    .map(|src| build_inlay_hints(src))
                    .unwrap_or_default();
                vec![format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":[{}]}}", id_str, hints.join(","))]
            }
            _ => {
                if let Some(id_str) = id {
                    vec![format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}", id_str)]
                } else {
                    Vec::new()
                }
            }
        }
    }
}

fn publish_diagnostics(uri: &str, src: &str) -> String {
    let diags: Vec<Diagnostic> = match parse_program(src) {
        Err(e) => e,
        Ok(ast) => match lower_and_monomorphize(&ast) {
            Err(e) => e,
            Ok(hir) => match verify_program(&hir) {
                Err(e) => e,
                Ok(_) => Vec::new(),
            },
        },
    };
    let lsp_diags: Vec<String> = diags
        .iter()
        .map(|d| {
            let line = d.span.line.saturating_sub(1);
            let col = d.span.col.saturating_sub(1);
            let end_col = col + (d.span.end.saturating_sub(d.span.start).max(1) as u32);
            format!(
                "{{\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}},\"severity\":1,\"code\":\"{}\",\"source\":\"zelo\",\"message\":\"{}\"}}",
                line,
                col,
                line,
                end_col,
                escape_json(&d.code),
                escape_json(&d.message)
            )
        })
        .collect();
    format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[{}]}}}}",
        escape_json(uri),
        lsp_diags.join(",")
    )
}

fn compute_hover(src: &str, line_1: u32) -> Option<String> {
    let ast = parse_program(src).ok()?;
    for t in &ast.tables {
        if t.span.line == line_1 {
            let cols: Vec<String> = t.columns.iter().map(|c| format!("{}: {}", c.name, c.ty.mangle())).collect();
            return Some(format!(
                "**table `{}`** (16 KiB-aligned SoA, zero-copy Metal GPU & NEON ready)\n\nColumns: `{}`",
                t.name,
                cols.join(", ")
            ));
        }
    }
    for f in &ast.functions {
        if f.span.line == line_1 {
            let effs = if f.effects.is_empty() {
                "pure (zero ambient authority)".to_string()
            } else {
                format!("with {}", f.effects.join(", "))
            };
            return Some(format!(
                "**fn `{}`** -> `{}` ({})",
                f.name,
                f.ret_ty.mangle(),
                effs
            ));
        }
    }
    if let Ok(hir) = lower_and_monomorphize(&ast) {
        if let Ok(proofs) = verify_program(&hir) {
            let line_certs: Vec<String> = proofs
                .certificates
                .iter()
                .filter(|c| c.span.line == line_1)
                .map(|c| format!("- **{:?}** `{}` — `{}`", c.kind, c.target, c.witness))
                .collect();
            if !line_certs.is_empty() {
                return Some(format!("**Zelo Octagon/DBM Proof Certificate**\n\n{}", line_certs.join("\n")));
            }
        }
    }
    None
}

fn build_inlay_hints(src: &str) -> Vec<String> {
    let Ok(ast) = parse_program(src) else { return Vec::new() };
    let Ok(hir) = lower_and_monomorphize(&ast) else { return Vec::new() };
    let Ok(proofs) = verify_program(&hir) else { return Vec::new() };

    proofs
        .certificates
        .iter()
        .map(|c| {
            let line = c.span.line.saturating_sub(1);
            let col = c.span.col.saturating_sub(1);
            format!(
                "{{\"position\":{{\"line\":{},\"character\":{}}},\"label\":\" /* DBM proved */\",\"kind\":1}}",
                line, col
            )
        })
        .collect()
}

fn build_document_symbols(src: &str) -> Vec<String> {
    let Ok(ast) = parse_program(src) else { return Vec::new() };
    let mut syms = Vec::new();
    for t in &ast.tables {
        let l = t.span.line.saturating_sub(1);
        syms.push(format!(
            "{{\"name\":\"{}\",\"kind\":23,\"detail\":\"table (SoA)\",\"range\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"selectionRange\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}}}}",
            escape_json(&t.name), l, l, l, l
        ));
    }
    for s in &ast.structs {
        let l = s.span.line.saturating_sub(1);
        syms.push(format!(
            "{{\"name\":\"{}\",\"kind\":23,\"detail\":\"struct\",\"range\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"selectionRange\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}}}}",
            escape_json(&s.name), l, l, l, l
        ));
    }
    for e in &ast.enums {
        let l = e.span.line.saturating_sub(1);
        syms.push(format!(
            "{{\"name\":\"{}\",\"kind\":10,\"detail\":\"enum\",\"range\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"selectionRange\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}}}}",
            escape_json(&e.name), l, l, l, l
        ));
    }
    for f in &ast.functions {
        let l = f.span.line.saturating_sub(1);
        syms.push(format!(
            "{{\"name\":\"{}\",\"kind\":12,\"detail\":\"fn -> {}\",\"range\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"selectionRange\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}}}}",
            escape_json(&f.name),
            escape_json(&f.ret_ty.mangle()),
            l, l, l, l
        ));
    }
    syms
}

fn build_completions(src: &str) -> Vec<String> {
    let mut items = Vec::new();
    let kws = [
        ("enum", "Tagged algebraic sum type with exhaustive match"),
        ("match", "Exhaustive pattern matching expression"),
        ("shared", "On-chip Metal threadgroup shared-memory tile inside `gpu for`"),
        ("f16", "IEEE-754 half-precision float (Metal 4 Neural Accelerator native)"),
        ("gpu_matmul_f16", "Apple Silicon Metal 4 Neural Accelerator FP16->FP32 GEMM"),
        ("gpu_matmul_f32", "Apple Silicon Metal 4 FP32 hardware GEMM"),
        ("gpu_barrier", "Threadgroup memory barrier inside `gpu for`"),
        ("table", "First-class 16 KiB-aligned SoA columnar container"),
        ("par for", "Multi-core dynamic work-stealing NEON loop"),
        ("par reduce", "Multi-core SIMD reduction expression"),
        ("gpu for", "Zero-copy Apple Silicon Metal GPU compute loop"),
        ("gpu reduce", "Zero-copy Metal GPU tree reduction"),
        ("@specialize", "Open-program partial evaluation specialization"),
        ("become", "Guaranteed O(1)-stack tail call (musttail)"),
        ("requires", "Octagon/DBM verified precondition contract"),
        ("with", "Algebraic capability row (io, env, clock, fs)"),
        ("use std.", "Import embedded Zelo standard library module"),
    ];
    for (kw, detail) in kws {
        items.push(format!(
            "{{\"label\":\"{}\",\"kind\":14,\"detail\":\"{}\"}}",
            escape_json(kw),
            escape_json(detail)
        ));
    }
    for m in STD_MODULES {
        items.push(format!(
            "{{\"label\":\"std.{}\",\"kind\":9,\"detail\":\"{}\"}}",
            escape_json(m.name),
            escape_json(m.summary)
        ));
        for (fname, sig) in m.exports {
            items.push(format!(
                "{{\"label\":\"{}.{}\",\"kind\":3,\"detail\":\"{}\"}}",
                escape_json(m.name),
                escape_json(fname),
                escape_json(sig)
            ));
        }
    }
    if let Ok(ast) = parse_program(src) {
        for f in &ast.functions {
            items.push(format!(
                "{{\"label\":\"{}\",\"kind\":3,\"detail\":\"fn -> {}\"}}",
                escape_json(&f.name),
                escape_json(&f.ret_ty.mangle())
            ));
        }
        for t in &ast.tables {
            items.push(format!(
                "{{\"label\":\"{}\",\"kind\":22,\"detail\":\"table (SoA)\"}}",
                escape_json(&t.name)
            ));
        }
    }
    items
}

fn read_lsp_message<R: BufRead>(reader: &mut R) -> Option<String> {
    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            content_len = rest.trim().parse::<usize>().ok();
        }
    }
    let len = content_len?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn write_lsp_message<W: Write>(writer: &mut W, json: &str) -> io::Result<()> {
    write!(writer, "Content-Length: {}\r\n\r\n{}", json.len(), json)?;
    writer.flush()
}

// Minimal, zero-dependency JSON field extractors sufficient for LSP 3.17 requests
fn json_get_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn json_get_raw(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with('"') {
        return json_get_str(json, key).map(|s| format!("\"{}\"", escape_json(&s)));
    }
    let end = after
        .find(|c: char| matches!(c, ',' | '}' | ']' | ' ' | '\n' | '\r' | '\t'))
        .unwrap_or(after.len());
    Some(after[..end].to_string())
}

fn json_get_u32(json: &str, key: &str) -> Option<u32> {
    json_get_raw(json, key)?.parse::<u32>().ok()
}
