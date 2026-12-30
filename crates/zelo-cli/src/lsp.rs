use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use zelo_syntax::ast::*;
use zelo_syntax::cache::fnv1a_64;
use zelo_syntax::diag::{escape_json, Span};
use zelo_syntax::lexer::{tokenize, TokenKind};
use zelo_syntax::{
    find_std_module, lower_and_monomorphize, parse_program, parse_zelo_manifest_str, Diagnostic,
    STD_MODULES,
};
use zelo_verify::verify_program;

/// Zero-dependency LSP 3.17 JSON-RPC 2.0 Language Server for Zelo (`zelo lsp`).
///
/// Capabilities:
/// - Multi-file workspace resolution (`use ./mod as alias`, `zelo.toml` sandboxes, unsaved buffer overlays)
/// - Real-time diagnostics (syntax, imports, monomorphization, Octagon/DBM OOB/div0, capabilities, ownership)
/// - `textDocument/definition` across intra-file declarations, `use ./path`, `mod.fn`, fields, columns, and `impl` methods
/// - Cursor-aware `textDocument/completion` after `<ident>.` (module aliases, `std.*`, `table`, `struct`, `Vec`, `Slice`, `Map`)
/// - `textDocument/hover` showing function signatures, `table` SoA layouts, and Octagon DBM proof witnesses
/// - `textDocument/documentSymbol` for functions, structs, enums, traits, tables, and constants
/// - `textDocument/inlayHint` annotating statically proved array/table bounds (`/* DBM proved */`)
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
    path_to_uri_docs: HashMap<PathBuf, (String, String)>,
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
            path_to_uri_docs: HashMap::new(),
            should_exit: false,
        }
    }

    fn store_doc(&mut self, uri: String, text: String) {
        if let Some(p) = uri_to_path(&uri) {
            let key = normalize_path_key(&p);
            self.path_to_uri_docs
                .insert(key, (uri.clone(), text.clone()));
        }
        self.docs.insert(uri, text);
    }

    fn remove_doc(&mut self, uri: &str) {
        self.docs.remove(uri);
        if let Some(p) = uri_to_path(uri) {
            let key = normalize_path_key(&p);
            self.path_to_uri_docs.remove(&key);
        }
    }

    fn get_doc_or_disk(&self, uri: &str) -> Option<String> {
        if let Some(s) = self.docs.get(uri) {
            return Some(s.clone());
        }
        let path = uri_to_path(uri)?;
        let key = normalize_path_key(&path);
        if let Some((_, s)) = self.path_to_uri_docs.get(&key) {
            return Some(s.clone());
        }
        fs::read_to_string(&path).ok()
    }

    pub fn handle_message(&mut self, msg: &str) -> Vec<String> {
        let parsed = parse_json(msg);
        let method = parsed
            .as_ref()
            .and_then(|v| v.get("method"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| json_get_str_fallback(msg, "method"))
            .unwrap_or_default();
        let id = parsed
            .as_ref()
            .and_then(|v| v.get("id"))
            .map(format_json_id)
            .or_else(|| json_get_raw_fallback(msg, "id"));
        let params = parsed.as_ref().and_then(|v| v.get("params"));

        match method.as_str() {
            "initialize" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"capabilities\":{{\"textDocumentSync\":1,\"hoverProvider\":true,\"definitionProvider\":true,\"documentSymbolProvider\":true,\"inlayHintProvider\":true,\"completionProvider\":{{\"triggerCharacters\":[\".\",\":\"]}}}},\"serverInfo\":{{\"name\":\"zelo-lsp\",\"version\":\"1.8.0\"}}}}}}",
                    id_str
                )]
            }
            "initialized" => Vec::new(),
            "shutdown" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}",
                    id_str
                )]
            }
            "exit" => {
                self.should_exit = true;
                Vec::new()
            }
            "textDocument/didOpen" => {
                let uri = extract_uri(params, msg);
                let text = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|td| td.get("text"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| params.and_then(|p| p.get("text")).and_then(|v| v.as_str()).map(|s| s.to_string()))
                    .or_else(|| json_get_str_fallback(msg, "text"));
                if let (Some(uri), Some(text)) = (uri, text) {
                    self.store_doc(uri.clone(), text.clone());
                    return vec![self.publish_diagnostics(&uri, &text)];
                }
                Vec::new()
            }
            "textDocument/didChange" => {
                let Some(uri) = extract_uri(params, msg) else {
                    return Vec::new();
                };
                let mut current = self.docs.get(&uri).cloned().unwrap_or_default();
                let mut updated = false;
                if let Some(changes) = params
                    .and_then(|p| p.get("contentChanges"))
                    .and_then(|c| c.as_array())
                {
                    for ch in changes {
                        if let Some(new_text) = ch.get("text").and_then(|t| t.as_str()) {
                            if let Some(range) = ch.get("range") {
                                current = apply_ranged_edit(&current, range, new_text);
                            } else {
                                current = new_text.to_string();
                            }
                            updated = true;
                        }
                    }
                }
                if !updated {
                    if let Some(text) = params
                        .and_then(|p| p.get("text"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .or_else(|| json_get_str_fallback(msg, "text"))
                    {
                        current = text;
                        updated = true;
                    }
                }
                if updated {
                    self.store_doc(uri.clone(), current.clone());
                    return vec![self.publish_diagnostics(&uri, &current)];
                }
                Vec::new()
            }
            "textDocument/didClose" => {
                if let Some(uri) = extract_uri(params, msg) {
                    self.remove_doc(&uri);
                }
                Vec::new()
            }
            "textDocument/hover" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = extract_uri(params, msg).unwrap_or_default();
                let (line_0, char_0) = extract_position(params, msg);
                let result = self
                    .get_doc_or_disk(&uri)
                    .and_then(|src| self.compute_hover(&uri, &src, line_0, char_0))
                    .map(|md| {
                        format!(
                            "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
                            escape_json(&md)
                        )
                    })
                    .unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, result
                )]
            }
            "textDocument/definition" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = extract_uri(params, msg).unwrap_or_default();
                let (line_0, char_0) = extract_position(params, msg);
                let result = self
                    .get_doc_or_disk(&uri)
                    .and_then(|src| self.compute_definition(&uri, &src, line_0, char_0))
                    .unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, result
                )]
            }
            "textDocument/completion" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = extract_uri(params, msg).unwrap_or_default();
                let pos = extract_optional_position(params, msg);
                let src = self.get_doc_or_disk(&uri).unwrap_or_default();
                let items = self.build_completions(&uri, &src, pos);
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":[{}]}}",
                    id_str,
                    items.join(",")
                )]
            }
            "textDocument/documentSymbol" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = extract_uri(params, msg).unwrap_or_default();
                let syms = self
                    .get_doc_or_disk(&uri)
                    .map(|src| build_document_symbols(&src))
                    .unwrap_or_default();
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":[{}]}}",
                    id_str,
                    syms.join(",")
                )]
            }
            "textDocument/inlayHint" => {
                let id_str = id.unwrap_or_else(|| "null".to_string());
                let uri = extract_uri(params, msg).unwrap_or_default();
                let hints = self
                    .get_doc_or_disk(&uri)
                    .map(|src| self.build_inlay_hints(&uri, &src))
                    .unwrap_or_default();
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":[{}]}}",
                    id_str,
                    hints.join(",")
                )]
            }
            _ => {
                if let Some(id_str) = id {
                    vec![format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}",
                        id_str
                    )]
                } else {
                    Vec::new()
                }
            }
        }
    }

    fn publish_diagnostics(&self, uri: &str, src: &str) -> String {
        let diags: Vec<Diagnostic> = match parse_program(src) {
            Err(e) => e,
            Ok(root_ast) => {
                let ws = self.load_workspace(uri, src, root_ast);
                if !ws.load_diags.is_empty() {
                    ws.load_diags
                } else {
                    match lower_and_monomorphize(&ws.merged_ast) {
                        Err(e) => remap_imported_diags(e, src, &ws),
                        Ok(hir) => match verify_program(&hir) {
                            Err(e) => remap_imported_diags(e, src, &ws),
                            Ok(_) => Vec::new(),
                        },
                    }
                }
            }
        };
        let lsp_diags: Vec<String> = diags
            .iter()
            .map(|d| {
                let ((sl, sc), (el, ec)) = span_to_lsp_range_nonempty(src, d.span);
                format!(
                    "{{\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}},\"severity\":1,\"code\":\"{}\",\"source\":\"zelo\",\"message\":\"{}\"}}",
                    sl,
                    sc,
                    el,
                    ec,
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

    fn compute_hover(&self, uri: &str, src: &str, line_0: u32, char_0: u32) -> Option<String> {
        let line_1 = line_0 + 1;
        let (healed_src, root_ast) = parse_with_recovery(src, Some((line_0, char_0)))?;
        let ws = self.load_workspace(uri, &healed_src, root_ast);

        // If hovering over `mod.fn`, inspect imported module function signature
        if let Some(sym) = symbol_under_cursor(src, line_0, char_0) {
            if let Some((qual, '.')) = &sym.qualifier {
                if let Some(m) = ws.direct_modules.get(qual) {
                    if let Some(f) = m.ast.functions.iter().find(|f| f.name == sym.ident) {
                        return Some(format!(
                            "**fn `{}.{}`** `{}`",
                            qual,
                            f.name,
                            format_fn_sig(f)
                        ));
                    }
                    if let Some(ef) = m.ast.extern_fns.iter().find(|ef| ef.name == sym.ident) {
                        return Some(format!(
                            "**extern \"C\" fn `{}.{}`** `{}`",
                            qual,
                            ef.name,
                            format_extern_fn_sig(ef)
                        ));
                    }
                }
                if let Some(spec) = resolve_std_alias(&ws.root_ast, qual) {
                    if let Some((_, sig)) = spec.exports.iter().find(|(n, _)| *n == sym.ident) {
                        return Some(format!("**`std.{}.{}`** — `{}`", spec.name, sym.ident, sig));
                    }
                }
            }
        }

        for t in &ws.root_ast.tables {
            if t.span.line == line_1 {
                let cols: Vec<String> = t
                    .columns
                    .iter()
                    .map(|c| format!("{}: {}", c.name, format_type(&c.ty)))
                    .collect();
                return Some(format!(
                    "**table `{}`** (16 KiB-aligned SoA, zero-copy Metal GPU & NEON ready)\n\nColumns: `{}`",
                    t.name,
                    cols.join(", ")
                ));
            }
        }
        for ef in &ws.root_ast.extern_fns {
            if ef.span.line == line_1 {
                return Some(format!(
                    "**extern \"{}\" fn `{}`** `{}`",
                    ef.abi,
                    ef.name,
                    format_extern_fn_sig(ef)
                ));
            }
        }
        for eff in &ws.merged_ast.effects {
            if eff.span.line == line_1 {
                let ops: Vec<String> = eff
                    .ops
                    .iter()
                    .map(|op| format!("{} -> {}", op.name, format_type(&op.ret_ty)))
                    .collect();
                return Some(format!(
                    "**effect `{}`** `{}`",
                    eff.name,
                    if ops.is_empty() {
                        "(marker)".to_string()
                    } else {
                        ops.join(", ")
                    }
                ));
            }
        }
        for f in &ws.root_ast.functions {
            if f.span.line == line_1 {
                let effs = if f.effects.is_empty() {
                    "pure (zero ambient authority)".to_string()
                } else {
                    format!("with {}", f.effects.join(", "))
                };
                return Some(format!(
                    "**fn `{}`** -> `{}` ({})",
                    f.name,
                    format_type(&f.ret_ty),
                    effs
                ));
            }
        }
        if ws.load_diags.is_empty() {
            if let Ok(hir) = lower_and_monomorphize(&ws.merged_ast) {
                if let Ok(proofs) = verify_program(&hir) {
                    let line_certs: Vec<String> = proofs
                        .certificates
                        .iter()
                        .filter(|c| is_root_fn_name(&c.fn_name) && c.span.line == line_1)
                        .map(|c| format!("- **{:?}** `{}` — `{}`", c.kind, c.target, c.witness))
                        .collect();
                    if !line_certs.is_empty() {
                        return Some(format!(
                            "**Zelo Octagon/DBM Proof Certificate**\n\n{}",
                            line_certs.join("\n")
                        ));
                    }
                }
            }
        }
        None
    }

    fn build_inlay_hints(&self, uri: &str, src: &str) -> Vec<String> {
        let Ok(root_ast) = parse_program(src) else {
            return Vec::new();
        };
        let ws = self.load_workspace(uri, src, root_ast);
        if !ws.load_diags.is_empty() {
            return Vec::new();
        }
        let Ok(hir) = lower_and_monomorphize(&ws.merged_ast) else {
            return Vec::new();
        };
        let Ok(proofs) = verify_program(&hir) else {
            return Vec::new();
        };

        proofs
            .certificates
            .iter()
            .filter(|c| is_root_fn_name(&c.fn_name))
            .map(|c| {
                let ((line, col), _) = span_to_lsp_range(src, c.span);
                format!(
                    "{{\"position\":{{\"line\":{},\"character\":{}}},\"label\":\" /* DBM proved */\",\"kind\":1}}",
                    line, col
                )
            })
            .collect()
    }

    fn compute_definition(
        &self,
        uri: &str,
        src: &str,
        line_0: u32,
        char_0: u32,
    ) -> Option<String> {
        let (cursor_byte, _, _) = lsp_pos_to_byte_offset(src, line_0, char_0);
        let (healed_src, root_ast) = parse_with_recovery(src, Some((line_0, char_0)))?;
        let ws = self.load_workspace(uri, &healed_src, root_ast);

        // 1. Check if cursor is on a local `use ./path [as alias]` statement
        for (imp_span, target_uri) in &ws.import_targets {
            if cursor_byte >= imp_span.start && cursor_byte <= imp_span.end {
                return Some(format_location(target_uri, (0, 0), (0, 0)));
            }
        }

        let sym = symbol_under_cursor(src, line_0, char_0)?;

        // 2. Qualified reference: `mod.func`, `var.field`, `table_var.col`, `var.method`, `Type::method`, `Enum::Variant`
        if let Some((ref qual, sep)) = sym.qualifier {
            if sep == '.' {
                // Module alias call: `st.st_load_f16`
                if let Some(m) = ws.direct_modules.get(qual) {
                    if let Some((sp, _)) = find_decl_in_program(&m.ast, &sym.ident) {
                        let (s, e) = exact_decl_ident_range(&m.src, sp, &sym.ident);
                        return Some(format_location(&m.uri, s, e));
                    }
                    return Some(format_location(&m.uri, (0, 0), (0, 0)));
                }
                // Typed receiver field / table column / impl method
                let local_env = collect_local_types(&ws, src, cursor_byte, line_0);
                if let Some(rec_ty) = resolve_chain_type(&[qual.as_str()], &local_env, &ws) {
                    if let Some(loc) = find_member_definition(uri, src, &ws, &rec_ty, &sym.ident) {
                        return Some(loc);
                    }
                }
            } else if sep == ':' {
                // `Enum::Variant`, `Type::method`, `Trait::method`
                if let Some(loc) = find_static_member_definition(uri, src, &ws, qual, &sym.ident) {
                    return Some(loc);
                }
            }
        }

        // 3. Cursor directly on an imported module alias (`st` in `st.st_load_f16`)
        if let Some(m) = ws.direct_modules.get(&sym.ident) {
            return Some(format_location(&m.uri, (0, 0), (0, 0)));
        }

        // 4. Local parameter / `let` / `var` / `for` binding in the enclosing function (intra-file)
        if let Some(local_span) = find_enclosing_local_span(&ws.root_ast, cursor_byte, &sym.ident) {
            let (s, e) = exact_decl_ident_range(src, local_span, &sym.ident);
            return Some(format_location(uri, s, e));
        }

        // 5. Top-level declaration (`fn`, `struct`, `enum`, `table`, `trait`, `const`) in current file
        if let Some((sp, _)) = find_decl_in_program(&ws.root_ast, &sym.ident) {
            let (s, e) = exact_decl_ident_range(src, sp, &sym.ident);
            return Some(format_location(uri, s, e));
        }

        // 6. Top-level declaration across imported `.zl` modules
        for m in &ws.all_modules {
            if let Some((sp, _)) = find_decl_in_program(&m.ast, &sym.ident) {
                let (s, e) = exact_decl_ident_range(&m.src, sp, &sym.ident);
                return Some(format_location(&m.uri, s, e));
            }
        }

        None
    }

    fn build_completions(
        &self,
        uri: &str,
        src: &str,
        pos: Option<(u32, u32)>,
    ) -> Vec<String> {
        // Cursor-aware dot / `::` completion when position is provided
        if let Some((line_0, char_0)) = pos {
            let (cursor_byte, line_start, _) = lsp_pos_to_byte_offset(src, line_0, char_0);
            let before_cursor = safe_slice(src, line_start, cursor_byte);

            if let Some(ctx) = parse_completion_prefix(before_cursor) {
                let parsed_opt = parse_with_recovery(src, Some((line_0, char_0)));
                let ws_opt = parsed_opt
                    .map(|(hsrc, rast)| self.load_workspace(uri, &hsrc, rast));

                match ctx {
                    CompletionTrigger::Dot { chain, partial } => {
                        let mut items = Vec::new();
                        if chain.len() == 1 {
                            let ident = &chain[0];
                            // 1. `"std."` -> all embedded std modules
                            if ident == "std" {
                                for m in STD_MODULES {
                                    if m.name.starts_with(&partial) {
                                        items.push(format_completion_item(m.name, 9, m.summary));
                                    }
                                }
                                return items;
                            }
                            // 2. Imported local module alias (`st.`, `tok.`)
                            if let Some(ref ws) = ws_opt {
                                if let Some(mod_info) = ws.direct_modules.get(ident) {
                                    for f in &mod_info.ast.functions {
                                        if !f.name.starts_with("__") && f.name.starts_with(&partial)
                                        {
                                            items.push(format_completion_item(
                                                &f.name,
                                                3,
                                                &format_fn_sig(f),
                                            ));
                                        }
                                    }
                                    for ef in &mod_info.ast.extern_fns {
                                        if !ef.name.starts_with("__") && ef.name.starts_with(&partial)
                                        {
                                            items.push(format_completion_item(
                                                &ef.name,
                                                3,
                                                &format_extern_fn_sig(ef),
                                            ));
                                        }
                                    }
                                    for c in &mod_info.ast.consts {
                                        if c.name.starts_with(&partial) {
                                            items.push(format_completion_item(
                                                &c.name,
                                                21,
                                                &format!("const: {}", format_type(&c.ty)),
                                            ));
                                        }
                                    }
                                    return items;
                                }
                            } else {
                                // Fallback scan of `use ./path as alias` lines if entire file failed to parse
                                if let Some(mod_ast) =
                                    self.fallback_resolve_module_alias(uri, src, ident)
                                {
                                    for f in &mod_ast.functions {
                                        if !f.name.starts_with("__") && f.name.starts_with(&partial)
                                        {
                                            items.push(format_completion_item(
                                                &f.name,
                                                3,
                                                &format_fn_sig(f),
                                            ));
                                        }
                                    }
                                    return items;
                                }
                            }

                            // 3. Imported or built-in `std.*` module alias (`math.`, `fs.`, `str.`, `m.`)
                            let std_spec = ws_opt
                                .as_ref()
                                .and_then(|ws| resolve_std_alias(&ws.root_ast, ident))
                                .or_else(|| find_std_module(ident));
                            if let Some(spec) = std_spec {
                                let mut seen = HashSet::new();
                                for (fname, sig) in spec.exports {
                                    if fname.starts_with(&partial) && seen.insert((*fname).to_string()) {
                                        items.push(format_completion_item(fname, 3, sig));
                                    }
                                }
                                let prefix = format!("std_{}__", spec.name);
                                if let Ok(std_ast) = parse_program(spec.source) {
                                    for f in &std_ast.functions {
                                        if let Some(short) = f.name.strip_prefix(&prefix) {
                                            if short.starts_with(&partial)
                                                && seen.insert(short.to_string())
                                            {
                                                items.push(format_completion_item(
                                                    short,
                                                    3,
                                                    &format_fn_sig(f),
                                                ));
                                            }
                                        }
                                    }
                                }
                                return items;
                            }
                        }

                        // 4. Local / parameter / field chain (`p.`, `s.`, `vec.`, `slice.`, `map.`, `obj.inner.`)
                        if let Some(ref ws) = ws_opt {
                            let local_env = collect_local_types(ws, src, cursor_byte, line_0);
                            let chain_refs: Vec<&str> = chain.iter().map(|s| s.as_str()).collect();
                            if let Some(ty) = resolve_chain_type(&chain_refs, &local_env, ws) {
                                build_type_dot_completions(&ty, ws, &partial, &mut items);
                                return items;
                            }
                        }
                    }
                    CompletionTrigger::DoubleColon { type_name, partial } => {
                        let mut items = Vec::new();
                        if matches!(type_name.as_str(), "Ptr" | "MutPtr") {
                            if "null".starts_with(&partial) {
                                items.push(format_completion_item("null", 3, "fn() -> Self"));
                            }
                        }
                        if matches!(type_name.as_str(), "Vec" | "Map") {
                            for (m, sig) in [
                                ("new", "fn() -> Self"),
                                ("with_capacity", "fn(cap: i64) -> Self"),
                                ("zeroed", "fn(len: i64) -> Self"),
                            ] {
                                if type_name == "Map" && m == "zeroed" {
                                    continue;
                                }
                                if m.starts_with(&partial) {
                                    items.push(format_completion_item(m, 3, sig));
                                }
                            }
                        }
                        if let Some(ref ws) = ws_opt {
                            for e in &ws.merged_ast.enums {
                                if e.name == type_name {
                                    for v in &e.variants {
                                        if v.name.starts_with(&partial) {
                                            items.push(format_completion_item(
                                                &v.name,
                                                20,
                                                &format!("{}::{}", e.name, v.name),
                                            ));
                                        }
                                    }
                                }
                            }
                            for im in &ws.merged_ast.impls {
                                if im.target_name == type_name {
                                    for m in &im.methods {
                                        let is_static =
                                            m.params.first().map(|p| p.name != "self").unwrap_or(true);
                                        if is_static && m.name.starts_with(&partial) {
                                            items.push(format_completion_item(
                                                &m.name,
                                                3,
                                                &format_fn_sig(m),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        if !items.is_empty() {
                            return items;
                        }
                    }
                }
            }
        }

        // General completion (top-level / statement / expression position)
        let mut items = Vec::new();
        let kws = [
            ("enum", "Tagged algebraic sum type with exhaustive match"),
            ("match", "Exhaustive pattern matching expression"),
            ("effect", "Zero-cost monomorphized algebraic effect declaration"),
            ("perform", "Invoke an algebraic effect operation"),
            ("handle", "Handle algebraic effects via zero-alloc monomorphized clause"),
            (
                "shared",
                "On-chip Metal threadgroup shared-memory tile inside `gpu for`",
            ),
            (
                "f16",
                "IEEE-754 half-precision float (Metal 4 Neural Accelerator native)",
            ),
            (
                "gpu_matmul_f16",
                "Apple Silicon Metal 4 Neural Accelerator FP16->FP32 GEMM",
            ),
            (
                "gpu_matmul_f32",
                "Apple Silicon Metal 4 FP32 hardware GEMM",
            ),
            (
                "gpu_flash_attn_f16kv",
                "Apple Silicon Metal 4 fused online-softmax causal GQA FlashAttention (FP16 KV-cache)",
            ),
            (
                "gpu_flash_attn_f32kv",
                "Apple Silicon Metal 4 fused online-softmax causal GQA FlashAttention (FP32 KV-cache)",
            ),
            ("gpu_barrier", "Threadgroup memory barrier inside `gpu for`"),
            ("table", "First-class 16 KiB-aligned SoA columnar container"),
            ("par for", "Multi-core dynamic work-stealing NEON loop"),
            ("par reduce", "Multi-core SIMD reduction expression"),
            ("gpu for", "Zero-copy Apple Silicon Metal GPU compute loop"),
            ("gpu reduce", "Zero-copy Metal GPU tree reduction"),
            (
                "@specialize",
                "Open-program partial evaluation specialization",
            ),
            ("become", "Guaranteed O(1)-stack tail call (musttail)"),
            ("requires", "Octagon/DBM verified precondition contract"),
            ("extern \"C\" fn", "Capability-gated outbound C ABI declaration (`with ffi`)"),
            ("with", "Algebraic capability row (io, env, clock, fs, net, ffi)"),
            ("use std.", "Import embedded Zelo standard library module"),
        ];
        for (kw, detail) in kws {
            items.push(format_completion_item(kw, 14, detail));
        }
        for m in STD_MODULES {
            items.push(format_completion_item(
                &format!("std.{}", m.name),
                9,
                m.summary,
            ));
            for (fname, sig) in m.exports {
                items.push(format_completion_item(
                    &format!("{}.{}", m.name, fname),
                    3,
                    sig,
                ));
            }
        }
        if let Some((healed_src, root_ast)) = parse_with_recovery(src, pos) {
            let ws = self.load_workspace(uri, &healed_src, root_ast);
            for alias in ws.direct_modules.keys() {
                items.push(format_completion_item(alias, 9, "imported module"));
            }
            for f in &ws.root_ast.functions {
                items.push(format_completion_item(&f.name, 3, &format_fn_sig(f)));
            }
            for ef in &ws.root_ast.extern_fns {
                items.push(format_completion_item(
                    &ef.name,
                    3,
                    &format_extern_fn_sig(ef),
                ));
            }
            for t in &ws.merged_ast.tables {
                items.push(format_completion_item(&t.name, 22, "table (SoA)"));
            }
            for s in &ws.merged_ast.structs {
                items.push(format_completion_item(&s.name, 22, "struct"));
            }
            for e in &ws.merged_ast.enums {
                items.push(format_completion_item(&e.name, 13, "enum"));
            }
            for tr in &ws.merged_ast.traits {
                items.push(format_completion_item(&tr.name, 8, "trait"));
            }
            for c in &ws.merged_ast.consts {
                items.push(format_completion_item(
                    &c.name,
                    21,
                    &format!("const: {}", format_type(&c.ty)),
                ));
            }
        }
        items
    }

    fn fallback_resolve_module_alias(&self, uri: &str, src: &str, alias: &str) -> Option<Program> {
        let entry_path = uri_to_path(uri)?;
        let base_dir = entry_path.parent()?;
        for line in src.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("use ") {
                let rest = rest.trim_end_matches(';').trim();
                if rest.starts_with("std.") {
                    continue;
                }
                let (mod_part, as_part) = if let Some((l, r)) = rest.split_once(" as ") {
                    (l.trim().trim_matches('"'), Some(r.trim()))
                } else {
                    (rest.trim_matches('"'), None)
                };
                let derived_alias = as_part.unwrap_or_else(|| {
                    Path::new(mod_part)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(mod_part)
                });
                if derived_alias == alias {
                    let target = find_module_file_with_docs(base_dir, mod_part, &self.path_to_uri_docs)?;
                    let mod_src = self.read_file_or_doc(&target).ok()?;
                    return parse_program(&mod_src).ok();
                }
            }
        }
        None
    }

    fn read_file_or_doc(&self, path: &Path) -> Result<String, String> {
        let key = normalize_path_key(path);
        if let Some((_, text)) = self.path_to_uri_docs.get(&key) {
            return Ok(text.clone());
        }
        let target_uri = path_to_uri(path);
        if let Some(text) = self.docs.get(&target_uri) {
            return Ok(text.clone());
        }
        fs::read_to_string(path).map_err(|e| e.to_string())
    }

    // -------------------------------------------------------------------------
    // Multi-file Workspace Loader (supports unsaved `self.docs` + `zelo.toml`)
    // -------------------------------------------------------------------------

    fn load_workspace(&self, uri: &str, root_src: &str, root_ast: Program) -> LoadedWorkspace {
        let _ = root_src;
        let mut merged_ast = root_ast.clone();
        let mut direct_modules: HashMap<String, LoadedModule> = HashMap::new();
        let mut import_targets: Vec<(Span, String)> = Vec::new();
        let mut all_modules: Vec<LoadedModule> = Vec::new();
        let mut load_diags: Vec<Diagnostic> = Vec::new();

        let Some(entry_path) = uri_to_path(uri) else {
            // Non-file URI: check if any local non-std imports were attempted
            for imp in &merged_ast.imports {
                if imp.local_path.is_none() && imp.path.first().map(|s| s.as_str()) == Some("std") {
                    continue;
                }
                load_diags.push(Diagnostic::error(
                    "E0221",
                    "cannot resolve local module from non-file URI",
                    imp.span,
                ));
            }
            return LoadedWorkspace {
                std_structs: collect_imported_std_structs(&merged_ast).0,
                std_impls: collect_imported_std_structs(&merged_ast).1,
                root_ast,
                merged_ast,
                direct_modules,
                import_targets,
                all_modules,
                load_diags,
            };
        };

        let entry_key = normalize_path_key(&entry_path);
        let sandbox = match discover_lsp_sandbox(&entry_path) {
            Ok(sb) => sb,
            Err(mut d) => {
                load_diags.append(&mut d);
                None
            }
        };
        let entry_dep = sandbox
            .as_ref()
            .and_then(|sb| sb.dep_for_file(&entry_key))
            .cloned();
        if let Some(ref sb) = sandbox {
            let (orig, caps) = sb.tag_for_file(&entry_key);
            tag_program_sandbox(&mut merged_ast, orig, caps);
        }

        let mut visited: HashSet<PathBuf> = HashSet::new();
        visited.insert(entry_key);

        let base_dir = entry_path.parent().unwrap_or_else(|| Path::new("."));
        self.resolve_imports_recursive(
            &mut merged_ast,
            base_dir,
            sandbox.as_ref(),
            entry_dep.as_ref(),
            &mut visited,
            true,
            &mut direct_modules,
            &mut import_targets,
            &mut all_modules,
            &mut load_diags,
        );

        let (std_structs, std_impls) = collect_imported_std_structs(&merged_ast);

        LoadedWorkspace {
            root_ast,
            merged_ast,
            std_structs,
            std_impls,
            direct_modules,
            import_targets,
            all_modules,
            load_diags,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_imports_recursive(
        &self,
        prog: &mut Program,
        base_dir: &Path,
        sandbox: Option<&LspSandbox>,
        active_dep: Option<&LspDepSandbox>,
        visited: &mut HashSet<PathBuf>,
        is_root: bool,
        direct_modules: &mut HashMap<String, LoadedModule>,
        import_targets: &mut Vec<(Span, String)>,
        all_modules: &mut Vec<LoadedModule>,
        errors: &mut Vec<Diagnostic>,
    ) {
        let imports = prog.imports.clone();

        for imp in imports {
            if imp.local_path.is_none() && imp.path.first().map(|s| s.as_str()) == Some("std") {
                continue;
            }

            let (rel_str, default_alias) = if let Some(ref lp) = imp.local_path {
                let stem = Path::new(lp)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mod")
                    .to_string();
                (lp.clone(), stem)
            } else if !imp.path.is_empty() {
                let joined = imp.path.join("/");
                let alias = imp.path.last().cloned().unwrap_or_else(|| "mod".into());
                (joined, alias)
            } else {
                continue;
            };

            let named_dep: Option<(&LspDepSandbox, Option<PathBuf>)> =
                if imp.local_path.is_none() && imp.path.len() == 1 {
                    sandbox
                        .and_then(|sb| sb.find_dep(&imp.path[0]))
                        .map(|dep| (dep, sandbox.and_then(|sb| sb.resolve_dep_entry(&dep.name))))
                } else {
                    None
                };

            let (target_file, expected_dep) = if let Some((dep, resolved_opt)) = named_dep {
                let Some(tf) = resolved_opt else {
                    errors.push(Diagnostic::error(
                        "E0221",
                        format!("declared dependency `{}` has no entry file", dep.name),
                        imp.span,
                    ));
                    continue;
                };
                (tf, active_dep.or(Some(dep)))
            } else {
                let Some(tf) = find_module_file_with_docs(base_dir, &rel_str, &self.path_to_uri_docs)
                else {
                    errors.push(Diagnostic::error(
                        "E0221",
                        format!(
                            "cannot resolve local module `{}` relative to `{}`",
                            rel_str,
                            base_dir.display()
                        ),
                        imp.span,
                    ));
                    continue;
                };
                (tf, active_dep)
            };

            let canon = normalize_path_key(&target_file);

            if let Some(dep) = expected_dep {
                let inside_self = dep
                    .canon_dir
                    .as_ref()
                    .is_some_and(|cd| canon == *cd || canon.starts_with(cd));
                if !inside_self {
                    errors.push(Diagnostic::error(
                        "E0403",
                        format!(
                            "sandbox boundary violation: dependency `{}` resolved `{}` outside its package directory",
                            dep.name, rel_str
                        ),
                        imp.span,
                    ));
                    continue;
                }
            }

            let alias = imp.alias.clone().unwrap_or(default_alias);
            let prefix = sanitize_mod_prefix(&canon);
            prog.resolved_modules.push((alias.clone(), prefix.clone()));

            let mod_src = match self.read_file_or_doc(&canon) {
                Ok(s) => s,
                Err(e) => {
                    errors.push(Diagnostic::error(
                        "E0222",
                        format!("failed to read module `{}`: {}", canon.display(), e),
                        imp.span,
                    ));
                    continue;
                }
            };

            let sub_raw = match parse_program(&mod_src) {
                Ok(p) => p,
                Err(d) => {
                    for diag in d {
                        errors.push(Diagnostic::error(
                            diag.code,
                            format!("in imported module `{}`: {}", canon.display(), diag.message),
                            imp.span,
                        ));
                    }
                    continue;
                }
            };

            let mod_uri = self
                .path_to_uri_docs
                .get(&canon)
                .map(|(u, _)| u.clone())
                .unwrap_or_else(|| path_to_uri(&canon));

            let loaded_entry = LoadedModule {
                uri: mod_uri,
                src: mod_src,
                ast: sub_raw.clone(),
                import_span: imp.span,
                prefix: prefix.clone(),
            };
            if is_root {
                import_targets.push((imp.span, loaded_entry.uri.clone()));
                direct_modules.insert(alias.clone(), loaded_entry.clone());
            }

            if !visited.insert(canon.clone()) {
                continue;
            }
            all_modules.push(loaded_entry);

            let mut sub = sub_raw;
            let next_dep = expected_dep
                .cloned()
                .or_else(|| sandbox.and_then(|sb| sb.dep_for_file(&canon)).cloned());
            if let Some(ref dep) = next_dep {
                tag_program_sandbox(
                    &mut sub,
                    Some(dep.name.clone()),
                    Some(dep.allow_caps.clone()),
                );
            } else if let Some(sb) = sandbox {
                let (orig, caps) = sb.tag_for_file(&canon);
                tag_program_sandbox(&mut sub, orig, caps);
            }

            let sub_dir = canon.parent().unwrap_or(base_dir);
            let mut sub_errors = Vec::new();
            self.resolve_imports_recursive(
                &mut sub,
                sub_dir,
                sandbox,
                next_dep.as_ref(),
                visited,
                false,
                direct_modules,
                import_targets,
                all_modules,
                &mut sub_errors,
            );
            if !sub_errors.is_empty() {
                for diag in sub_errors {
                    let sp = if is_root { imp.span } else { diag.span };
                    errors.push(Diagnostic::error(diag.code, diag.message, sp));
                }
                continue;
            }

            // Propagate `std.*` imports from submodules
            for simp in &sub.imports {
                if simp.local_path.is_none() && simp.path.first().map(|s| s.as_str()) == Some("std")
                {
                    prog.imports.push(simp.clone());
                }
            }
            prog.resolved_modules.extend(sub.resolved_modules.drain(..));

            // Rename functions and rewrite intra-module calls
            let mut local_fn_renames: HashMap<String, String> = HashMap::new();
            for f in &sub.functions {
                if !f.name.starts_with("mod_") {
                    local_fn_renames.insert(f.name.clone(), format!("{}__{}", prefix, f.name));
                }
            }
            for ef in &sub.extern_fns {
                if !ef.name.starts_with("mod_") {
                    local_fn_renames.insert(ef.name.clone(), format!("{}__{}", prefix, ef.name));
                }
            }
            for mut ef in sub.extern_fns {
                if let Some(new_name) = local_fn_renames.get(&ef.name).cloned() {
                    if ef.link_name.is_none() {
                        ef.link_name = Some(ef.name.clone());
                    }
                    ef.name = new_name;
                }
                prog.extern_fns.push(ef);
            }
            for mut f in sub.functions {
                if let Some(new_name) = local_fn_renames.get(&f.name).cloned() {
                    f.name = new_name;
                    f.is_test = false;
                    f.is_bench = false;
                    rewrite_block_fn_calls(&mut f.body, &local_fn_renames);
                }
                prog.functions.push(f);
            }
            for s in sub.structs {
                if !prog.structs.iter().any(|x| x.name == s.name) {
                    prog.structs.push(s);
                }
            }
            for e in sub.enums {
                if !prog.enums.iter().any(|x| x.name == e.name) {
                    prog.enums.push(e);
                }
            }
            for mut tr in sub.traits {
                for m in &mut tr.methods {
                    if let Some(ref mut body) = m.default_body {
                        rewrite_block_fn_calls(body, &local_fn_renames);
                    }
                }
                if !prog.traits.iter().any(|x| x.name == tr.name) {
                    prog.traits.push(tr);
                }
            }
            for t in sub.tables {
                if !prog.tables.iter().any(|x| x.name == t.name) {
                    prog.tables.push(t);
                }
            }
            for mut im in sub.impls {
                for m in &mut im.methods {
                    m.is_test = false;
                    m.is_bench = false;
                    rewrite_block_fn_calls(&mut m.body, &local_fn_renames);
                }
                prog.impls.push(im);
            }
            for c in sub.consts {
                if !prog.consts.iter().any(|x| x.name == c.name) {
                    prog.consts.push(c);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LoadedModule {
    uri: String,
    src: String,
    ast: Program,
    import_span: Span,
    prefix: String,
}

struct LoadedWorkspace {
    root_ast: Program,
    merged_ast: Program,
    std_structs: Vec<StructDecl>,
    std_impls: Vec<ImplDecl>,
    direct_modules: HashMap<String, LoadedModule>,
    import_targets: Vec<(Span, String)>,
    all_modules: Vec<LoadedModule>,
    load_diags: Vec<Diagnostic>,
}

fn remap_imported_diags(
    diags: Vec<Diagnostic>,
    root_src: &str,
    ws: &LoadedWorkspace,
) -> Vec<Diagnostic> {
    let root_lines = root_src.lines().count().max(1) as u32;
    diags
        .into_iter()
        .map(|mut d| {
            // If diagnostic span falls outside root document or references a `mod_` prefix,
            // anchor it cleanly on the corresponding `use` import span if identifiable.
            for m in ws.direct_modules.values() {
                if d.message.contains(&m.prefix) {
                    d.span = m.import_span;
                    return d;
                }
            }
            if d.span.line > root_lines || d.span.end > root_src.len() {
                if let Some(m) = ws.direct_modules.values().next() {
                    d.span = m.import_span;
                } else {
                    d.span = Span::new(0, 0, 1, 1);
                }
            }
            d
        })
        .collect()
}

fn is_root_fn_name(fn_name: &str) -> bool {
    !fn_name.starts_with("mod_") && !fn_name.starts_with("std_")
}

// -----------------------------------------------------------------------------
// Resilient AST Recovery for Unsaved / Trailing-Dot Edits (`p.`, `st.`, `T::`)
// -----------------------------------------------------------------------------

fn parse_with_recovery(src: &str, pos: Option<(u32, u32)>) -> Option<(String, Program)> {
    if let Ok(ast) = parse_program(src) {
        return Some((src.to_string(), ast));
    }
    let (line_0, char_0) = pos?;
    let (cursor_byte, line_start, line_end) = lsp_pos_to_byte_offset(src, line_0, char_0);

    // Strategy 1: Heal trailing `.` or `::` right at cursor by inserting dummy identifier `__zelo_cursor__`
    let before = safe_slice(src, line_start, cursor_byte);
    let trimmed = before.trim_end();
    if trimmed.ends_with('.') || trimmed.ends_with("::") {
        let mut healed = String::with_capacity(src.len() + 20);
        healed.push_str(safe_slice(src, 0, cursor_byte));
        healed.push_str("__zelo_cursor__");
        healed.push_str(safe_slice(src, cursor_byte, src.len()));
        if let Ok(ast) = parse_program(&healed) {
            return Some((healed, ast));
        }
        // Strategy 1b: unclosed call argument `foo(st.` -> `foo(st.__zelo_cursor__)`
        let mut healed_paren = String::with_capacity(src.len() + 24);
        healed_paren.push_str(safe_slice(src, 0, cursor_byte));
        healed_paren.push_str("__zelo_cursor__)");
        healed_paren.push_str(safe_slice(src, cursor_byte, src.len()));
        if let Ok(ast) = parse_program(&healed_paren) {
            return Some((healed_paren, ast));
        }
    }

    // Strategy 2: Replace only the active edited line with spaces of identical byte length
    // so byte offsets and line numbers of all surrounding declarations & statements stay exact!
    if line_end >= line_start && line_end <= src.len() {
        let mut blanked = String::with_capacity(src.len());
        blanked.push_str(safe_slice(src, 0, line_start));
        for _ in 0..(line_end - line_start) {
            blanked.push(' ');
        }
        blanked.push_str(safe_slice(src, line_end, src.len()));
        if let Ok(ast) = parse_program(&blanked) {
            return Some((blanked, ast));
        }
    }

    None
}

// -----------------------------------------------------------------------------
// Symbol & Type Resolution for Go-to-Definition and Dot Completion
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CursorSymbol {
    qualifier: Option<(String, char)>, // (name, '.' or ':')
    ident: String,
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn symbol_under_cursor(src: &str, line_0: u32, char_0: u32) -> Option<CursorSymbol> {
    let (cursor_byte, line_start, line_end) = lsp_pos_to_byte_offset(src, line_0, char_0);
    let line = safe_slice(src, line_start, line_end);
    let bytes = line.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let rel = cursor_byte.saturating_sub(line_start).min(bytes.len());

    let pos = if rel < bytes.len() && is_ident_byte(bytes[rel]) {
        rel
    } else if rel > 0 && is_ident_byte(bytes[rel - 1]) {
        rel - 1
    } else {
        return None;
    };

    let mut start = pos;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    let ident = String::from_utf8_lossy(&bytes[start..end]).to_string();
    if ident.is_empty() || ident.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
        return None;
    }

    // Inspect left of `start` for `<qual>.` or `<qual>::`
    let mut qualifier = None;
    if start >= 2 && bytes[start - 1] == b'.' && bytes[start - 2] != b'.' {
        let qend = start - 1;
        let mut qstart = qend;
        while qstart > 0 && is_ident_byte(bytes[qstart - 1]) {
            qstart -= 1;
        }
        if qstart < qend {
            let q = String::from_utf8_lossy(&bytes[qstart..qend]).to_string();
            qualifier = Some((q, '.'));
        }
    } else if start >= 3 && bytes[start - 1] == b':' && bytes[start - 2] == b':' {
        let qend = start - 2;
        let mut qstart = qend;
        while qstart > 0 && is_ident_byte(bytes[qstart - 1]) {
            qstart -= 1;
        }
        if qstart < qend {
            let q = String::from_utf8_lossy(&bytes[qstart..qend]).to_string();
            qualifier = Some((q, ':'));
        }
    }

    Some(CursorSymbol { qualifier, ident })
}

enum CompletionTrigger {
    Dot {
        chain: Vec<String>,
        partial: String,
    },
    DoubleColon {
        type_name: String,
        partial: String,
    },
}

fn parse_completion_prefix(before_cursor: &str) -> Option<CompletionTrigger> {
    let bytes = before_cursor.as_bytes();
    let mut idx = bytes.len();

    // 1. Trailing partial identifier after `.` or `::`
    while idx > 0 && is_ident_byte(bytes[idx - 1]) {
        idx -= 1;
    }
    let partial = String::from_utf8_lossy(&bytes[idx..]).to_string();

    // 2. Check for `::`
    if idx >= 2 && bytes[idx - 1] == b':' && bytes[idx - 2] == b':' {
        let tend = idx - 2;
        let mut tstart = tend;
        while tstart > 0 && is_ident_byte(bytes[tstart - 1]) {
            tstart -= 1;
        }
        if tstart < tend {
            let type_name = String::from_utf8_lossy(&bytes[tstart..tend]).to_string();
            return Some(CompletionTrigger::DoubleColon { type_name, partial });
        }
    }

    // 3. Check for single `.` (not `..`)
    if idx == 0 || bytes[idx - 1] != b'.' || (idx >= 2 && bytes[idx - 2] == b'.') {
        return None;
    }

    // Walk backwards collecting `<ident>` or `<ident>.<field>` chain (ignoring `[idx]` subscripts on slices/vecs)
    let mut cur = idx - 1;
    let mut rev_chain: Vec<String> = Vec::new();
    loop {
        // Optional subscript `arr[i].` -> skip balanced `[...]`
        if cur > 0 && bytes[cur - 1] == b']' {
            let mut depth = 1usize;
            cur -= 1;
            while cur > 0 && depth > 0 {
                cur -= 1;
                if bytes[cur] == b']' {
                    depth += 1;
                } else if bytes[cur] == b'[' {
                    depth -= 1;
                }
            }
        }
        let iend = cur;
        while cur > 0 && is_ident_byte(bytes[cur - 1]) {
            cur -= 1;
        }
        if cur == iend {
            break;
        }
        let seg = String::from_utf8_lossy(&bytes[cur..iend]).to_string();
        if seg.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            return None; // Float literal like `3.` or `3.14`
        }
        rev_chain.push(seg);
        if cur >= 2 && bytes[cur - 1] == b'.' && bytes[cur - 2] != b'.' {
            cur -= 1;
        } else {
            break;
        }
    }
    if rev_chain.is_empty() {
        return None;
    }
    rev_chain.reverse();
    Some(CompletionTrigger::Dot {
        chain: rev_chain,
        partial,
    })
}

#[derive(Default)]
struct LocalTypeEnv {
    vars: HashMap<String, TypeExpr>,
    type_param_bounds: HashMap<String, Vec<String>>,
}

fn unwrap_ref_type(ty: &TypeExpr) -> TypeExpr {
    match ty {
        TypeExpr::Ref { inner, .. } => unwrap_ref_type(inner),
        other => other.clone(),
    }
}

fn collect_local_types(
    ws: &LoadedWorkspace,
    raw_src: &str,
    cursor_byte: usize,
    line_0: u32,
) -> LocalTypeEnv {
    let mut env = LocalTypeEnv::default();

    // 1. Try AST-driven scope extraction on enclosing function or `impl` method
    let mut target_fn: Option<(&FnDecl, Option<TypeExpr>)> = None;
    for f in &ws.root_ast.functions {
        if f.span.start <= cursor_byte && cursor_byte <= f.span.end {
            target_fn = Some((f, None));
            break;
        }
    }
    if target_fn.is_none() {
        for im in &ws.root_ast.impls {
            let self_ty = parse_named_or_prim(&im.target_name, &im.target_type_args);
            for m in &im.methods {
                if m.span.start <= cursor_byte && cursor_byte <= m.span.end {
                    target_fn = Some((m, Some(self_ty)));
                    break;
                }
            }
            if target_fn.is_some() {
                break;
            }
        }
    }

    if let Some((f, self_ty_opt)) = target_fn {
        for (tp, bounds) in &f.type_param_bounds {
            env.type_param_bounds.insert(tp.clone(), bounds.clone());
        }
        if let Some(ref self_ty) = self_ty_opt {
            env.vars.insert("self".to_string(), self_ty.clone());
        }
        for p in &f.params {
            let mut pty = unwrap_ref_type(&p.ty);
            if let (TypeExpr::Named { name, .. }, Some(sty)) = (&pty, &self_ty_opt) {
                if name == "Self" {
                    pty = sty.clone();
                }
            }
            env.vars.insert(p.name.clone(), pty);
        }
        collect_block_types(&f.body, cursor_byte, ws, &mut env);
    }

    // 2. Fallback line/token scan in `raw_src` up to `line_0` in case blanking or syntax errors
    //    prevented enclosing function body from fully parsing
    fallback_scan_locals_from_text(raw_src, line_0, &mut env);

    env
}

fn collect_block_types(
    blk: &Block,
    cursor_byte: usize,
    ws: &LoadedWorkspace,
    env: &mut LocalTypeEnv,
) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let {
                name,
                ty,
                value,
                span,
                ..
            } => {
                if span.start <= cursor_byte {
                    if let Some(explicit) = ty {
                        env.vars.insert(name.clone(), unwrap_ref_type(explicit));
                    } else if let Some(inferred) = infer_expr_type(value, ws, env) {
                        env.vars.insert(name.clone(), unwrap_ref_type(&inferred));
                    }
                }
                collect_expr_nested_scopes(value, cursor_byte, ws, env);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                collect_expr_nested_scopes(cond, cursor_byte, ws, env);
                if then_block.span.start <= cursor_byte && cursor_byte <= then_block.span.end {
                    collect_block_types(then_block, cursor_byte, ws, env);
                }
                if let Some(eb) = else_block {
                    if eb.span.start <= cursor_byte && cursor_byte <= eb.span.end {
                        collect_block_types(eb, cursor_byte, ws, env);
                    }
                }
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_nested_scopes(cond, cursor_byte, ws, env);
                if body.span.start <= cursor_byte && cursor_byte <= body.span.end {
                    collect_block_types(body, cursor_byte, ws, env);
                }
            }
            Stmt::ForRange {
                var, body, span, ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    env.vars.insert(var.clone(), TypeExpr::I64);
                    collect_block_types(body, cursor_byte, ws, env);
                }
            }
            Stmt::ForEach {
                var,
                iter,
                body,
                span,
                ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if let Some(iter_ty) = infer_expr_type(iter, ws, env) {
                        let elem = match iter_ty {
                            TypeExpr::Vec(t) | TypeExpr::Slice(t) => *t,
                            other => other,
                        };
                        env.vars.insert(var.clone(), elem);
                    }
                    collect_block_types(body, cursor_byte, ws, env);
                }
            }
            Stmt::ForEachKV {
                key_var,
                val_var,
                iter,
                body,
                span,
                ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if let Some(TypeExpr::Map(k, v)) = infer_expr_type(iter, ws, env) {
                        env.vars.insert(key_var.clone(), *k);
                        env.vars.insert(val_var.clone(), *v);
                    }
                    collect_block_types(body, cursor_byte, ws, env);
                }
            }
            Stmt::GpuFor2D {
                row_var,
                col_var,
                body,
                span,
                ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    env.vars.insert(row_var.clone(), TypeExpr::I64);
                    env.vars.insert(col_var.clone(), TypeExpr::I64);
                    collect_block_types(body, cursor_byte, ws, env);
                }
            }
            Stmt::SharedTile { name, elem_ty, .. } => {
                env.vars
                    .insert(name.clone(), TypeExpr::Slice(Box::new(elem_ty.clone())));
            }
            Stmt::Assign { value, .. }
            | Stmt::Return {
                value: Some(value), ..
            }
            | Stmt::Assert { cond: value, .. }
            | Stmt::Expr(value) => {
                collect_expr_nested_scopes(value, cursor_byte, ws, env);
            }
            _ => {}
        }
    }
    if let Some(ref tail) = blk.tail_expr {
        collect_expr_nested_scopes(tail, cursor_byte, ws, env);
    }
}

fn collect_expr_nested_scopes(
    expr: &Expr,
    cursor_byte: usize,
    ws: &LoadedWorkspace,
    env: &mut LocalTypeEnv,
) {
    match &expr.kind {
        ExprKind::Match { scrutinee, arms } => {
            let scrut_ty = infer_expr_type(scrutinee, ws, env);
            for arm in arms {
                if arm.span.start <= cursor_byte && cursor_byte <= arm.span.end {
                    if let Pattern::Variant {
                        enum_name,
                        variant,
                        bindings,
                        ..
                    } = &arm.pattern
                    {
                        bind_variant_pattern(enum_name.as_deref(), variant, bindings, scrut_ty.as_ref(), ws, env);
                    }
                    collect_block_types(&arm.body, cursor_byte, ws, env);
                }
            }
        }
        ExprKind::Closure { params, body, .. } => {
            if body.span.start <= cursor_byte && cursor_byte <= body.span.end {
                for cp in params {
                    if let Some(ref ty) = cp.ty {
                        env.vars.insert(cp.name.clone(), unwrap_ref_type(ty));
                    }
                }
                collect_block_types(body, cursor_byte, ws, env);
            }
        }
        ExprKind::IfExpr {
            then_block,
            else_block,
            ..
        } => {
            if then_block.span.start <= cursor_byte && cursor_byte <= then_block.span.end {
                collect_block_types(then_block, cursor_byte, ws, env);
            }
            if else_block.span.start <= cursor_byte && cursor_byte <= else_block.span.end {
                collect_block_types(else_block, cursor_byte, ws, env);
            }
        }
        ExprKind::ParReduce { var, body, .. } => {
            if body.span.start <= cursor_byte && cursor_byte <= body.span.end {
                env.vars.insert(var.clone(), TypeExpr::I64);
                collect_block_types(body, cursor_byte, ws, env);
            }
        }
        _ => {}
    }
}

fn bind_variant_pattern(
    enum_name: Option<&str>,
    variant: &str,
    bindings: &[String],
    scrut_ty: Option<&TypeExpr>,
    ws: &LoadedWorkspace,
    env: &mut LocalTypeEnv,
) {
    let target_enum = enum_name.map(|s| s.to_string()).or_else(|| match scrut_ty? {
        TypeExpr::Named { name, .. } => Some(name.clone()),
        _ => None,
    });
    let type_args = match scrut_ty {
        Some(TypeExpr::Named { type_args, .. }) => type_args.as_slice(),
        _ => &[],
    };
    if let Some(ename) = target_enum {
        if let Some(ed) = ws.merged_ast.enums.iter().find(|e| e.name == ename) {
            if let Some(vd) = ed.variants.iter().find(|v| v.name == variant) {
                for (b, fty) in bindings.iter().zip(vd.fields.iter()) {
                    let sub = substitute_type_params(fty, &ed.type_params, type_args);
                    env.vars.insert(b.clone(), sub);
                }
            }
        }
    }
}

fn infer_expr_type(
    expr: &Expr,
    ws: &LoadedWorkspace,
    env: &LocalTypeEnv,
) -> Option<TypeExpr> {
    match &expr.kind {
        ExprKind::IntLit(_) => Some(TypeExpr::I64),
        ExprKind::FloatLit(_) => Some(TypeExpr::F64),
        ExprKind::BoolLit(_) => Some(TypeExpr::Bool),
        ExprKind::StrLit(_) | ExprKind::StrInterp { .. } => Some(TypeExpr::Str),
        ExprKind::Var(name) => env.vars.get(name).cloned().or_else(|| {
            ws.merged_ast
                .consts
                .iter()
                .find(|c| c.name == *name)
                .map(|c| c.ty.clone())
        }),
        ExprKind::Cast { ty, .. } => Some(ty.clone()),
        ExprKind::StructLit {
            name, type_args, ..
        } => Some(TypeExpr::Named {
            name: name.clone(),
            type_args: type_args.clone(),
        }),
        ExprKind::StaticCall {
            type_name,
            type_args,
            method,
            ..
        } => {
            if matches!(type_name.as_str(), "Ptr" | "MutPtr") && method == "null" {
                let elem = type_args.first().cloned().unwrap_or(TypeExpr::U8);
                return Some(TypeExpr::Named {
                    name: type_name.clone(),
                    type_args: vec![elem],
                });
            }
            if type_name == "Vec" {
                let elem = type_args.first().cloned().unwrap_or(TypeExpr::I64);
                return Some(TypeExpr::Vec(Box::new(elem)));
            }
            if type_name == "Map" {
                let k = type_args.first().cloned().unwrap_or(TypeExpr::I64);
                let v = type_args.get(1).cloned().unwrap_or(TypeExpr::I64);
                return Some(TypeExpr::Map(Box::new(k), Box::new(v)));
            }
            if ws.merged_ast.tables.iter().any(|t| t.name == *type_name) {
                return Some(TypeExpr::Named {
                    name: type_name.clone(),
                    type_args: Vec::new(),
                });
            }
            let self_ty = parse_named_or_prim(type_name, type_args);
            for im in &ws.merged_ast.impls {
                if im.target_name == *type_name {
                    if let Some(m) = im.methods.iter().find(|m| m.name == *method) {
                        let mut r = substitute_type_params(&m.ret_ty, &im.type_params, type_args);
                        if matches!(&r, TypeExpr::Named { name, .. } if name == "Self") {
                            r = self_ty;
                        }
                        return Some(r);
                    }
                }
            }
            Some(self_ty)
        }
        ExprKind::Slice { base, .. } => {
            let bty = infer_expr_type(base, ws, env)?;
            match unwrap_ref_type(&bty) {
                TypeExpr::Vec(elem) | TypeExpr::Slice(elem) => Some(TypeExpr::Slice(elem)),
                TypeExpr::Str => Some(TypeExpr::Str),
                _ => None,
            }
        }
        ExprKind::Index { base, .. } => {
            let bty = infer_expr_type(base, ws, env)?;
            match unwrap_ref_type(&bty) {
                TypeExpr::Vec(elem) | TypeExpr::Slice(elem) => Some(*elem),
                _ => None,
            }
        }
        ExprKind::Field { base, field } => {
            let bty = infer_expr_type(base, ws, env)?;
            resolve_field_type(&bty, field, ws)
        }
        ExprKind::Call {
            callee, type_args, ..
        } => {
            if let Some(f) = ws.merged_ast.functions.iter().find(|f| f.name == *callee) {
                return Some(substitute_type_params(
                    &f.ret_ty,
                    &f.type_params,
                    type_args,
                ));
            }
            if let Some(ef) = ws.merged_ast.extern_fns.iter().find(|ef| ef.name == *callee) {
                return Some(ef.ret_ty.clone());
            }
            None
        }
        ExprKind::MethodCall {
            receiver,
            method,
            args,
        } => {
            if let ExprKind::Var(alias) = &receiver.kind {
                if let Some(m) = ws.direct_modules.get(alias) {
                    if let Some(f) = m.ast.functions.iter().find(|f| f.name == *method) {
                        return Some(f.ret_ty.clone());
                    }
                    if let Some(ef) = m.ast.extern_fns.iter().find(|ef| ef.name == *method) {
                        return Some(ef.ret_ty.clone());
                    }
                }
                if let Some(spec) =
                    resolve_std_alias(&ws.root_ast, alias).or_else(|| find_std_module(alias))
                {
                    let full_name = format!("std_{}__{}", spec.name, method);
                    if let Ok(std_ast) = parse_program(spec.source) {
                        if let Some(f) = std_ast.functions.iter().find(|f| f.name == full_name) {
                            let mut inferred_targs = Vec::new();
                            if !f.type_params.is_empty() {
                                if let Some(first_arg) = args.first() {
                                    if let Some(aty) = infer_expr_type(&first_arg.expr, ws, env) {
                                        match unwrap_ref_type(&aty) {
                                            TypeExpr::Vec(e) | TypeExpr::Slice(e) => {
                                                inferred_targs.push(*e);
                                            }
                                            other => inferred_targs.push(other),
                                        }
                                    }
                                }
                            }
                            return Some(substitute_type_params(
                                &f.ret_ty,
                                &f.type_params,
                                &inferred_targs,
                            ));
                        }
                    }
                }
            }
            let rty = unwrap_ref_type(&infer_expr_type(receiver, ws, env)?);
            match (&rty, method.as_str()) {
                (_, "len") => Some(TypeExpr::I64),
                (TypeExpr::Vec(elem) | TypeExpr::Slice(elem), "as_ptr") => Some(TypeExpr::Named {
                    name: "Ptr".into(),
                    type_args: vec![(**elem).clone()],
                }),
                (TypeExpr::Vec(elem) | TypeExpr::Slice(elem), "as_mut_ptr") => {
                    Some(TypeExpr::Named {
                        name: "MutPtr".into(),
                        type_args: vec![(**elem).clone()],
                    })
                }
                (TypeExpr::Str, "as_ptr") => Some(TypeExpr::Named {
                    name: "Ptr".into(),
                    type_args: vec![TypeExpr::U8],
                }),
                (TypeExpr::Named { name, .. }, "is_null")
                    if matches!(name.as_str(), "Ptr" | "MutPtr") =>
                {
                    Some(TypeExpr::Bool)
                }
                (TypeExpr::Named { name, .. }, "addr")
                    if matches!(name.as_str(), "Ptr" | "MutPtr") =>
                {
                    Some(TypeExpr::I64)
                }
                (TypeExpr::Named { name, type_args }, "as_const") if name == "MutPtr" => {
                    Some(TypeExpr::Named {
                        name: "Ptr".into(),
                        type_args: type_args.clone(),
                    })
                }
                (TypeExpr::Map(_, v), "get_or") => Some((**v).clone()),
                (TypeExpr::Map(_, _), "contains" | "remove") => Some(TypeExpr::Bool),
                _ => {
                    let (tname, targs) = type_name_and_args(&rty);
                    for im in ws.merged_ast.impls.iter().chain(ws.std_impls.iter()) {
                        if im.target_name == tname {
                            if let Some(m) = im.methods.iter().find(|m| m.name == *method) {
                                let mut r =
                                    substitute_type_params(&m.ret_ty, &im.type_params, &targs);
                                if matches!(&r, TypeExpr::Named { name, .. } if name == "Self") {
                                    r = rty;
                                }
                                return Some(r);
                            }
                        }
                    }
                    None
                }
            }
        }
        ExprKind::IfExpr { then_block, .. } => then_block
            .tail_expr
            .as_ref()
            .and_then(|e| infer_expr_type(e, ws, env)),
        ExprKind::Match { arms, .. } => arms
            .first()
            .and_then(|a| a.body.tail_expr.as_ref())
            .and_then(|e| infer_expr_type(e, ws, env)),
        _ => None,
    }
}

fn fallback_scan_locals_from_text(src: &str, line_0: u32, env: &mut LocalTypeEnv) {
    // Lightweight line scanner above cursor in case body recovery skipped prior lines
    let max_line = (line_0 as usize) + 1;
    let lines: Vec<&str> = src.lines().take(max_line).collect();

    // Find nearest preceding `fn ` header and extract `param: Type` bindings
    for idx in (0..lines.len()).rev() {
        let trimmed = lines[idx].trim();
        if trimmed.starts_with("fn ") || trimmed.starts_with("pub fn ") {
            // Collect header lines up to `{`
            let mut header = String::new();
            for hline in &lines[idx..] {
                header.push_str(hline);
                header.push(' ');
                if hline.contains('{') {
                    break;
                }
            }
            let stub = format!("{} }}", header.split('{').next().unwrap_or(&header));
            if let Ok(stub_ast) = parse_program(&format!("{}{{}}", stub.trim_end_matches('}'))) {
                if let Some(f) = stub_ast.functions.first() {
                    for p in &f.params {
                        env.vars
                            .entry(p.name.clone())
                            .or_insert_with(|| unwrap_ref_type(&p.ty));
                    }
                }
            }
            // Scan `let` / `var` lines inside this function up to `line_0`
            for sline in &lines[idx + 1..] {
                let st = sline.trim();
                if st.starts_with("let ") || st.starts_with("var ") {
                    let wrapped = format!("fn __tmp() {{ {}\n}}", st);
                    if let Ok(wast) = parse_program(&wrapped) {
                        if let Some(wf) = wast.functions.first() {
                            if let Some(Stmt::Let {
                                name, ty, value, ..
                            }) = wf.body.stmts.first()
                            {
                                if !env.vars.contains_key(name) {
                                    if let Some(ety) = ty {
                                        env.vars.insert(name.clone(), unwrap_ref_type(ety));
                                    } else if let Some(ity) = simple_infer_standalone(value, env) {
                                        env.vars.insert(name.clone(), ity);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
    }
}

fn simple_infer_standalone(expr: &Expr, env: &LocalTypeEnv) -> Option<TypeExpr> {
    match &expr.kind {
        ExprKind::StructLit {
            name, type_args, ..
        } => Some(TypeExpr::Named {
            name: name.clone(),
            type_args: type_args.clone(),
        }),
        ExprKind::StaticCall {
            type_name,
            type_args,
            method,
            ..
        } => {
            if matches!(type_name.as_str(), "Ptr" | "MutPtr") && method == "null" {
                let elem = type_args.first().cloned().unwrap_or(TypeExpr::U8);
                return Some(TypeExpr::Named {
                    name: type_name.clone(),
                    type_args: vec![elem],
                });
            }
            if type_name == "Vec" {
                Some(TypeExpr::Vec(Box::new(
                    type_args.first().cloned().unwrap_or(TypeExpr::I64),
                )))
            } else if type_name == "Map" {
                Some(TypeExpr::Map(
                    Box::new(type_args.first().cloned().unwrap_or(TypeExpr::I64)),
                    Box::new(type_args.get(1).cloned().unwrap_or(TypeExpr::I64)),
                ))
            } else {
                Some(TypeExpr::Named {
                    name: type_name.clone(),
                    type_args: type_args.clone(),
                })
            }
        }
        ExprKind::Slice { base, .. } => {
            if let ExprKind::Var(v) = &base.kind {
                if let Some(TypeExpr::Vec(e) | TypeExpr::Slice(e)) = env.vars.get(v) {
                    return Some(TypeExpr::Slice(e.clone()));
                }
            }
            None
        }
        _ => None,
    }
}

fn resolve_chain_type(
    chain: &[&str],
    env: &LocalTypeEnv,
    ws: &LoadedWorkspace,
) -> Option<TypeExpr> {
    let first = *chain.first()?;
    let mut cur = unwrap_ref_type(env.vars.get(first)?);
    for field in &chain[1..] {
        cur = unwrap_ref_type(&resolve_field_type(&cur, field, ws)?);
    }
    Some(cur)
}

fn resolve_field_type(base_ty: &TypeExpr, field: &str, ws: &LoadedWorkspace) -> Option<TypeExpr> {
    match unwrap_ref_type(base_ty) {
        TypeExpr::Named { name, type_args } => {
            if let Some(tbl) = ws.merged_ast.tables.iter().find(|t| t.name == name) {
                if let Some(col) = tbl.columns.iter().find(|c| c.name == field) {
                    return Some(TypeExpr::Slice(Box::new(col.ty.clone())));
                }
            }
            if let Some(st) = ws
                .merged_ast
                .structs
                .iter()
                .chain(ws.std_structs.iter())
                .find(|s| s.name == name)
            {
                if let Some(fld) = st.fields.iter().find(|f| f.name == field) {
                    return Some(substitute_type_params(&fld.ty, &st.type_params, &type_args));
                }
            }
            None
        }
        _ => None,
    }
}

fn build_type_dot_completions(
    ty: &TypeExpr,
    ws: &LoadedWorkspace,
    partial: &str,
    items: &mut Vec<String>,
) {
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_unique = |label: &str, kind: u32, detail: &str| {
        if label.starts_with(partial) && seen.insert(label.to_string()) {
            items.push(format_completion_item(label, kind, detail));
        }
    };

    let clean_ty = unwrap_ref_type(ty);
    match &clean_ty {
        TypeExpr::Vec(elem) => {
            let et = format_type(elem);
            push_unique("len", 2, "fn(self) -> i64");
            push_unique("push", 2, &format!("fn(mut self, value: {}) -> void", et));
            push_unique("as_ptr", 2, &format!("fn(self) -> Ptr<{}> with ffi", et));
            push_unique(
                "as_mut_ptr",
                2,
                &format!("fn(mut self) -> MutPtr<{}> with ffi", et),
            );
            push_unique("iter", 2, &format!("fn(self) -> Stream<{}> (fused zero-alloc)", et));
            push_unique("map", 2, "fn(self, f: |x| -> y) -> Stream<y>");
            push_unique("filter", 2, "fn(self, pred: |x| -> bool) -> Stream<T>");
            push_unique("skip", 2, "fn(self, n: i64) -> Stream<T>");
            push_unique("take", 2, "fn(self, n: i64) -> Stream<T>");
            push_unique("enumerate", 2, "fn(self) -> Stream<(i64, T)>");
            push_unique("inspect", 2, "fn(self, f: |x| -> void) -> Stream<T>");
            push_unique("fold", 2, "fn(self, init: U, f: |acc, x| -> U) -> U");
            push_unique("sum", 2, &format!("fn(self) -> {}", et));
            push_unique("count", 2, "fn(self) -> i64");
            push_unique("min_or", 2, &format!("fn(self, default: {}) -> {}", et, et));
            push_unique("max_or", 2, &format!("fn(self, default: {}) -> {}", et, et));
            push_unique("any", 2, "fn(self, pred: |x| -> bool) -> bool");
            push_unique("all", 2, "fn(self, pred: |x| -> bool) -> bool");
            push_unique("for_each", 2, "fn(self, f: |x| -> void) -> void");
            push_unique("collect", 2, &format!("fn(self) -> Vec<{}>", et));
            push_unique("par_sum", 2, &format!("fn(self) -> {} (multi-core)", et));
            push_unique("par_count", 2, "fn(self, pred: |x| -> bool) -> i64 (multi-core)");
            push_unique("par_min", 2, &format!("fn(self, default: {}) -> {} (multi-core)", et, et));
            push_unique("par_max", 2, &format!("fn(self, default: {}) -> {} (multi-core)", et, et));
        }
        TypeExpr::Slice(elem) => {
            let et = format_type(elem);
            push_unique("len", 2, "fn(self) -> i64");
            push_unique("as_ptr", 2, &format!("fn(self) -> Ptr<{}> with ffi", et));
            push_unique(
                "as_mut_ptr",
                2,
                &format!("fn(mut self) -> MutPtr<{}> with ffi", et),
            );
            push_unique("iter", 2, &format!("fn(self) -> Stream<{}> (fused zero-alloc)", et));
            push_unique("map", 2, "fn(self, f: |x| -> y) -> Stream<y>");
            push_unique("filter", 2, "fn(self, pred: |x| -> bool) -> Stream<T>");
            push_unique("skip", 2, "fn(self, n: i64) -> Stream<T>");
            push_unique("take", 2, "fn(self, n: i64) -> Stream<T>");
            push_unique("enumerate", 2, "fn(self) -> Stream<(i64, T)>");
            push_unique("inspect", 2, "fn(self, f: |x| -> void) -> Stream<T>");
            push_unique("fold", 2, "fn(self, init: U, f: |acc, x| -> U) -> U");
            push_unique("sum", 2, &format!("fn(self) -> {}", et));
            push_unique("count", 2, "fn(self) -> i64");
            push_unique("min_or", 2, &format!("fn(self, default: {}) -> {}", et, et));
            push_unique("max_or", 2, &format!("fn(self, default: {}) -> {}", et, et));
            push_unique("any", 2, "fn(self, pred: |x| -> bool) -> bool");
            push_unique("all", 2, "fn(self, pred: |x| -> bool) -> bool");
            push_unique("for_each", 2, "fn(self, f: |x| -> void) -> void");
            push_unique("collect", 2, &format!("fn(self) -> Vec<{}>", et));
            push_unique("par_sum", 2, &format!("fn(self) -> {} (multi-core)", et));
            push_unique("par_count", 2, "fn(self, pred: |x| -> bool) -> i64 (multi-core)");
            push_unique("par_min", 2, &format!("fn(self, default: {}) -> {} (multi-core)", et, et));
            push_unique("par_max", 2, &format!("fn(self, default: {}) -> {} (multi-core)", et, et));
        }
        TypeExpr::Map(k, v) => {
            let kt = format_type(k);
            let vt = format_type(v);
            push_unique("len", 2, "fn(self) -> i64");
            push_unique(
                "insert",
                2,
                &format!("fn(self, key: {}, value: {}) -> void", kt, vt),
            );
            push_unique(
                "set",
                2,
                &format!("fn(self, key: {}, value: {}) -> void", kt, vt),
            );
            push_unique(
                "get_or",
                2,
                &format!("fn(self, key: {}, default: {}) -> {}", kt, vt, vt),
            );
            push_unique("contains", 2, &format!("fn(self, key: {}) -> bool", kt));
            push_unique("remove", 2, &format!("fn(self, key: {}) -> bool", kt));
        }
        TypeExpr::Str => {
            push_unique("len", 2, "fn(self) -> i64");
            push_unique("as_ptr", 2, "fn(self) -> Ptr<u8> with ffi");
            push_unique("bytes", 2, "fn(self) -> Stream<i64> (fused byte stream)");
            push_unique("map", 2, "fn(self, f: |b: i64| -> y) -> Stream<y>");
            push_unique("filter", 2, "fn(self, pred: |b: i64| -> bool) -> Stream<i64>");
            push_unique("count", 2, "fn(self) -> i64");
            push_unique("any", 2, "fn(self, pred: |b: i64| -> bool) -> bool");
            push_unique("all", 2, "fn(self, pred: |b: i64| -> bool) -> bool");
        }
        TypeExpr::Named { name, type_args } => {
            if matches!(name.as_str(), "Ptr" | "MutPtr") {
                push_unique("is_null", 2, "fn(self) -> bool");
                push_unique("addr", 2, "fn(self) -> i64");
                if name == "MutPtr" {
                    let et = type_args
                        .first()
                        .map(format_type)
                        .unwrap_or_else(|| "u8".into());
                    push_unique("as_const", 2, &format!("fn(self) -> Ptr<{}>", et));
                }
            }
            if let Some(tbl) = ws.merged_ast.tables.iter().find(|t| t.name == *name) {
                for col in &tbl.columns {
                    push_unique(
                        &col.name,
                        5,
                        &format!("column: {} (SoA)", format_type(&col.ty)),
                    );
                }
                let push_cols: Vec<String> = tbl
                    .columns
                    .iter()
                    .map(|c| format!("{}: {}", c.name, format_type(&c.ty)))
                    .collect();
                push_unique("len", 2, "fn(self) -> i64");
                push_unique(
                    "push",
                    2,
                    &format!("fn(mut self, {}) -> void", push_cols.join(", ")),
                );
            } else if let Some(st) = ws
                .merged_ast
                .structs
                .iter()
                .chain(ws.std_structs.iter())
                .find(|s| s.name == *name)
            {
                for fld in &st.fields {
                    let fty = substitute_type_params(&fld.ty, &st.type_params, type_args);
                    push_unique(&fld.name, 5, &format!("field: {}", format_type(&fty)));
                }
            }
        }
        _ => {}
    }

    // Attach all matching `impl` instance methods for `clean_ty` (works on structs, Vec, Slice, Map, primitives, enums)
    let (target_name, target_args) = type_name_and_args(&clean_ty);
    for im in ws.merged_ast.impls.iter().chain(ws.std_impls.iter()) {
        if im.target_name == target_name && impl_matches_type_args(im, &target_args) {
            for m in &im.methods {
                if m.params.first().is_some_and(|p| p.name == "self") {
                    push_unique(&m.name, 2, &format_fn_sig(m));
                }
            }
        }
    }
}

fn impl_matches_type_args(im: &ImplDecl, concrete_args: &[TypeExpr]) -> bool {
    if im.target_type_args.is_empty() || concrete_args.is_empty() {
        return true;
    }
    if im.target_type_args.len() != concrete_args.len() {
        return false;
    }
    for (pat, arg) in im.target_type_args.iter().zip(concrete_args.iter()) {
        if let TypeExpr::Named { name, .. } = pat {
            if im.type_params.contains(name) {
                continue;
            }
        }
        if pat != arg {
            return false;
        }
    }
    true
}

fn parse_named_or_prim(name: &str, type_args: &[TypeExpr]) -> TypeExpr {
    match name {
        "i64" => TypeExpr::I64,
        "i32" => TypeExpr::I32,
        "u64" => TypeExpr::U64,
        "u32" => TypeExpr::U32,
        "u8" => TypeExpr::U8,
        "f64" => TypeExpr::F64,
        "f32" => TypeExpr::F32,
        "f16" => TypeExpr::F16,
        "bool" => TypeExpr::Bool,
        "str" => TypeExpr::Str,
        "Vec" => TypeExpr::Vec(Box::new(
            type_args.first().cloned().unwrap_or(TypeExpr::I64),
        )),
        "Slice" => TypeExpr::Slice(Box::new(
            type_args.first().cloned().unwrap_or(TypeExpr::I64),
        )),
        "Map" => TypeExpr::Map(
            Box::new(type_args.first().cloned().unwrap_or(TypeExpr::I64)),
            Box::new(type_args.get(1).cloned().unwrap_or(TypeExpr::I64)),
        ),
        other => TypeExpr::Named {
            name: other.to_string(),
            type_args: type_args.to_vec(),
        },
    }
}

fn type_name_and_args(ty: &TypeExpr) -> (String, Vec<TypeExpr>) {
    match ty {
        TypeExpr::I64 => ("i64".into(), Vec::new()),
        TypeExpr::I32 => ("i32".into(), Vec::new()),
        TypeExpr::U64 => ("u64".into(), Vec::new()),
        TypeExpr::U32 => ("u32".into(), Vec::new()),
        TypeExpr::U8 => ("u8".into(), Vec::new()),
        TypeExpr::F64 => ("f64".into(), Vec::new()),
        TypeExpr::F32 => ("f32".into(), Vec::new()),
        TypeExpr::F16 => ("f16".into(), Vec::new()),
        TypeExpr::Bool => ("bool".into(), Vec::new()),
        TypeExpr::Str => ("str".into(), Vec::new()),
        TypeExpr::Void => ("void".into(), Vec::new()),
        TypeExpr::Vec(inner) => ("Vec".into(), vec![(**inner).clone()]),
        TypeExpr::Slice(inner) => ("Slice".into(), vec![(**inner).clone()]),
        TypeExpr::Map(k, v) => ("Map".into(), vec![(**k).clone(), (**v).clone()]),
        TypeExpr::Ref { inner, .. } => type_name_and_args(inner),
        TypeExpr::Fn { .. } => ("fn".into(), Vec::new()),
        TypeExpr::Named { name, type_args } => (name.clone(), type_args.clone()),
    }
}

fn substitute_type_params(ty: &TypeExpr, params: &[String], args: &[TypeExpr]) -> TypeExpr {
    if params.is_empty() || args.is_empty() {
        return ty.clone();
    }
    match ty {
        TypeExpr::Named { name, type_args } => {
            if type_args.is_empty() {
                if let Some(idx) = params.iter().position(|p| p == name) {
                    if let Some(arg) = args.get(idx) {
                        return arg.clone();
                    }
                }
            }
            TypeExpr::Named {
                name: name.clone(),
                type_args: type_args
                    .iter()
                    .map(|a| substitute_type_params(a, params, args))
                    .collect(),
            }
        }
        TypeExpr::Vec(inner) => {
            TypeExpr::Vec(Box::new(substitute_type_params(inner, params, args)))
        }
        TypeExpr::Slice(inner) => {
            TypeExpr::Slice(Box::new(substitute_type_params(inner, params, args)))
        }
        TypeExpr::Map(k, v) => TypeExpr::Map(
            Box::new(substitute_type_params(k, params, args)),
            Box::new(substitute_type_params(v, params, args)),
        ),
        TypeExpr::Ref { inner, is_mut } => TypeExpr::Ref {
            inner: Box::new(substitute_type_params(inner, params, args)),
            is_mut: *is_mut,
        },
        other => other.clone(),
    }
}

fn resolve_std_alias<'a>(
    prog: &Program,
    alias: &str,
) -> Option<&'static zelo_syntax::StdModuleSpec> {
    for imp in &prog.imports {
        if imp.local_path.is_none() && imp.path.len() >= 2 && imp.path[0] == "std" {
            let mod_name = &imp.path[1];
            let eff_alias = imp.alias.as_deref().unwrap_or(mod_name.as_str());
            if eff_alias == alias {
                return find_std_module(mod_name);
            }
        }
    }
    None
}

// -----------------------------------------------------------------------------
// Declaration Lookup Helpers for `textDocument/definition`
// -----------------------------------------------------------------------------

fn find_decl_in_program(prog: &Program, name: &str) -> Option<(Span, &'static str)> {
    for f in &prog.functions {
        if f.name == name {
            return Some((f.span, "fn"));
        }
    }
    for ef in &prog.extern_fns {
        if ef.name == name {
            return Some((ef.span, "extern fn"));
        }
    }
    for t in &prog.tables {
        if t.name == name {
            return Some((t.span, "table"));
        }
    }
    for s in &prog.structs {
        if s.name == name {
            return Some((s.span, "struct"));
        }
    }
    for e in &prog.enums {
        if e.name == name {
            return Some((e.span, "enum"));
        }
    }
    for tr in &prog.traits {
        if tr.name == name {
            return Some((tr.span, "trait"));
        }
    }
    for c in &prog.consts {
        if c.name == name {
            return Some((c.span, "const"));
        }
    }
    None
}

fn find_member_definition(
    root_uri: &str,
    root_src: &str,
    ws: &LoadedWorkspace,
    rec_ty: &TypeExpr,
    member: &str,
) -> Option<String> {
    let (tname, targs) = type_name_and_args(&unwrap_ref_type(rec_ty));
    let search_in = |uri: &str, src: &str, prog: &Program| -> Option<String> {
        for tbl in &prog.tables {
            if tbl.name == tname {
                if let Some(col) = tbl.columns.iter().find(|c| c.name == member) {
                    let (s, e) = exact_decl_ident_range(src, col.span, member);
                    return Some(format_location(uri, s, e));
                }
            }
        }
        for st in &prog.structs {
            if st.name == tname {
                if let Some(fld) = st.fields.iter().find(|f| f.name == member) {
                    let (s, e) = exact_decl_ident_range(src, fld.span, member);
                    return Some(format_location(uri, s, e));
                }
            }
        }
        for im in &prog.impls {
            if im.target_name == tname && impl_matches_type_args(im, &targs) {
                if let Some(m) = im.methods.iter().find(|m| m.name == member) {
                    let (s, e) = exact_decl_ident_range(src, m.span, member);
                    return Some(format_location(uri, s, e));
                }
            }
        }
        None
    };

    if let Some(loc) = search_in(root_uri, root_src, &ws.root_ast) {
        return Some(loc);
    }
    for m in &ws.all_modules {
        if let Some(loc) = search_in(&m.uri, &m.src, &m.ast) {
            return Some(loc);
        }
    }
    None
}

fn find_static_member_definition(
    root_uri: &str,
    root_src: &str,
    ws: &LoadedWorkspace,
    type_name: &str,
    member: &str,
) -> Option<String> {
    let search_in = |uri: &str, src: &str, prog: &Program| -> Option<String> {
        for en in &prog.enums {
            if en.name == type_name {
                if let Some(v) = en.variants.iter().find(|v| v.name == member) {
                    let (s, e) = exact_decl_ident_range(src, v.span, member);
                    return Some(format_location(uri, s, e));
                }
            }
        }
        for im in &prog.impls {
            if im.target_name == type_name {
                if let Some(m) = im.methods.iter().find(|m| m.name == member) {
                    let (s, e) = exact_decl_ident_range(src, m.span, member);
                    return Some(format_location(uri, s, e));
                }
            }
        }
        for tr in &prog.traits {
            if tr.name == type_name {
                if let Some(m) = tr.methods.iter().find(|m| m.name == member) {
                    let (s, e) = exact_decl_ident_range(src, m.span, member);
                    return Some(format_location(uri, s, e));
                }
            }
        }
        None
    };

    if let Some(loc) = search_in(root_uri, root_src, &ws.root_ast) {
        return Some(loc);
    }
    for m in &ws.all_modules {
        if let Some(loc) = search_in(&m.uri, &m.src, &m.ast) {
            return Some(loc);
        }
    }
    None
}

fn find_enclosing_local_span(prog: &Program, cursor_byte: usize, ident: &str) -> Option<Span> {
    let check_fn = |f: &FnDecl| -> Option<Span> {
        for p in &f.params {
            if p.name == ident {
                return Some(p.span);
            }
        }
        find_local_in_block(&f.body, cursor_byte, ident)
    };
    for f in &prog.functions {
        if f.span.start <= cursor_byte && cursor_byte <= f.span.end {
            return check_fn(f);
        }
    }
    for im in &prog.impls {
        for m in &im.methods {
            if m.span.start <= cursor_byte && cursor_byte <= m.span.end {
                return check_fn(m);
            }
        }
    }
    None
}

fn find_local_in_block(blk: &Block, cursor_byte: usize, ident: &str) -> Option<Span> {
    let mut best: Option<Span> = None;
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, span, .. } if name == ident && span.start <= cursor_byte => {
                best = Some(*span);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if then_block.span.start <= cursor_byte && cursor_byte <= then_block.span.end {
                    if let Some(sp) = find_local_in_block(then_block, cursor_byte, ident) {
                        best = Some(sp);
                    }
                }
                if let Some(eb) = else_block {
                    if eb.span.start <= cursor_byte && cursor_byte <= eb.span.end {
                        if let Some(sp) = find_local_in_block(eb, cursor_byte, ident) {
                            best = Some(sp);
                        }
                    }
                }
            }
            Stmt::While { body, .. } => {
                if body.span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if let Some(sp) = find_local_in_block(body, cursor_byte, ident) {
                        best = Some(sp);
                    }
                }
            }
            Stmt::ForRange {
                var, body, span, ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if var == ident {
                        best = Some(*span);
                    }
                    if let Some(sp) = find_local_in_block(body, cursor_byte, ident) {
                        best = Some(sp);
                    }
                }
            }
            Stmt::ForEach {
                var, body, span, ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if var == ident {
                        best = Some(*span);
                    }
                    if let Some(sp) = find_local_in_block(body, cursor_byte, ident) {
                        best = Some(sp);
                    }
                }
            }
            Stmt::ForEachKV {
                key_var,
                val_var,
                body,
                span,
                ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if key_var == ident || val_var == ident {
                        best = Some(*span);
                    }
                    if let Some(sp) = find_local_in_block(body, cursor_byte, ident) {
                        best = Some(sp);
                    }
                }
            }
            Stmt::GpuFor2D {
                row_var,
                col_var,
                body,
                span,
                ..
            } => {
                if span.start <= cursor_byte && cursor_byte <= body.span.end {
                    if row_var == ident || col_var == ident {
                        best = Some(*span);
                    }
                    if let Some(sp) = find_local_in_block(body, cursor_byte, ident) {
                        best = Some(sp);
                    }
                }
            }
            _ => {}
        }
    }
    best
}

fn exact_decl_ident_range(src: &str, decl_span: Span, ident: &str) -> ((u32, u32), (u32, u32)) {
    let slice_start = clamp_char_boundary(src, decl_span.start);
    let search_end = decl_span
        .end
        .max(decl_span.start.saturating_add(ident.len() + 32))
        .min(src.len());
    let slice_end = clamp_char_boundary(src, search_end.max(slice_start));
    let snippet = &src[slice_start..slice_end];
    if let Ok(toks) = tokenize(snippet) {
        for tok in toks {
            if let TokenKind::Ident(ref s) = tok.kind {
                if s == ident {
                    let abs_start = slice_start + tok.span.start;
                    let abs_end = slice_start + tok.span.end;
                    let sp = Span::new(abs_start, abs_end, 0, 0);
                    return span_to_lsp_range(src, sp);
                }
            }
        }
    }
    span_to_lsp_range(src, decl_span)
}

fn format_location(uri: &str, start: (u32, u32), end: (u32, u32)) -> String {
    format!(
        "{{\"uri\":\"{}\",\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}}}}",
        escape_json(uri),
        start.0,
        start.1,
        end.0,
        end.1
    )
}

fn format_completion_item(label: &str, kind: u32, detail: &str) -> String {
    format!(
        "{{\"label\":\"{}\",\"kind\":{},\"detail\":\"{}\"}}",
        escape_json(label),
        kind,
        escape_json(detail)
    )
}

fn format_type(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::I64 => "i64".into(),
        TypeExpr::I32 => "i32".into(),
        TypeExpr::U64 => "u64".into(),
        TypeExpr::U32 => "u32".into(),
        TypeExpr::U8 => "u8".into(),
        TypeExpr::F64 => "f64".into(),
        TypeExpr::F32 => "f32".into(),
        TypeExpr::F16 => "f16".into(),
        TypeExpr::Bool => "bool".into(),
        TypeExpr::Str => "str".into(),
        TypeExpr::Void => "void".into(),
        TypeExpr::Vec(t) => format!("Vec<{}>", format_type(t)),
        TypeExpr::Slice(t) => format!("Slice<{}>", format_type(t)),
        TypeExpr::Map(k, v) => format!("Map<{}, {}>", format_type(k), format_type(v)),
        TypeExpr::Ref { inner, is_mut } => {
            if *is_mut {
                format!("mut {}", format_type(inner))
            } else {
                format!("ref {}", format_type(inner))
            }
        }
        TypeExpr::Fn { params, ret } => {
            let ps: Vec<String> = params.iter().map(format_type).collect();
            format!("fn({}) -> {}", ps.join(", "), format_type(ret))
        }
        TypeExpr::Named { name, type_args } => {
            if type_args.is_empty() {
                name.clone()
            } else {
                let args: Vec<String> = type_args.iter().map(format_type).collect();
                format!("{}<{}>", name, args.join(", "))
            }
        }
    }
}

fn format_fn_sig(f: &FnDecl) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            if p.name == "self" {
                match p.mode {
                    ParamMode::Mut => "mut self".to_string(),
                    ParamMode::Ref => "ref self".to_string(),
                    ParamMode::Take => "take self".to_string(),
                    ParamMode::Read => "self".to_string(),
                }
            } else {
                let prefix = match p.mode {
                    ParamMode::Mut => "mut ",
                    ParamMode::Ref => "ref ",
                    ParamMode::Take => "take ",
                    ParamMode::Read => "",
                };
                format!("{}{}: {}", prefix, p.name, format_type(&p.ty))
            }
        })
        .collect();
    let eff = if f.effects.is_empty() {
        String::new()
    } else {
        format!(" with {}", f.effects.join(", "))
    };
    format!("fn({}) -> {}{}", params.join(", "), format_type(&f.ret_ty), eff)
}

fn format_extern_fn_sig(ef: &ExternFnDecl) -> String {
    let params: Vec<String> = ef
        .params
        .iter()
        .map(|p| {
            let prefix = match p.mode {
                ParamMode::Mut => "mut ",
                ParamMode::Ref => "ref ",
                ParamMode::Take => "take ",
                ParamMode::Read => "",
            };
            format!("{}{}: {}", prefix, p.name, format_type(&p.ty))
        })
        .collect();
    let eff = if ef.effects.is_empty() {
        String::new()
    } else {
        format!(" with {}", ef.effects.join(", "))
    };
    format!(
        "extern \"{}\" fn({}) -> {}{}",
        ef.abi,
        params.join(", "),
        format_type(&ef.ret_ty),
        eff
    )
}

fn collect_imported_std_structs(prog: &Program) -> (Vec<StructDecl>, Vec<ImplDecl>) {
    let mut structs = Vec::new();
    let mut impls = Vec::new();
    let mut seen = HashSet::new();
    for imp in &prog.imports {
        if imp.local_path.is_none() && imp.path.len() >= 2 && imp.path[0] == "std" {
            let mod_name = &imp.path[1];
            if seen.insert(mod_name.clone()) {
                if let Some(spec) = find_std_module(mod_name) {
                    if let Ok(std_ast) = parse_program(spec.source) {
                        for st in std_ast.structs {
                            if !structs.iter().any(|x: &StructDecl| x.name == st.name) {
                                structs.push(st);
                            }
                        }
                        impls.extend(std_ast.impls);
                    }
                }
            }
        }
    }
    (structs, impls)
}

fn build_document_symbols(src: &str) -> Vec<String> {
    let Some((_, ast)) = parse_with_recovery(src, None) else {
        return Vec::new();
    };
    let mut syms = Vec::new();
    let push_sym = |syms: &mut Vec<String>, name: &str, kind: u32, detail: &str, span: Span| {
        let ((sl, sc), (el, ec)) = span_to_lsp_range(src, span);
        let (sel_s, sel_e) = exact_decl_ident_range(src, span, name);
        syms.push(format!(
            "{{\"name\":\"{}\",\"kind\":{},\"detail\":\"{}\",\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}},\"selectionRange\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}}}}",
            escape_json(name),
            kind,
            escape_json(detail),
            sl,
            sc,
            el,
            ec,
            sel_s.0,
            sel_s.1,
            sel_e.0,
            sel_e.1
        ));
    };
    for t in &ast.tables {
        push_sym(&mut syms, &t.name, 23, "table (SoA)", t.span);
    }
    for s in &ast.structs {
        push_sym(&mut syms, &s.name, 23, "struct", s.span);
    }
    for e in &ast.enums {
        push_sym(&mut syms, &e.name, 10, "enum", e.span);
    }
    for tr in &ast.traits {
        push_sym(&mut syms, &tr.name, 11, "trait", tr.span);
    }
    for eff in &ast.effects {
        push_sym(&mut syms, &eff.name, 11, "effect", eff.span);
    }
    for c in &ast.consts {
        push_sym(
            &mut syms,
            &c.name,
            14,
            &format!("const {}", format_type(&c.ty)),
            c.span,
        );
    }
    for ef in &ast.extern_fns {
        push_sym(
            &mut syms,
            &ef.name,
            12,
            &format!("extern \"{}\" fn -> {}", ef.abi, format_type(&ef.ret_ty)),
            ef.span,
        );
    }
    for f in &ast.functions {
        push_sym(
            &mut syms,
            &f.name,
            12,
            &format!("fn -> {}", format_type(&f.ret_ty)),
            f.span,
        );
    }
    syms
}

// -----------------------------------------------------------------------------
// Sandbox & AST Splicing Helpers (mirrors `zelo_syntax::loader`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct LspDepSandbox {
    name: String,
    raw_dir: PathBuf,
    canon_dir: Option<PathBuf>,
    allow_caps: Vec<String>,
}

#[derive(Debug, Clone)]
struct LspSandbox {
    pkg_name: String,
    root_caps: Option<Vec<String>>,
    deps: Vec<LspDepSandbox>,
}

impl LspSandbox {
    fn dep_for_file(&self, canon_file: &Path) -> Option<&LspDepSandbox> {
        self.deps.iter().find(|dep| {
            dep.canon_dir
                .as_ref()
                .is_some_and(|cd| canon_file == cd || canon_file.starts_with(cd))
        })
    }

    fn tag_for_file(&self, canon_file: &Path) -> (Option<String>, Option<Vec<String>>) {
        if let Some(dep) = self.dep_for_file(canon_file) {
            return (Some(dep.name.clone()), Some(dep.allow_caps.clone()));
        }
        (Some(self.pkg_name.clone()), self.root_caps.clone())
    }

    fn find_dep(&self, dep_name: &str) -> Option<&LspDepSandbox> {
        self.deps.iter().find(|d| d.name == dep_name)
    }

    fn resolve_dep_entry(&self, dep_name: &str) -> Option<PathBuf> {
        let dep = self.find_dep(dep_name)?;
        let base = dep.canon_dir.as_ref().unwrap_or(&dep.raw_dir);
        if base.is_file() {
            return Some(base.clone());
        }
        for rel in [
            "src/lib.zl".to_string(),
            "src/main.zl".to_string(),
            "lib.zl".to_string(),
            "mod.zl".to_string(),
            format!("{}.zl", dep_name),
        ] {
            let cand = base.join(&rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
        None
    }
}

fn discover_lsp_sandbox(entry_path: &Path) -> Result<Option<LspSandbox>, Vec<Diagnostic>> {
    let start = normalize_path_key(entry_path);
    let mut cur = start.parent();
    while let Some(dir) = cur {
        let manifest_path = dir.join("zelo.toml");
        if manifest_path.is_file() {
            let text = fs::read_to_string(&manifest_path).map_err(|e| {
                vec![Diagnostic::error(
                    "E0223",
                    format!("failed to read `{}`: {}", manifest_path.display(), e),
                    Span::default(),
                )]
            })?;
            let parsed =
                parse_zelo_manifest_str(&text, &manifest_path.display().to_string()).map_err(
                    |msg| vec![Diagnostic::error("E0223", msg, Span::default())],
                )?;
            let pkg_name = if parsed.name.is_empty() {
                dir.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("root")
                    .to_string()
            } else {
                parsed.name
            };
            let mut deps = Vec::new();
            for d in parsed.deps {
                let raw_dir = dir.join(&d.path);
                let canon_dir = fs::canonicalize(&raw_dir).ok();
                deps.push(LspDepSandbox {
                    name: d.name,
                    raw_dir,
                    canon_dir,
                    allow_caps: d.allow_caps,
                });
            }
            return Ok(Some(LspSandbox {
                pkg_name,
                root_caps: parsed.capabilities,
                deps,
            }));
        }
        cur = dir.parent();
    }
    Ok(None)
}

fn tag_program_sandbox(
    prog: &mut Program,
    origin: Option<String>,
    allowed_caps: Option<Vec<String>>,
) {
    for f in &mut prog.functions {
        if f.package_origin.is_none() {
            f.package_origin = origin.clone();
            f.allowed_caps = allowed_caps.clone();
        }
    }
    for im in &mut prog.impls {
        for m in &mut im.methods {
            if m.package_origin.is_none() {
                m.package_origin = origin.clone();
                m.allowed_caps = allowed_caps.clone();
            }
        }
    }
    for tr in &mut prog.traits {
        if tr.package_origin.is_none() {
            tr.package_origin = origin.clone();
            tr.allowed_caps = allowed_caps.clone();
        }
    }
    for ef in &mut prog.extern_fns {
        if ef.package_origin.is_none() {
            ef.package_origin = origin.clone();
            ef.allowed_caps = allowed_caps.clone();
        }
    }
}

fn find_module_file_with_docs(
    base_dir: &Path,
    rel: &str,
    open_docs: &HashMap<PathBuf, (String, String)>,
) -> Option<PathBuf> {
    let candidates = [
        base_dir.join(rel),
        base_dir.join(format!("{}.zl", rel)),
        base_dir.join(rel).join("mod.zl"),
    ];
    for cand in &candidates {
        let key = normalize_path_key(cand);
        if open_docs.contains_key(&key) || cand.is_file() {
            return Some(cand.clone());
        }
    }
    None
}

fn sanitize_mod_prefix(path: &Path) -> String {
    let canon = normalize_path_key(path);
    let stem = canon
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mod");
    let hash = fnv1a_64(canon.to_string_lossy().as_bytes()) & 0xffff;
    let clean: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("mod_{}_{:04x}", clean, hash)
}

fn rewrite_block_fn_calls(blk: &mut Block, renames: &HashMap<String, String>) {
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Expr(value) | Stmt::Assert { cond: value, .. } => {
                rewrite_expr_fn_calls(value, renames);
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_lvalue_fn_calls(target, renames);
                rewrite_expr_fn_calls(value, renames);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                rewrite_expr_fn_calls(cond, renames);
                rewrite_block_fn_calls(then_block, renames);
                if let Some(eb) = else_block {
                    rewrite_block_fn_calls(eb, renames);
                }
            }
            Stmt::While { cond, body, .. } => {
                rewrite_expr_fn_calls(cond, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                rewrite_expr_fn_calls(start, renames);
                rewrite_expr_fn_calls(end, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::ForEach { iter, body, .. } | Stmt::ForEachKV { iter, body, .. } => {
                rewrite_expr_fn_calls(iter, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::GpuFor2D {
                r_start,
                r_end,
                c_start,
                c_end,
                body,
                ..
            } => {
                rewrite_expr_fn_calls(r_start, renames);
                rewrite_expr_fn_calls(r_end, renames);
                rewrite_expr_fn_calls(c_start, renames);
                rewrite_expr_fn_calls(c_end, renames);
                rewrite_block_fn_calls(body, renames);
            }
            Stmt::Return {
                value: Some(v), ..
            } => {
                rewrite_expr_fn_calls(v, renames);
            }
            Stmt::Become { callee, args, .. } => {
                if let Some(new_name) = renames.get(callee) {
                    *callee = new_name.clone();
                }
                for a in args {
                    rewrite_expr_fn_calls(&mut a.expr, renames);
                }
            }
            _ => {}
        }
    }
    if let Some(ref mut tail) = blk.tail_expr {
        rewrite_expr_fn_calls(tail, renames);
    }
}

fn rewrite_lvalue_fn_calls(lv: &mut LValue, renames: &HashMap<String, String>) {
    match lv {
        LValue::Var(_, _) => {}
        LValue::Field { base, .. } => rewrite_lvalue_fn_calls(base, renames),
        LValue::Index { base, index, .. } => {
            rewrite_lvalue_fn_calls(base, renames);
            rewrite_expr_fn_calls(index, renames);
        }
        LValue::Index2D { base, row, col, .. } => {
            rewrite_lvalue_fn_calls(base, renames);
            rewrite_expr_fn_calls(row, renames);
            rewrite_expr_fn_calls(col, renames);
        }
    }
}

fn rewrite_expr_fn_calls(expr: &mut Expr, renames: &HashMap<String, String>) {
    match &mut expr.kind {
        ExprKind::Var(name) => {
            if let Some(new_name) = renames.get(name) {
                *name = new_name.clone();
            }
        }
        ExprKind::Call { callee, args, .. } => {
            if let Some(new_name) = renames.get(callee) {
                *callee = new_name.clone();
            }
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames);
            }
        }
        ExprKind::StaticCall { args, .. } => {
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            rewrite_expr_fn_calls(receiver, renames);
            for a in args {
                rewrite_expr_fn_calls(&mut a.expr, renames);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr_fn_calls(lhs, renames);
            rewrite_expr_fn_calls(rhs, renames);
        }
        ExprKind::Unary { operand, .. }
        | ExprKind::Cast { expr: operand, .. }
        | ExprKind::Try(operand) => {
            rewrite_expr_fn_calls(operand, renames);
        }
        ExprKind::Field { base, .. } => rewrite_expr_fn_calls(base, renames),
        ExprKind::Index { base, index } => {
            rewrite_expr_fn_calls(base, renames);
            rewrite_expr_fn_calls(index, renames);
        }
        ExprKind::Index2D { base, row, col } => {
            rewrite_expr_fn_calls(base, renames);
            rewrite_expr_fn_calls(row, renames);
            rewrite_expr_fn_calls(col, renames);
        }
        ExprKind::Slice { base, start, end } => {
            rewrite_expr_fn_calls(base, renames);
            rewrite_expr_fn_calls(start, renames);
            rewrite_expr_fn_calls(end, renames);
        }
        ExprKind::StrInterp { parts } => {
            for p in parts {
                if let InterpPart::Expr(e) = p {
                    rewrite_expr_fn_calls(e, renames);
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_expr_fn_calls(scrutinee, renames);
            for arm in arms {
                rewrite_block_fn_calls(&mut arm.body, renames);
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                rewrite_expr_fn_calls(fe, renames);
            }
        }
        ExprKind::IfExpr {
            cond,
            then_block,
            else_block,
        } => {
            rewrite_expr_fn_calls(cond, renames);
            rewrite_block_fn_calls(then_block, renames);
            rewrite_block_fn_calls(else_block, renames);
        }
        ExprKind::ParReduce {
            init,
            start,
            end,
            body,
            ..
        } => {
            rewrite_expr_fn_calls(init, renames);
            rewrite_expr_fn_calls(start, renames);
            rewrite_expr_fn_calls(end, renames);
            rewrite_block_fn_calls(body, renames);
        }
        ExprKind::Closure { body, .. } => {
            rewrite_block_fn_calls(body, renames);
        }
        _ => {}
    }
}

// -----------------------------------------------------------------------------
// Panic-Free UTF-8 / UTF-16 Position & File URI Conversion
// -----------------------------------------------------------------------------

pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let raw_path = if let Some(after_host) = rest.strip_prefix("localhost/") {
        format!("/{}", after_host)
    } else if rest.starts_with('/') {
        rest.to_string()
    } else {
        return None;
    };
    let decoded = percent_decode(&raw_path)?;
    Some(PathBuf::from(decoded))
}

pub fn path_to_uri(path: &Path) -> String {
    let norm = normalize_path_key(path);
    let raw = norm.to_string_lossy();
    let mut out = String::from("file://");
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':' | b'@')
        {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn normalize_path_key(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) {
        return c;
    }
    // File may not exist on disk yet (unsaved buffer); canonicalize existing ancestor if possible
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut rebuilt = canon_parent;
            for comp in tail.into_iter().rev() {
                if comp == "." {
                    continue;
                } else if comp == ".." {
                    rebuilt.pop();
                } else {
                    rebuilt.push(comp);
                }
            }
            return rebuilt;
        }
        cur = parent;
    }
    let mut cleaned = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    cleaned
}

fn percent_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).ok()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn clamp_char_boundary(s: &str, idx: usize) -> usize {
    let mut pos = idx.min(s.len());
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

fn safe_slice(s: &str, start: usize, end: usize) -> &str {
    let a = clamp_char_boundary(s, start);
    let b = clamp_char_boundary(s, end.max(a));
    &s[a..b]
}

/// Converts 0-indexed LSP `(line, utf16_character)` into `(cursor_byte, line_start_byte, line_end_byte)`.
/// Never panics on multi-byte UTF-8, UTF-16 surrogates, CRLF, or out-of-range coordinates.
fn lsp_pos_to_byte_offset(src: &str, line_0: u32, char_utf16: u32) -> (usize, usize, usize) {
    let bytes = src.as_bytes();
    let mut cur_line = 0u32;
    let mut line_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() && cur_line < line_0 {
        if bytes[i] == b'\n' {
            cur_line += 1;
            line_start = i + 1;
        }
        i += 1;
    }

    if cur_line < line_0 {
        return (src.len(), src.len(), src.len());
    }

    let mut line_end = line_start;
    while line_end < bytes.len() && bytes[line_end] != b'\n' {
        line_end += 1;
    }
    let content_end = if line_end > line_start && bytes[line_end - 1] == b'\r' {
        line_end - 1
    } else {
        line_end
    };

    let line_str = safe_slice(src, line_start, content_end);
    let mut utf16_acc = 0u32;
    for (rel_byte, ch) in line_str.char_indices() {
        if utf16_acc >= char_utf16 {
            return (line_start + rel_byte, line_start, content_end);
        }
        utf16_acc += ch.len_utf16() as u32;
    }
    (content_end, line_start, content_end)
}

fn byte_offset_to_lsp_pos(src: &str, byte_off: usize) -> (u32, u32) {
    let clamped = clamp_char_boundary(src, byte_off);
    let prefix = &src[..clamped];
    let mut line = 0u32;
    let mut line_start = 0usize;
    for (idx, b) in prefix.bytes().enumerate() {
        if b == b'\n' {
            line += 1;
            line_start = idx + 1;
        }
    }
    let col_str = &prefix[line_start..];
    let utf16_col: u32 = col_str.chars().map(|c| c.len_utf16() as u32).sum();
    (line, utf16_col)
}

fn span_to_lsp_range(src: &str, span: Span) -> ((u32, u32), (u32, u32)) {
    if span.start == 0 && span.end == 0 && span.line > 0 {
        let l = span.line.saturating_sub(1);
        let c = span.col.saturating_sub(1);
        return ((l, c), (l, c));
    }
    let s = byte_offset_to_lsp_pos(src, span.start);
    let e = byte_offset_to_lsp_pos(src, span.end.max(span.start));
    (s, e)
}

fn span_to_lsp_range_nonempty(src: &str, span: Span) -> ((u32, u32), (u32, u32)) {
    let (s, mut e) = span_to_lsp_range(src, span);
    if e == s {
        e = (s.0, s.1 + 1);
    }
    (s, e)
}

fn apply_ranged_edit(src: &str, range: &JsonVal, new_text: &str) -> String {
    let sl = range
        .get("start")
        .and_then(|s| s.get("line"))
        .and_then(|v| v.as_u32())
        .unwrap_or(0);
    let sc = range
        .get("start")
        .and_then(|s| s.get("character"))
        .and_then(|v| v.as_u32())
        .unwrap_or(0);
    let el = range
        .get("end")
        .and_then(|s| s.get("line"))
        .and_then(|v| v.as_u32())
        .unwrap_or(sl);
    let ec = range
        .get("end")
        .and_then(|s| s.get("character"))
        .and_then(|v| v.as_u32())
        .unwrap_or(sc);
    let (start_b, _, _) = lsp_pos_to_byte_offset(src, sl, sc);
    let (end_b, _, _) = lsp_pos_to_byte_offset(src, el, ec);
    let a = clamp_char_boundary(src, start_b);
    let b = clamp_char_boundary(src, end_b.max(a));
    let mut out = String::with_capacity(src.len() - (b - a) + new_text.len());
    out.push_str(&src[..a]);
    out.push_str(new_text);
    out.push_str(&src[b..]);
    out
}

// -----------------------------------------------------------------------------
// Zero-Dependency JSON-RPC Framing & RFC 8259 Recursive-Descent JSON Parser
// -----------------------------------------------------------------------------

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
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            content_len = rest.trim().parse::<usize>().ok();
        }
    }
    let len = content_len?;
    if len > 64 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn write_lsp_message<W: Write>(writer: &mut W, json: &str) -> io::Result<()> {
    write!(writer, "Content-Length: {}\r\n\r\n{}", json.len(), json)?;
    writer.flush()
}

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            JsonVal::Int(n) if *n >= 0 => u32::try_from(*n).ok(),
            JsonVal::Float(f) if *f >= 0.0 => Some(*f as u32),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

fn format_json_id(v: &JsonVal) -> String {
    match v {
        JsonVal::Null => "null".to_string(),
        JsonVal::Int(n) => n.to_string(),
        JsonVal::Float(f) => (*f as i64).to_string(),
        JsonVal::Str(s) => format!("\"{}\"", escape_json(s)),
        JsonVal::Bool(b) => b.to_string(),
        _ => "null".to_string(),
    }
}

fn extract_uri(params: Option<&JsonVal>, raw_msg: &str) -> Option<String> {
    params
        .and_then(|p| {
            p.get("textDocument")
                .and_then(|td| td.get("uri"))
                .or_else(|| p.get("uri"))
        })
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| json_get_str_fallback(raw_msg, "uri"))
}

fn extract_position(params: Option<&JsonVal>, raw_msg: &str) -> (u32, u32) {
    extract_optional_position(params, raw_msg).unwrap_or((0, 0))
}

fn extract_optional_position(params: Option<&JsonVal>, raw_msg: &str) -> Option<(u32, u32)> {
    if let Some(pos_obj) = params.and_then(|p| p.get("position")) {
        let l = pos_obj.get("line").and_then(|v| v.as_u32())?;
        let c = pos_obj
            .get("character")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        return Some((l, c));
    }
    if let Some(p) = params {
        if let Some(l) = p.get("line").and_then(|v| v.as_u32()) {
            let c = p.get("character").and_then(|v| v.as_u32()).unwrap_or(0);
            return Some((l, c));
        }
    }
    let l = json_get_raw_fallback(raw_msg, "line").and_then(|s| s.parse::<u32>().ok())?;
    let c = json_get_raw_fallback(raw_msg, "character")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    Some((l, c))
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

fn parse_json(src: &str) -> Option<JsonVal> {
    let mut p = JsonParser {
        bytes: src.as_bytes(),
        src,
        pos: 0,
    };
    p.skip_ws();
    p.parse_val()
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn parse_val(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        let b = *self.bytes.get(self.pos)?;
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Some(JsonVal::Bool(true))
            }
            b'f' if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Some(JsonVal::Bool(false))
            }
            b'n' if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Some(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }

    fn parse_obj(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '{'
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if *self.bytes.get(self.pos)? == b'}' {
                self.pos += 1;
                return Some(JsonVal::Obj(items));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if *self.bytes.get(self.pos)? != b':' {
                return None;
            }
            self.pos += 1;
            let val = self.parse_val()?;
            items.push((key, val));
            self.skip_ws();
            match *self.bytes.get(self.pos)? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(JsonVal::Obj(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_arr(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if *self.bytes.get(self.pos)? == b']' {
                self.pos += 1;
                return Some(JsonVal::Arr(items));
            }
            items.push(self.parse_val()?);
            self.skip_ws();
            match *self.bytes.get(self.pos)? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(JsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_num(&mut self) -> Option<JsonVal> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else if matches!(b, b'.' | b'e' | b'E' | b'+') || (b == b'-' && self.pos > start) {
                is_float = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = self.src.get(start..self.pos)?;
        if !is_float {
            if let Ok(n) = s.parse::<i64>() {
                return Some(JsonVal::Int(n));
            }
        }
        s.parse::<f64>().ok().map(JsonVal::Float)
    }

    fn parse_u16_hex(&mut self) -> Option<u16> {
        if self.pos + 4 > self.bytes.len() {
            return None;
        }
        let mut v = 0u16;
        for _ in 0..4 {
            let d = hex_val(self.bytes[self.pos])? as u16;
            v = (v << 4) | d;
            self.pos += 1;
        }
        Some(v)
    }

    fn parse_str(&mut self) -> Option<String> {
        if *self.bytes.get(self.pos)? != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_u16_hex()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                let saved = self.pos;
                                self.pos += 2;
                                if let Some(u2) = self.parse_u16_hex() {
                                    if (0xDC00..=0xDFFF).contains(&u2) {
                                        let cp = 0x10000
                                            + (((u1 as u32 - 0xD800) << 10)
                                                | (u2 as u32 - 0xDC00));
                                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                        continue;
                                    }
                                }
                                self.pos = saved;
                            }
                            out.push('\u{FFFD}');
                        } else {
                            out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return None,
                }
            } else {
                let rem = self.src.get(self.pos..)?;
                let ch = rem.chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        None
    }
}

fn json_get_str_fallback(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let mut p = JsonParser {
        bytes: after.as_bytes(),
        src: after,
        pos: 0,
    };
    p.parse_str()
}

fn json_get_raw_fallback(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with('"') {
        return json_get_str_fallback(json, key).map(|s| format!("\"{}\"", escape_json(&s)));
    }
    let end = after
        .find(|c: char| matches!(c, ',' | '}' | ']' | ' ' | '\n' | '\r' | '\t'))
        .unwrap_or(after.len());
    Some(after[..end].to_string())
}
