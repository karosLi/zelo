use std::collections::HashMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};

use zelo_syntax::diag::Span;
use zelo_syntax::hir::{HirExpr, HirStmt};

/// Metadata ID reserved for `Vec::push` fast-path branch weight (`!4 = !{!"branch_weights", i32 2000, i32 1}`).
pub const VEC_PUSH_BRANCH_PROF_ID: usize = 4;

/// Resolves the best `.zl` source path for DWARF `!DIFile` and `<file>:<line>:<col>` runtime traps
/// without requiring signature breaks in callers.
pub fn infer_source_path(out_path: Option<&Path>) -> PathBuf {
    if let Ok(env_p) = std::env::var("ZELO_SOURCE_PATH") {
        if !env_p.is_empty() {
            return PathBuf::from(env_p);
        }
    }

    let mut fallback_zl: Option<PathBuf> = None;
    for arg in std::env::args_os().skip(1) {
        let p = PathBuf::from(&arg);
        if p.extension().and_then(|s| s.to_str()) == Some("zl") {
            if p.exists() {
                return p;
            }
            if fallback_zl.is_none() {
                fallback_zl = Some(p);
            }
        }
    }
    if let Some(p) = fallback_zl {
        return p;
    }

    if let Some(out) = out_path {
        let cand = out.with_extension("zl");
        if cand.exists() {
            return cand;
        }
        if let Some(stem) = out.file_stem().and_then(|s| s.to_str()) {
            let clean = stem.strip_prefix("lib").unwrap_or(stem);
            return PathBuf::from(format!("{}.zl", clean));
        }
    }

    PathBuf::from("main.zl")
}

fn split_dir_and_filename(path: &Path) -> (String, String) {
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
    let dir = canon
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_string());
    let fname = canon
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_else(|| "main.zl".to_string());
    (dir, fname)
}

fn escape_llvm_md_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\22"),
            '\\' => out.push_str("\\5C"),
            '\n' => out.push_str("\\0A"),
            '\r' => out.push_str("\\0D"),
            c => out.push(c),
        }
    }
    out
}

/// Builds LLVM 22 DWARF v4 debug metadata (`!DICompileUnit`, `!DIFile`, `!DISubprogram`, `!DILocation`)
/// so `dwarfdump`, `lldb`, `dsymutil`, and Instruments resolve `.zl` source files, lines, and columns.
pub struct DwarfBuilder {
    entry_dir: String,
    entry_filename: String,
    nodes: Vec<String>,
    file_cache: HashMap<(String, String), usize>,
    loc_cache: HashMap<(usize, u32, u32), usize>,
    cu_id: usize,
    root_file_id: usize,
}

impl DwarfBuilder {
    pub fn new(source_path: Option<&Path>) -> Self {
        let inferred = source_path
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| infer_source_path(None));
        let (entry_dir, entry_filename) = split_dir_and_filename(&inferred);

        // Pre-allocate fixed IDs `!0`..`!6`:
        //   !0 = Dwarf Version 4
        //   !1 = Debug Info Version 3
        //   !2 = !{}
        //   !3 = !DISubroutineType(types: !2)
        //   !4 = !{!"branch_weights", i32 2000, i32 1}
        //   !5 = root !DIFile
        //   !6 = distinct !DICompileUnit
        let nodes = vec![
            "!{i32 7, !\"Dwarf Version\", i32 4}".to_string(),
            "!{i32 2, !\"Debug Info Version\", i32 3}".to_string(),
            "!{}".to_string(),
            "!DISubroutineType(types: !2)".to_string(),
            "!{!\"branch_weights\", i32 2000, i32 1}".to_string(),
            format!(
                "!DIFile(filename: \"{}\", directory: \"{}\")",
                escape_llvm_md_str(&entry_filename),
                escape_llvm_md_str(&entry_dir)
            ),
            "distinct !DICompileUnit(language: DW_LANG_C99, file: !5, producer: \"zelo 1.2.0\", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, enums: !2)".to_string(),
        ];

        let mut file_cache = HashMap::new();
        file_cache.insert((entry_dir.clone(), entry_filename.clone()), 5);

        Self {
            entry_dir,
            entry_filename,
            nodes,
            file_cache,
            loc_cache: HashMap::new(),
            cu_id: 6,
            root_file_id: 5,
        }
    }

    pub fn source_filename(&self) -> &str {
        &self.entry_filename
    }

    fn alloc_node(&mut self, def: String) -> usize {
        let id = self.nodes.len();
        self.nodes.push(def);
        id
    }

    fn intern_file(&mut self, dir: &str, filename: &str) -> usize {
        let key = (dir.to_string(), filename.to_string());
        if let Some(&id) = self.file_cache.get(&key) {
            return id;
        }
        let def = format!(
            "!DIFile(filename: \"{}\", directory: \"{}\")",
            escape_llvm_md_str(filename),
            escape_llvm_md_str(dir)
        );
        let id = self.alloc_node(def);
        self.file_cache.insert(key, id);
        id
    }

    /// Resolves `(file_md_id, short_zl_filename)` for `fn_name`, mapping imported `mod_<name>__*`
    /// (including `loader.rs`'s `mod_<stem>_<4hex>__*` mangling) back to `<stem>.zl` when present.
    pub fn file_for_fn(&mut self, fn_name: &str) -> (usize, String) {
        if let Some(rest) = fn_name.strip_prefix("mod_") {
            if let Some((mod_name, _)) = rest.split_once("__") {
                if !mod_name.is_empty() {
                    let mut candidates = vec![format!("{}.zl", mod_name)];
                    if let Some((stem, hash4)) = mod_name.rsplit_once('_') {
                        if !stem.is_empty()
                            && hash4.len() == 4
                            && hash4.chars().all(|c| c.is_ascii_hexdigit())
                        {
                            candidates.push(format!("{}.zl", stem));
                        }
                    }
                    let dir = self.entry_dir.clone();
                    for cand_name in candidates {
                        if Path::new(&dir).join(&cand_name).exists() {
                            let id = self.intern_file(&dir, &cand_name);
                            return (id, cand_name);
                        }
                    }
                }
            }
        }
        (self.root_file_id, self.entry_filename.clone())
    }

    pub fn add_subprogram(&mut self, fn_name: &str, llvm_name: &str, span: Span) -> (usize, String) {
        let (file_id, display_file) = self.file_for_fn(fn_name);
        let line = span.line.max(1);
        let def = format!(
            "distinct !DISubprogram(name: \"{}\", linkageName: \"{}\", scope: !{}, file: !{}, line: {}, type: !3, scopeLine: {}, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !{})",
            escape_llvm_md_str(fn_name),
            escape_llvm_md_str(llvm_name),
            file_id,
            file_id,
            line,
            line,
            self.cu_id
        );
        let sp_id = self.alloc_node(def);
        (sp_id, display_file)
    }

    pub fn location(&mut self, sp_id: usize, span: Span, fallback_line: u32) -> usize {
        let line = if span.line > 0 { span.line } else { fallback_line.max(1) };
        let col = if span.line > 0 { span.col.max(1) } else { 1 };
        let key = (sp_id, line, col);
        if let Some(&id) = self.loc_cache.get(&key) {
            return id;
        }
        let def = format!("!DILocation(line: {}, column: {}, scope: !{})", line, col, sp_id);
        let id = self.alloc_node(def);
        self.loc_cache.insert(key, id);
        id
    }

    pub fn emit_module_metadata(&self) -> String {
        let mut out = String::with_capacity(self.nodes.len() * 72 + 128);
        out.push_str("\n!llvm.module.flags = !{!0, !1}\n");
        let _ = writeln!(out, "!llvm.dbg.cu = !{{!{}}}\n", self.cu_id);
        for (idx, def) in self.nodes.iter().enumerate() {
            let _ = writeln!(out, "!{} = {}", idx, def);
        }
        out
    }
}

/// Attaches `, !dbg !<loc_id>` to every newly emitted LLVM instruction line in `buf[*cursor..]`
/// (skipping basic-block labels, switch case entries, comments, and lines already carrying `!dbg`).
pub fn attach_dbg_to_new_lines(buf: &mut String, cursor: &mut usize, loc_id: usize) {
    if *cursor >= buf.len() {
        return;
    }
    let tail = &buf[*cursor..];
    let mut rewritten = String::with_capacity(tail.len() + 64);
    for line in tail.split_inclusive('\n') {
        let trimmed_end = line.strip_suffix('\n').unwrap_or(line);
        let has_nl = line.ends_with('\n');
        let is_inst = trimmed_end.starts_with("  ")
            && !trimmed_end.starts_with("    ")
            && !trimmed_end.trim_start().starts_with(';')
            && !trimmed_end.trim_end().ends_with('[')
            && trimmed_end.trim() != "]"
            && !trimmed_end.contains("!dbg !");
        if is_inst {
            rewritten.push_str(trimmed_end);
            let _ = write!(rewritten, ", !dbg !{}", loc_id);
            if has_nl {
                rewritten.push('\n');
            }
        } else {
            rewritten.push_str(line);
        }
    }
    buf.replace_range(*cursor.., &rewritten);
    *cursor = buf.len();
}

pub fn stmt_span(stmt: &HirStmt) -> Option<Span> {
    Some(match stmt {
        HirStmt::Let { span, .. }
        | HirStmt::Assign { span, .. }
        | HirStmt::If { span, .. }
        | HirStmt::While { span, .. }
        | HirStmt::ForRange { span, .. }
        | HirStmt::GpuFor2D { span, .. }
        | HirStmt::SharedTile { span, .. }
        | HirStmt::Return { span, .. }
        | HirStmt::Become { span, .. }
        | HirStmt::Assert { span, .. }
        | HirStmt::Break(span)
        | HirStmt::Continue(span) => *span,
        HirStmt::Expr(HirExpr { span, .. }) => *span,
    })
}
