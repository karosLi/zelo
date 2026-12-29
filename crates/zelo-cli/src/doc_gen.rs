use std::fs;
use std::path::{Path, PathBuf};

use zelo_syntax::{parse_program, FnDecl, ParamMode, Program, TypeExpr, STD_MODULES};

use crate::fmt::collect_zl_files;

struct DocFile {
    display_path: String,
    module_doc: String,
    src: String,
    prog: Program,
}

/// Zero-dependency API documentation generator (`zelo doc [path...] [-o <dir>] [--std] [--format md|html|both]`).
/// Parses `.zl` files + `///` doc comments, function signatures, `with` capability annotations,
/// `requires`/`ensures` contracts, and `struct`/`enum`/`table` layouts into Markdown and interactive HTML.
pub fn cmd_doc(args: &[String]) -> i32 {
    let mut targets: Vec<PathBuf> = Vec::new();
    let mut out_dir = PathBuf::from("docs/api");
    let mut include_std = false;
    let mut fmt_md = true;
    let mut fmt_html = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--std" => {
                include_std = true;
                i += 1;
            }
            "--format" if i + 1 < args.len() => {
                match args[i + 1].as_str() {
                    "md" | "markdown" => {
                        fmt_md = true;
                        fmt_html = false;
                    }
                    "html" => {
                        fmt_md = false;
                        fmt_html = true;
                    }
                    _ => {
                        fmt_md = true;
                        fmt_html = true;
                    }
                }
                i += 2;
            }
            s if !s.starts_with('-') => {
                targets.push(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }

    if targets.is_empty() && !include_std {
        for cand in ["src", "examples", "tests"] {
            let p = PathBuf::from(cand);
            if p.exists() {
                targets.push(p);
            }
        }
        include_std = true;
    }

    let mut files = Vec::new();
    for t in &targets {
        collect_zl_files(t, &mut files);
    }

    let mut docs: Vec<DocFile> = Vec::new();
    for path in &files {
        let Ok(src) = fs::read_to_string(path) else {
            continue;
        };
        let Ok(prog) = parse_program(&src) else {
            continue;
        };
        let module_doc = extract_module_doc(&src);
        docs.push(DocFile {
            display_path: path.display().to_string(),
            module_doc,
            src,
            prog,
        });
    }

    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("zelo doc: failed to create `{}`: {}", out_dir.display(), e);
        return 1;
    }

    let mut written = Vec::new();
    if fmt_md {
        let md = render_markdown(&docs, include_std);
        let p = out_dir.join("API.md");
        if let Err(e) = fs::write(&p, md) {
            eprintln!("zelo doc: failed to write `{}`: {}", p.display(), e);
            return 1;
        }
        written.push(p);
    }
    if fmt_html {
        let html = render_html(&docs, include_std);
        let p = out_dir.join("index.html");
        if let Err(e) = fs::write(&p, html) {
            eprintln!("zelo doc: failed to write `{}`: {}", p.display(), e);
            return 1;
        }
        written.push(p);
    }

    let fn_count: usize = docs
        .iter()
        .map(|d| d.prog.functions.len() + d.prog.impls.iter().map(|im| im.methods.len()).sum::<usize>())
        .sum();
    let type_count: usize = docs
        .iter()
        .map(|d| d.prog.structs.len() + d.prog.enums.len() + d.prog.tables.len())
        .sum();
    println!(
        "zelo doc: documented {} files ({} functions, {} types{}) -> {}",
        docs.len(),
        fn_count,
        type_count,
        if include_std {
            format!(" + {} std.* modules", STD_MODULES.len())
        } else {
            String::new()
        },
        written
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    0
}

fn extract_module_doc(src: &str) -> String {
    let mut lines = Vec::new();
    for line in src.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("//!") {
            lines.push(rest.trim().to_string());
        } else if let Some(rest) = t.strip_prefix("///") {
            lines.push(rest.trim().to_string());
        } else if let Some(rest) = t.strip_prefix("//") {
            lines.push(rest.trim().to_string());
        } else {
            break;
        }
    }
    lines.join(" ")
}

fn extract_item_doc(src: &str, item_line_1idx: u32) -> String {
    let item_line_1idx = item_line_1idx as usize;
    if item_line_1idx <= 1 {
        return String::new();
    }
    let all_lines: Vec<&str> = src.lines().collect();
    let mut idx = item_line_1idx.saturating_sub(2);
    // Skip attribute lines like `@test`, `@bench`, `@specialize`
    while idx > 0 && all_lines.get(idx).map(|l| l.trim().starts_with('@')).unwrap_or(false) {
        idx = idx.saturating_sub(1);
    }
    let mut doc_lines = Vec::new();
    loop {
        let Some(raw) = all_lines.get(idx) else {
            break;
        };
        let t = raw.trim();
        if let Some(rest) = t.strip_prefix("///") {
            doc_lines.push(rest.trim().to_string());
        } else if let Some(rest) = t.strip_prefix("//") {
            doc_lines.push(rest.trim().to_string());
        } else {
            break;
        }
        if idx == 0 {
            break;
        }
        idx -= 1;
    }
    doc_lines.reverse();
    doc_lines.join(" ")
}

fn format_type(t: &TypeExpr) -> String {
    match t {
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
        TypeExpr::Vec(inner) => format!("Vec<{}>", format_type(inner)),
        TypeExpr::Map(k, v) => format!("Map<{}, {}>", format_type(k), format_type(v)),
        TypeExpr::Slice(inner) => format!("Slice<{}>", format_type(inner)),
        TypeExpr::Fn { params, ret } => {
            let ps: Vec<String> = params.iter().map(format_type).collect();
            if **ret == TypeExpr::Void {
                format!("fn({})", ps.join(", "))
            } else {
                format!("fn({}) -> {}", ps.join(", "), format_type(ret))
            }
        }
        TypeExpr::Ref { inner, is_mut } => {
            if *is_mut {
                format!("ref mut {}", format_type(inner))
            } else {
                format!("ref {}", format_type(inner))
            }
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
    let tps = if f.type_params.is_empty() {
        String::new()
    } else {
        format!("<{}>", f.type_params.join(", "))
    };
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let mode = match p.mode {
                ParamMode::Read => "",
                ParamMode::Mut => "mut ",
                ParamMode::Take => "take ",
                ParamMode::Ref => "ref ",
            };
            format!("{}{}: {}", mode, p.name, format_type(&p.ty))
        })
        .collect();
    let ret = if f.ret_ty == TypeExpr::Void {
        String::new()
    } else {
        format!(" -> {}", format_type(&f.ret_ty))
    };
    let eff = if f.effects.is_empty() {
        String::new()
    } else {
        format!(" with {}", f.effects.join(", "))
    };
    format!("fn {}{}({}){}{}", f.name, tps, params.join(", "), ret, eff)
}

fn slice_src(src: &str, start: usize, end: usize) -> String {
    src.get(start..end.min(src.len()))
        .unwrap_or("")
        .trim()
        .to_string()
}

fn render_markdown(docs: &[DocFile], include_std: bool) -> String {
    let mut out = String::with_capacity(8192);
    out.push_str("# Zelo API Reference\n\n");
    out.push_str("_Generated automatically by `zelo doc`._\n\n");

    if include_std {
        out.push_str("## Embedded Standard Library (`std.*`)\n\n");
        for m in STD_MODULES {
            out.push_str(&format!("### `std.{}`\n\n{}\n\n", m.name, m.summary));
            out.push_str("| Function | Signature |\n|---|---|\n");
            for (name, sig) in m.exports {
                out.push_str(&format!("| `{}.{}` | `{}` |\n", m.name, name, sig));
            }
            out.push('\n');
        }
    }

    for df in docs {
        out.push_str(&format!("## `{}`\n\n", df.display_path));
        if !df.module_doc.is_empty() {
            out.push_str(&format!("{}\n\n", df.module_doc));
        }

        for s in &df.prog.structs {
            let doc = extract_item_doc(&df.src, s.span.line);
            let fields: Vec<String> = s
                .fields
                .iter()
                .map(|f| format!("{}: {}", f.name, format_type(&f.ty)))
                .collect();
            out.push_str(&format!("- **`struct {}`** `{{ {} }}`", s.name, fields.join(", ")));
            if !doc.is_empty() {
                out.push_str(&format!(" — {}", doc));
            }
            out.push('\n');
        }
        for e in &df.prog.enums {
            let doc = extract_item_doc(&df.src, e.span.line);
            let vars: Vec<String> = e
                .variants
                .iter()
                .map(|v| {
                    if v.fields.is_empty() {
                        v.name.clone()
                    } else {
                        let fs: Vec<String> = v.fields.iter().map(format_type).collect();
                        format!("{}({})", v.name, fs.join(", "))
                    }
                })
                .collect();
            out.push_str(&format!("- **`enum {}`** `{{ {} }}`", e.name, vars.join(" | ")));
            if !doc.is_empty() {
                out.push_str(&format!(" — {}", doc));
            }
            out.push('\n');
        }
        for t in &df.prog.tables {
            let cols: Vec<String> = t
                .columns
                .iter()
                .map(|c| format!("{}: {}", c.name, format_type(&c.ty)))
                .collect();
            out.push_str(&format!("- **`table {}`** (SoA) `{{ {} }}`\n", t.name, cols.join(", ")));
        }
        if !df.prog.structs.is_empty() || !df.prog.enums.is_empty() || !df.prog.tables.is_empty() {
            out.push('\n');
        }

        for im in &df.prog.impls {
            out.push_str(&format!("### `impl {}`\n\n", im.target_name));
            for m in &im.methods {
                out.push_str(&format!("```zelo\n{}\n```\n\n", format_fn_sig(m)));
                let doc = extract_item_doc(&df.src, m.span.line);
                if !doc.is_empty() {
                    out.push_str(&format!("{}\n\n", doc));
                }
            }
        }

        for f in &df.prog.functions {
            let mut tags = Vec::new();
            if f.is_test {
                tags.push("`@test`");
            }
            if f.is_bench {
                tags.push("`@bench`");
            }
            if f.specialize {
                tags.push("`@specialize`");
            }
            let tag_str = if tags.is_empty() {
                String::new()
            } else {
                format!(" {}", tags.join(" "))
            };
            out.push_str(&format!("### `{}`{}\n\n", f.name, tag_str));
            out.push_str(&format!("```zelo\n{}\n```\n\n", format_fn_sig(f)));
            let doc = extract_item_doc(&df.src, f.span.line);
            if !doc.is_empty() {
                out.push_str(&format!("{}\n\n", doc));
            }
            for r in &f.requires {
                let txt = slice_src(&df.src, r.span.start, r.span.end);
                if !txt.is_empty() {
                    out.push_str(&format!("- **requires**: `{}`\n", txt));
                }
            }
            for e in &f.ensures {
                let txt = slice_src(&df.src, e.span.start, e.span.end);
                if !txt.is_empty() {
                    out.push_str(&format!("- **ensures**: `{}`\n", txt));
                }
            }
            if !f.requires.is_empty() || !f.ensures.is_empty() {
                out.push('\n');
            }
        }
    }
    out
}

fn esc_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_html(docs: &[DocFile], include_std: bool) -> String {
    let mut nav = String::new();
    let mut main = String::new();

    if include_std {
        nav.push_str("<div class=\"nav-group\">Standard Library</div>");
        main.push_str("<section id=\"sec-std\"><h2>Embedded Standard Library (<code>std.*</code>)</h2>");
        for m in STD_MODULES {
            let id = format!("std-{}", m.name);
            nav.push_str(&format!("<a href=\"#{}\">std.{}</a>", id, esc_html(m.name)));
            main.push_str(&format!(
                "<article class=\"card\" id=\"{}\" data-search=\"std.{} {}\"><h3><code>std.{}</code></h3><p>{}</p><div class=\"items\">",
                id,
                esc_html(m.name),
                esc_html(m.summary),
                esc_html(m.name),
                esc_html(m.summary)
            ));
            for (name, sig) in m.exports {
                main.push_str(&format!(
                    "<div class=\"sig-row\" data-search=\"{}.{} {}\"><code>{}.{}</code><span class=\"sig\">{}</span></div>",
                    esc_html(m.name),
                    esc_html(name),
                    esc_html(sig),
                    esc_html(m.name),
                    esc_html(name),
                    esc_html(sig)
                ));
            }
            main.push_str("</div></article>");
        }
        main.push_str("</section>");
    }

    if !docs.is_empty() {
        nav.push_str("<div class=\"nav-group\">Modules</div>");
    }
    for (idx, df) in docs.iter().enumerate() {
        let id = format!("mod-{}", idx);
        let short = Path::new(&df.display_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&df.display_path);
        nav.push_str(&format!("<a href=\"#{}\">{}</a>", id, esc_html(short)));
        main.push_str(&format!(
            "<section class=\"card\" id=\"{}\" data-search=\"{} {}\"><h2><code>{}</code></h2>",
            id,
            esc_html(&df.display_path),
            esc_html(&df.module_doc),
            esc_html(&df.display_path)
        ));
        if !df.module_doc.is_empty() {
            main.push_str(&format!("<p class=\"mod-doc\">{}</p>", esc_html(&df.module_doc)));
        }
        for s in &df.prog.structs {
            let fields: Vec<String> = s
                .fields
                .iter()
                .map(|f| format!("{}: {}", f.name, format_type(&f.ty)))
                .collect();
            main.push_str(&format!(
                "<div class=\"item\" data-search=\"struct {}\"><pre class=\"code\">struct {} {{ {} }}</pre></div>",
                esc_html(&s.name),
                esc_html(&s.name),
                esc_html(&fields.join(", "))
            ));
        }
        for e in &df.prog.enums {
            let vars: Vec<String> = e
                .variants
                .iter()
                .map(|v| {
                    if v.fields.is_empty() {
                        v.name.clone()
                    } else {
                        let fs: Vec<String> = v.fields.iter().map(format_type).collect();
                        format!("{}({})", v.name, fs.join(", "))
                    }
                })
                .collect();
            main.push_str(&format!(
                "<div class=\"item\" data-search=\"enum {}\"><pre class=\"code\">enum {} {{ {} }}</pre></div>",
                esc_html(&e.name),
                esc_html(&e.name),
                esc_html(&vars.join(" | "))
            ));
        }
        for t in &df.prog.tables {
            let cols: Vec<String> = t
                .columns
                .iter()
                .map(|c| format!("{}: {}", c.name, format_type(&c.ty)))
                .collect();
            main.push_str(&format!(
                "<div class=\"item\" data-search=\"table {}\"><pre class=\"code\">table {} {{ {} }}</pre></div>",
                esc_html(&t.name),
                esc_html(&t.name),
                esc_html(&cols.join(", "))
            ));
        }
        for im in &df.prog.impls {
            for m in &im.methods {
                let sig = format_fn_sig(m);
                let doc = extract_item_doc(&df.src, m.span.line);
                main.push_str(&format!(
                    "<div class=\"item\" data-search=\"{}.{} {}\"><div class=\"item-head\"><strong>{}::{}</strong><span class=\"badge\">impl</span></div><pre class=\"code\">{}</pre>",
                    esc_html(&im.target_name),
                    esc_html(&m.name),
                    esc_html(&doc),
                    esc_html(&im.target_name),
                    esc_html(&m.name),
                    esc_html(&sig)
                ));
                if !doc.is_empty() {
                    main.push_str(&format!("<p>{}</p>", esc_html(&doc)));
                }
                main.push_str("</div>");
            }
        }

        for f in &df.prog.functions {
            let sig = format_fn_sig(f);
            let doc = extract_item_doc(&df.src, f.span.line);
            let mut badges = String::new();
            if f.is_test {
                badges.push_str("<span class=\"badge\">@test</span>");
            }
            if f.is_bench {
                badges.push_str("<span class=\"badge\">@bench</span>");
            }
            if f.specialize {
                badges.push_str("<span class=\"badge\">@specialize</span>");
            }
            for eff in &f.effects {
                badges.push_str(&format!("<span class=\"badge cap\">with {}</span>", esc_html(eff)));
            }
            main.push_str(&format!(
                "<div class=\"item\" data-search=\"{} {}\"><div class=\"item-head\"><strong>{}</strong>{}</div><pre class=\"code\">{}</pre>",
                esc_html(&f.name),
                esc_html(&doc),
                esc_html(&f.name),
                badges,
                esc_html(&sig)
            ));
            if !doc.is_empty() {
                main.push_str(&format!("<p>{}</p>", esc_html(&doc)));
            }
            for r in &f.requires {
                let txt = slice_src(&df.src, r.span.start, r.span.end);
                if !txt.is_empty() {
                    main.push_str(&format!("<div class=\"contract\">requires <code>{}</code></div>", esc_html(&txt)));
                }
            }
            for e in &f.ensures {
                let txt = slice_src(&df.src, e.span.start, e.span.end);
                if !txt.is_empty() {
                    main.push_str(&format!("<div class=\"contract\">ensures <code>{}</code></div>", esc_html(&txt)));
                }
            }
            main.push_str("</div>");
        }
        main.push_str("</section>");
    }

    format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Zelo API Reference</title>
<style>
:root {{ --bg:#121418; --panel:#191c22; --border:#2a2f3a; --fg:#e4e7ee; --muted:#9aa3b5; --accent:#7aa2f7; --cap:#bb9af7; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif; background:var(--bg); color:var(--fg); display:flex; min-height:100vh; }}
aside {{ width:260px; background:var(--panel); border-right:1px solid var(--border); padding:20px 14px; position:sticky; top:0; height:100vh; overflow-y:auto; flex-shrink:0; }}
aside h1 {{ font-size:18px; margin:0 0 12px; letter-spacing:0.3px; }}
aside input {{ width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--border); background:var(--bg); color:var(--fg); margin-bottom:14px; }}
.nav-group {{ font-size:11px; text-transform:uppercase; color:var(--muted); margin:14px 0 6px; letter-spacing:0.8px; }}
aside a {{ display:block; color:var(--fg); text-decoration:none; padding:5px 8px; border-radius:5px; font-size:13px; }}
aside a:hover {{ background:#242934; color:var(--accent); }}
main {{ flex:1; padding:28px 40px; max-width:980px; }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:18px 22px; margin-bottom:20px; }}
h2 {{ margin:0 0 10px; font-size:19px; }}
h3 {{ margin:0 0 8px; font-size:16px; color:var(--accent); }}
p {{ color:var(--muted); line-height:1.55; margin:6px 0 10px; }}
.item {{ border-top:1px solid var(--border); padding:12px 0; }}
.item-head {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }}
.code {{ background:#0e1014; border:1px solid var(--border); border-radius:6px; padding:10px 12px; overflow-x:auto; font-family:"SF Mono",ui-monospace,monospace; font-size:13px; margin:4px 0 8px; color:#d8dee9; }}
.sig-row {{ display:flex; justify-content:space-between; gap:12px; padding:6px 0; border-top:1px solid #222630; font-family:"SF Mono",ui-monospace,monospace; font-size:13px; }}
.sig {{ color:var(--muted); }}
.badge {{ font-size:11px; padding:2px 7px; border-radius:99px; background:#232938; color:var(--accent); font-family:"SF Mono",ui-monospace,monospace; }}
.badge.cap {{ color:var(--cap); background:#282238; }}
.contract {{ font-size:12px; color:var(--muted); margin-top:4px; }}
.contract code {{ color:var(--accent); }}
</style>
</head>
<body>
<aside>
  <h1>Zelo API Docs</h1>
  <input id="q" type="search" placeholder="Filter symbols, modules..." />
  <nav>{nav}</nav>
</aside>
<main>{main}</main>
<script>
document.getElementById('q').addEventListener('input', function(e) {{
  const q = e.target.value.trim().toLowerCase();
  document.querySelectorAll('.item, .sig-row').forEach(el => {{
    const t = (el.getAttribute('data-search') || el.textContent).toLowerCase();
    el.style.display = (!q || t.includes(q)) ? '' : 'none';
  }});
}});
</script>
</body>
</html>
"#
    )
}
