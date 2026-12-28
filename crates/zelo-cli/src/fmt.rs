use std::fs;
use std::path::{Path, PathBuf};

use zelo_syntax::parse_program;

/// Canonical, comment-preserving, idempotent source formatter for `.zl` files (`zelo fmt`).
pub fn format_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    let mut indent: usize = 0;
    let mut prev_blank = false;
    let mut in_block_comment = false;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !prev_blank && !out.is_empty() {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        // Compute leading dedent (`}`, `)`, `]` closing lines)
        let mut leading_closes = 0usize;
        if !in_block_comment && !trimmed.starts_with("//") {
            for ch in trimmed.chars() {
                if ch == '}' || ch == ')' || ch == ']' {
                    leading_closes += 1;
                } else {
                    break;
                }
            }
        }
        let mut line_indent = indent.saturating_sub(leading_closes);
        if !in_block_comment
            && indent == 0
            && (trimmed.starts_with("requires ")
                || trimmed.starts_with("ensures ")
                || trimmed.starts_with("where "))
        {
            line_indent += 1;
        }
        for _ in 0..line_indent {
            out.push_str("    ");
        }
        out.push_str(trimmed);
        out.push('\n');

        // Scan net delimiter delta (`{}`, `()`, `[]`) outside strings and comments
        let (opens, closes, ends_in_bc) = scan_delim_delta(trimmed, in_block_comment);
        in_block_comment = ends_in_bc;
        indent = indent.saturating_add(opens).saturating_sub(closes);
    }

    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn scan_delim_delta(line: &str, mut in_bc: bool) -> (usize, usize, bool) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut opens = 0usize;
    let mut closes = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_bc {
            if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_bc = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            in_bc = true;
            i += 2;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'{' || b == b'(' || b == b'[' {
            opens += 1;
        } else if b == b'}' || b == b')' || b == b']' {
            closes += 1;
        }
        i += 1;
    }
    (opens, closes, in_bc)
}

pub fn collect_zl_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        if path.extension().and_then(|s| s.to_str()) == Some("zl") {
            out.push(path.to_path_buf());
        }
        return;
    }
    if let Ok(entries) = fs::read_dir(path) {
        let mut kids: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        kids.sort();
        for k in kids {
            if let Some(name) = k.file_name().and_then(|s| s.to_str()) {
                if name.starts_with('.') || name == "target" || name == "node_modules" {
                    continue;
                }
            }
            collect_zl_files(&k, out);
        }
    }
}

pub fn cmd_fmt(args: &[String]) -> i32 {
    let mut check_only = false;
    let mut targets: Vec<PathBuf> = Vec::new();
    for a in args {
        if a == "--check" {
            check_only = true;
        } else if !a.starts_with('-') {
            targets.push(PathBuf::from(a));
        }
    }
    if targets.is_empty() {
        targets.push(PathBuf::from("."));
    }

    let mut files = Vec::new();
    for t in &targets {
        collect_zl_files(t, &mut files);
    }
    if files.is_empty() {
        eprintln!("zelo fmt: no `.zl` files found");
        return 0;
    }

    let mut changed = 0usize;
    let mut parse_errs = 0usize;
    for f in &files {
        let src = match fs::read_to_string(f) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("zelo fmt: failed to read `{}`: {}", f.display(), e);
                return 1;
            }
        };
        // Safety guard: never reformat files with syntax errors
        if let Err(diags) = parse_program(&src) {
            eprintln!("zelo fmt: syntax error in `{}` ({} diagnostics)", f.display(), diags.len());
            parse_errs += 1;
            continue;
        }
        let formatted = format_source(&src);
        if formatted != src {
            changed += 1;
            if check_only {
                println!("needs fmt: {}", f.display());
            } else if let Err(e) = fs::write(f, formatted) {
                eprintln!("zelo fmt: failed to write `{}`: {}", f.display(), e);
                return 1;
            } else {
                println!("formatted {}", f.display());
            }
        }
    }

    if parse_errs > 0 {
        return 1;
    }
    if check_only {
        if changed > 0 {
            eprintln!("zelo fmt --check: {} file(s) need formatting", changed);
            return 1;
        }
        println!("zelo fmt --check: ok ({} files formatted)", files.len());
    } else if changed == 0 {
        println!("zelo fmt: {} file(s) already formatted", files.len());
    }
    0
}
