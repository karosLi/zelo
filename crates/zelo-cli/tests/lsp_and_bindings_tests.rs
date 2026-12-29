use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use zelo_syntax::diag::escape_json;

struct LspSession {
    child: Child,
    stdin: Option<ChildStdin>,
    reader: BufReader<ChildStdout>,
}

impl LspSession {
    fn spawn(zelo_bin: &str) -> Self {
        let mut child = Command::new(zelo_bin)
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn `zelo lsp`");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("missing lsp stdout");
        Self {
            child,
            stdin,
            reader: BufReader::new(stdout),
        }
    }

    fn send(&mut self, json: &str) {
        let frame = format!("Content-Length: {}\r\n\r\n{}", json.len(), json);
        let stdin = self.stdin.as_mut().expect("lsp stdin closed");
        stdin
            .write_all(frame.as_bytes())
            .expect("failed to write LSP frame");
        stdin.flush().expect("failed to flush LSP frame");
    }

    fn recv(&mut self) -> String {
        let mut content_len: Option<usize> = None;
        loop {
            let mut line = String::new();
            let n = self
                .reader
                .read_line(&mut line)
                .expect("failed reading LSP header");
            assert!(n > 0, "unexpected EOF from `zelo lsp`");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                content_len = Some(rest.trim().parse::<usize>().expect("invalid Content-Length"));
            }
        }
        let len = content_len.expect("missing Content-Length header");
        let mut buf = vec![0u8; len];
        self.reader
            .read_exact(&mut buf)
            .expect("failed reading LSP body");
        String::from_utf8(buf).expect("non-UTF-8 LSP response")
    }

    fn shutdown(mut self) {
        self.send(r#"{"jsonrpc":"2.0","id":9999,"method":"shutdown","params":null}"#);
        let resp = self.recv();
        assert!(resp.contains("\"id\":9999"), "unexpected shutdown resp: {}", resp);
        self.send(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#);
        drop(self.stdin.take());
        let status = self.child.wait().expect("failed waiting on `zelo lsp`");
        assert!(status.success(), "`zelo lsp` exited with {}", status);
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn path_to_file_uri(path: &Path) -> String {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut out = String::from("file://");
    for &b in canon.to_string_lossy().as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':' | b'@')
        {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn find_needle_lsp_pos(src: &str, needle: &str) -> (u32, u32) {
    for (line_idx, line) in src.lines().enumerate() {
        if let Some(byte_idx) = line.find(needle) {
            let utf16_col: u32 = line[..byte_idx].chars().map(|c| c.len_utf16() as u32).sum();
            return (line_idx as u32, utf16_col);
        }
    }
    panic!("needle `{}` not found in source", needle);
}

fn extract_kv<'a>(line: &'a str, key: &str) -> &'a str {
    let prefix = format!("{}=", key);
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing `{}=` in `{}`", key, line))
}

#[test]
fn multi_file_lsp_qwen_diagnostics_cross_file_definition_and_dot_completion() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let root = repo_root();

    let qwen_path = root.join("examples/llm/qwen_metal4.zl");
    let st_path = root.join("examples/llm/safetensors.zl");
    let tok_path = root.join("examples/llm/tokenizer.zl");

    let qwen_src = fs::read_to_string(&qwen_path).expect("read qwen_metal4.zl");
    let st_src = fs::read_to_string(&st_path).expect("read safetensors.zl");
    let tok_src = fs::read_to_string(&tok_path).expect("read tokenizer.zl");

    let qwen_uri = path_to_file_uri(&qwen_path);
    let st_uri = path_to_file_uri(&st_path);
    let tok_uri = path_to_file_uri(&tok_path);

    let mut lsp = LspSession::spawn(zelo);

    // 1. Initialize and verify `definitionProvider:true` + `completionProvider`
    lsp.send(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#);
    let init_resp = lsp.recv();
    assert!(
        init_resp.contains("\"definitionProvider\":true"),
        "initialize must advertise definitionProvider: {}",
        init_resp
    );

    // 2. Open `examples/llm/qwen_metal4.zl` and assert ZERO false import errors!
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{}","languageId":"zelo","version":1,"text":"{}"}}}}}}"#,
        escape_json(&qwen_uri),
        escape_json(&qwen_src)
    ));
    let diag_notif = lsp.recv();
    assert!(
        diag_notif.contains("\"method\":\"textDocument/publishDiagnostics\"")
            && diag_notif.contains("\"diagnostics\":[]"),
        "qwen_metal4.zl must produce 0 false import/type errors! Got:\n{}",
        diag_notif
    );

    // 3a. Cross-file Go-to-Definition on `st.st_load_f16` -> jumps into `safetensors.zl` at `fn st_load_f16`
    let (call_st_line, call_st_col) = find_needle_lsp_pos(&qwen_src, "st.st_load_f16(");
    let (exp_st_line, _) = find_needle_lsp_pos(&st_src, "fn st_load_f16(");
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
        escape_json(&qwen_uri),
        call_st_line,
        call_st_col + 5 // inside `st_load_f16`
    ));
    let def_st = lsp.recv();
    assert!(
        def_st.contains(&format!("\"uri\":\"{}\"", escape_json(&st_uri)))
            && def_st.contains(&format!("\"line\":{}", exp_st_line)),
        "expected definition in safetensors.zl line {}, got:\n{}",
        exp_st_line,
        def_st
    );

    // 3b. Cross-file Go-to-Definition on `tok.tok_load` -> jumps into `tokenizer.zl` at `fn tok_load`
    let (call_tok_line, call_tok_col) = find_needle_lsp_pos(&qwen_src, "tok.tok_load(");
    let (exp_tok_line, _) = find_needle_lsp_pos(&tok_src, "fn tok_load(");
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
        escape_json(&qwen_uri),
        call_tok_line,
        call_tok_col + 6 // inside `tok_load`
    ));
    let def_tok = lsp.recv();
    assert!(
        def_tok.contains(&format!("\"uri\":\"{}\"", escape_json(&tok_uri)))
            && def_tok.contains(&format!("\"line\":{}", exp_tok_line)),
        "expected definition in tokenizer.zl line {}, got:\n{}",
        exp_tok_line,
        def_tok
    );

    // 3c. Cross-file Go-to-Definition on `use ./safetensors as st` -> jumps to `safetensors.zl`
    let (use_st_line, use_st_col) = find_needle_lsp_pos(&qwen_src, "use ./safetensors as st");
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
        escape_json(&qwen_uri),
        use_st_line,
        use_st_col + 6
    ));
    let def_use = lsp.recv();
    assert!(
        def_use.contains(&format!("\"uri\":\"{}\"", escape_json(&st_uri))),
        "expected `use ./safetensors` definition to target safetensors.zl, got:\n{}",
        def_use
    );

    // 3d. Intra-file Go-to-Definition on `embed_lookup(` call in `qwen_metal4.zl`
    let (decl_emb_line, _) = find_needle_lsp_pos(&qwen_src, "fn embed_lookup(");
    let (call_emb_line, call_emb_col) = find_needle_lsp_pos(&qwen_src, "embed_lookup(");
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","id":5,"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
        escape_json(&qwen_uri),
        call_emb_line,
        call_emb_col + 3
    ));
    let def_intra = lsp.recv();
    assert!(
        def_intra.contains(&format!("\"uri\":\"{}\"", escape_json(&qwen_uri)))
            && def_intra.contains(&format!("\"line\":{}", decl_emb_line)),
        "expected intra-file definition of embed_lookup at line {}, got:\n{}",
        decl_emb_line,
        def_intra
    );

    // 3e. Multi-file inlayHint & hover on `qwen_metal4.zl` must succeed without false errors or imported-span pollution
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","id":6,"method":"textDocument/inlayHint","params":{{"textDocument":{{"uri":"{}"}}}}}}"#,
        escape_json(&qwen_uri)
    ));
    let hints_resp = lsp.recv();
    assert!(
        hints_resp.contains("DBM proved"),
        "expected DBM proved inlay hints on multi-file qwen_metal4.zl, got:\n{}",
        hints_resp
    );
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","id":7,"method":"textDocument/hover","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
        escape_json(&qwen_uri),
        call_st_line,
        call_st_col + 5
    ));
    let hover_resp = lsp.recv();
    assert!(
        hover_resp.contains("st.st_load_f16"),
        "expected cross-file hover signature on st.st_load_f16, got:\n{}",
        hover_resp
    );

    // 4. Context-aware dot completion on module aliases (`st.`, `math.`), `table`, `struct` (+ `impl` method), `Vec`, `Slice`, and `Map`
    //    INCLUDING unsaved trailing-dot buffers, multi-byte UTF-8 lines, unsaved cross-file edits, and missing import resilience!
    let tmp = std::env::temp_dir().join(format!("zelo_lsp_ctx_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");

    let helper_path = tmp.join("helper_mod.zl");
    fs::write(
        &helper_path,
        "const MAGIC_K: i64 = 42\nstruct SharedBox { v: i64 }\nenum Mode { Fast, Safe }\ntrait Measurable { fn measure(self) -> i64 }\ntable Grid { cell: f32 }\nfn helper_scale(x: i64, k: i64) -> i64 {\n    x * k\n}\n",
    )
    .unwrap();
    let helper_uri = path_to_file_uri(&helper_path);

    let main_path = tmp.join("app.zl");
    let main_uri = path_to_file_uri(&main_path);

    // Helper closure to test trailing-dot completion on an unsaved buffer
    let mut query_dot = |req_id: u32, code_with_cursor_marker: &str| -> String {
        let marker = "/*CURSOR*/";
        let (line_0, char_0) = find_needle_lsp_pos(code_with_cursor_marker, marker);
        let clean = code_with_cursor_marker.replacen(marker, "", 1);
        lsp.send(&format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{}","languageId":"zelo","version":{},"text":"{}"}}}}}}"#,
            escape_json(&main_uri),
            req_id,
            escape_json(&clean)
        ));
        let _diag = lsp.recv();
        lsp.send(&format!(
            r#"{{"jsonrpc":"2.0","id":{},"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
            req_id,
            escape_json(&main_uri),
            line_0,
            char_0
        ));
        lsp.recv()
    };

    let base_decls = r#"use ./helper_mod as hm
use std.math

table Particles {
    pos_x: f32,
    vel_y: f32,
}

struct Config {
    hidden_dim: i64,
    eps: f32,
}

impl Config {
    fn scaled_dim(self, mult: i64) -> i64 {
        self.hidden_dim * mult
    }
}
"#;

    // 4a. Imported module alias dot-completion (`hm.`)
    let comp_mod = query_dot(
        10,
        &format!(
            "{}\nfn demo() -> i64 {{\n    hm./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    assert!(
        comp_mod.contains("\"label\":\"helper_scale\"") && !comp_mod.contains("\"label\":\"gpu for\""),
        "module alias `hm.` should suggest `helper_scale` without global keywords:\n{}",
        comp_mod
    );

    // 4b. `std.math` alias dot-completion (`math.`)
    let comp_math = query_dot(
        11,
        &format!(
            "{}\nfn demo() -> i64 {{\n    math./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    assert!(
        comp_math.contains("\"label\":\"gcd\"") && comp_math.contains("\"label\":\"lcm\""),
        "`math.` should suggest std.math functions:\n{}",
        comp_math
    );

    // 4c. `table` parameter dot-completion (`p.` -> SoA columns + `len`, `push`)
    let comp_tbl = query_dot(
        12,
        &format!(
            "{}\nfn demo(mut p: Particles) -> i64 {{\n    p./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    for expected in ["\"label\":\"pos_x\"", "\"label\":\"vel_y\"", "\"label\":\"len\"", "\"label\":\"push\""] {
        assert!(
            comp_tbl.contains(expected),
            "`table` dot-completion missing {}:\n{}",
            expected,
            comp_tbl
        );
    }

    // 4d. `struct` local dot-completion (`cfg.` -> fields `hidden_dim`, `eps` + `impl` method `scaled_dim`)
    let comp_struct = query_dot(
        13,
        &format!(
            "{}\nfn demo() -> i64 {{\n    let cfg = Config {{ hidden_dim: 64, eps: 0.1 as f32 }}\n    cfg./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    for expected in ["\"label\":\"hidden_dim\"", "\"label\":\"eps\"", "\"label\":\"scaled_dim\""] {
        assert!(
            comp_struct.contains(expected),
            "`struct` dot-completion missing {}:\n{}",
            expected,
            comp_struct
        );
    }

    // 4e. `Vec`, `Slice`, and `Map` built-in container method completions (including UTF-8 multi-byte comments on same line!)
    let comp_vec = query_dot(
        14,
        &format!(
            "{}\nfn demo() -> i64 {{\n    var v = Vec<f32>::zeroed(8)\n    /* UTF-8 Ġworld — ✓ 🚀 */ v./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    assert!(
        comp_vec.contains("\"label\":\"len\"") && comp_vec.contains("\"label\":\"push\""),
        "`Vec` dot-completion after multi-byte UTF-8 comment failed:\n{}",
        comp_vec
    );

    let comp_slice = query_dot(
        15,
        &format!(
            "{}\nfn demo(s: Slice<f32>) -> i64 {{\n    s./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    assert!(
        comp_slice.contains("\"label\":\"len\"") && !comp_slice.contains("\"label\":\"push\""),
        "`Slice` dot-completion must include `len` and exclude `push`:\n{}",
        comp_slice
    );

    let comp_map = query_dot(
        16,
        &format!(
            "{}\nfn demo() -> i64 {{\n    var m = Map<str, i64>::new()\n    m./*CURSOR*/\n}}\n",
            base_decls
        ),
    );
    for expected in [
        "\"label\":\"len\"",
        "\"label\":\"insert\"",
        "\"label\":\"get_or\"",
        "\"label\":\"contains\"",
        "\"label\":\"remove\"",
    ] {
        assert!(
            comp_map.contains(expected),
            "`Map` dot-completion missing {}:\n{}",
            expected,
            comp_map
        );
    }

    // 4f. Cross-file Go-to-Definition on imported `struct`, `enum`, `table`, `trait`, and `const`
    let xfile_code = "use ./helper_mod as hm\nimpl Measurable for SharedBox { fn measure(self) -> i64 { self.v + MAGIC_K } }\nfn check(g: Grid, m: Mode) -> i64 { MAGIC_K }\n";
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{}","languageId":"zelo","version":50,"text":"{}"}}}}}}"#,
        escape_json(&main_uri),
        escape_json(xfile_code)
    ));
    let _ = lsp.recv();
    for (req_id, sym_needle, exp_line) in [
        (51u32, "Measurable", 3u32),
        (52u32, "SharedBox", 1u32),
        (53u32, "Grid", 4u32),
        (54u32, "Mode", 2u32),
        (55u32, "MAGIC_K", 0u32),
    ] {
        let (ln, ch) = find_needle_lsp_pos(xfile_code, sym_needle);
        lsp.send(&format!(
            r#"{{"jsonrpc":"2.0","id":{},"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{}"}},"position":{{"line":{},"character":{}}}}}}}"#,
            req_id,
            escape_json(&main_uri),
            ln,
            ch + 1
        ));
        let def_resp = lsp.recv();
        assert!(
            def_resp.contains(&format!("\"uri\":\"{}\"", escape_json(&helper_uri)))
                && def_resp.contains(&format!("\"line\":{}", exp_line)),
            "cross-file definition for `{}` failed (expected helper_mod.zl line {}):\n{}",
            sym_needle,
            exp_line,
            def_resp
        );
    }

    // 5. Unsaved cross-file buffer overlay: add `unsaved_bonus` in memory to `helper_mod.zl` via `didOpen`/`didChange`
    //    WITHOUT writing to disk, and verify `app.zl` sees 0 diagnostics + dot-completes `unsaved_bonus`!
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{}","languageId":"zelo","version":1,"text":"fn helper_scale(x: i64, k: i64) -> i64 {{ x * k }}"}}}}}}"#,
        escape_json(&helper_uri)
    ));
    let _ = lsp.recv();
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"{}","version":2}},"contentChanges":[{{"text":"fn helper_scale(x: i64, k: i64) -> i64 {{ x * k }}\nfn unsaved_bonus(v: i64) -> i64 {{ v + 77 }}"}}]}}}}"#,
        escape_json(&helper_uri)
    ));
    let _ = lsp.recv();

    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"{}","version":99}},"contentChanges":[{{"text":"use ./helper_mod as hm\nfn main() -> i64 {{ hm.unsaved_bonus(10) }}"}}]}}}}"#,
        escape_json(&main_uri)
    ));
    let unsaved_diag = lsp.recv();
    assert!(
        unsaved_diag.contains("\"diagnostics\":[]"),
        "unsaved cross-file edit must typecheck cleanly with 0 errors:\n{}",
        unsaved_diag
    );

    // 6. Missing import resilience: `use ./nonexistent_xyz as bad` must return E0221 diagnostic without panicking
    lsp.send(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"{}","version":100}},"contentChanges":[{{"text":"use ./nonexistent_xyz as bad\nfn main() -> i64 {{ 0 }}"}}]}}}}"#,
        escape_json(&main_uri)
    ));
    let missing_diag = lsp.recv();
    assert!(
        missing_diag.contains("E0221"),
        "expected E0221 diagnostic for missing import, got:\n{}",
        missing_diag
    );

    // 7. Malformed JSON with backslash before multi-byte UTF-8 (`\中` / `\🚀`) MUST NOT panic `zelo lsp`,
    //    and `editors/vscode/*.json` must all be valid RFC 8259 JSON!
    lsp.send("{\"jsonrpc\":\"2.0\",\"id\":701,\"method\":\"textDocument/hover\",\"params\":{\"x\":\"\\中\"}}");
    let bad_esc_resp = lsp.recv();
    assert!(
        bad_esc_resp.contains("\"id\":701"),
        "expected graceful response on malformed UTF-8 escape, got:\n{}",
        bad_esc_resp
    );
    lsp.send("{\"jsonrpc\":\"2.0\",\"id\":702,\"method\":\"textDocument/hover\",\"params\":{\"x\":\"\\🚀\"}}");
    let bad_emoji_resp = lsp.recv();
    assert!(
        bad_emoji_resp.contains("\"id\":702"),
        "expected graceful response on malformed emoji escape, got:\n{}",
        bad_emoji_resp
    );
    lsp.send("{\"jsonrpc\":\"2.0\",\"id\":703,\"method\":\"\\中\",\"params\":{}}");
    let bad_method_resp = lsp.recv();
    assert!(
        bad_method_resp.contains("\"id\":703"),
        "expected graceful response on malformed method UTF-8 escape, got:\n{}",
        bad_method_resp
    );

    let json_val_check = Command::new("python3")
        .args([
            "-c",
            "import json, pathlib, sys\nroot = pathlib.Path(sys.argv[1])\nfor rel in ['editors/vscode/package.json', 'editors/vscode/language-configuration.json', 'editors/vscode/syntaxes/zelo.tmLanguage.json']:\n    json.loads((root / rel).read_text(encoding='utf-8'))\nprint('VSCODE_JSON_OK')\n",
            root.to_str().unwrap(),
        ])
        .output()
        .expect("validate editors/vscode JSON files");
    assert!(
        json_val_check.status.success()
            && String::from_utf8_lossy(&json_val_check.stdout).contains("VSCODE_JSON_OK"),
        "editors/vscode JSON validation failed:\n{}",
        String::from_utf8_lossy(&json_val_check.stderr)
    );

    lsp.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn zero_copy_python_and_swift_host_bindings_end_to_end_metal4() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let root = repo_root();
    let embed_dir = root.join("examples/c_abi_embed");
    let kernel_zl = embed_dir.join("kernel.zl");
    let host_py = embed_dir.join("host.py");
    let host_swift = embed_dir.join("host.swift");

    let tmp = std::env::temp_dir().join(format!("zelo_py_swift_bindings_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");

    let dylib_path = tmp.join("libzelo_embed.dylib");
    let py_bindings = tmp.join("zelo_embed.py");
    let swift_dir = tmp.join("swift_bindings");

    // 1. Compile `examples/c_abi_embed/kernel.zl` with `--lib --release --emit-python --emit-swift`
    let build = Command::new(zelo)
        .args([
            "build",
            "--lib",
            "--release",
            "--no-cache",
            kernel_zl.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--emit-python",
            py_bindings.to_str().unwrap(),
            "--emit-swift",
            swift_dir.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run zelo build --lib");
    assert!(
        build.status.success(),
        "zelo build --lib failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(dylib_path.exists(), "missing dylib");
    assert!(py_bindings.exists(), "missing generated Python bindings");
    assert!(
        swift_dir.join("module.modulemap").exists(),
        "missing generated Swift module.modulemap"
    );
    assert!(
        swift_dir.join("ZeloBindings.swift").exists(),
        "missing generated ZeloBindings.swift"
    );

    // 2. Run `python3 examples/c_abi_embed/host.py` end-to-end on Apple Silicon Metal 4!
    let py_run = Command::new("python3")
        .args([
            host_py.to_str().unwrap(),
            py_bindings.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run python3 host.py");
    assert!(
        py_run.status.success(),
        "python3 host.py failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_run.stdout),
        String::from_utf8_lossy(&py_run.stderr)
    );
    let py_stdout = String::from_utf8_lossy(&py_run.stdout);
    let py_line = py_stdout.trim();
    assert!(
        py_line.starts_with("PYTHON_HOST_OK "),
        "unexpected Python host output: {}",
        py_line
    );
    assert_eq!(extract_kv(py_line, "n"), "8192");
    assert_eq!(extract_kv(py_line, "stepped"), "8192");
    assert_eq!(extract_kv(py_line, "gpu_n"), "8192");
    assert_eq!(extract_kv(py_line, "zero_copy"), "1");
    assert_eq!(extract_kv(py_line, "aligned_16k"), "1");
    let py_dot: f64 = extract_kv(py_line, "dot").parse().expect("valid py dot");
    assert!(
        (py_dot - 20484.125).abs() < 1e-6,
        "expected exact dot == 20484.125 from Python host, got {}",
        py_dot
    );

    // 2b. Verify Python `UnifiedArray` post-close UAF guard + ergonomic `UnifiedArray` direct passing + `ZeloTable.alloc` cleanup
    let py_safety = Command::new("python3")
        .args([
            "-c",
            r#"
import importlib.util, sys
spec = importlib.util.spec_from_file_location("zb", sys.argv[1])
zb = importlib.util.module_from_spec(spec)
sys.modules["zb"] = zb
spec.loader.exec_module(zb)

with zb.UnifiedArray(16, "f32") as a, zb.UnifiedArray(16, "f32") as b:
    assert a.is_16k_aligned and b.is_16k_aligned
    for i in range(16):
        a[i] = 2.0
        b[i] = 3.0
    # Pass UnifiedArray directly (auto-wrapped in ZeloSlice_f32 with zero copy)
    assert zb.saxpy_gpu(b, a, 0.5, 16) == 16
    zb.gpu_sync()
    assert zb.dot_slice_cpu(a, b) == 128.0

assert a.ptr == 0 and b.ptr == 0
try:
    _ = a[0]
    raise AssertionError("expected ValueError on freed UnifiedArray")
except ValueError:
    pass

with zb.ZeloTable_Particles.alloc(32) as tbl:
    assert zb.step_particles_cpu(tbl, 0.5) == 32
assert all(c.ptr == 0 for c in tbl._columns)

# Verify exported memoryview keeps Unified Memory alive after UnifiedArray wrapper drops (zero UAF, clean GC free)
def _detached_view():
    arr = zb.UnifiedArray(8, "f16")
    mv = arr.memoryview()
    mv[0] = 1.5
    mv[7] = -2.25
    return mv

import gc
detached = _detached_view()
gc.collect()
assert detached[0] == 1.5 and detached[7] == -2.25
detached.release()
del detached
gc.collect()

# Zero-length UnifiedArray edge case
with zb.UnifiedArray(0, "f32") as empty_arr:
    assert empty_arr.is_16k_aligned and len(empty_arr.memoryview()) == 0
assert empty_arr.ptr == 0
print("PY_SAFETY_OK")
"#,
            py_bindings.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run python safety probe");
    assert!(
        py_safety.status.success()
            && String::from_utf8_lossy(&py_safety.stdout).contains("PY_SAFETY_OK"),
        "Python safety probe failed:\n{}\n{}",
        String::from_utf8_lossy(&py_safety.stdout),
        String::from_utf8_lossy(&py_safety.stderr)
    );

    // 3. Compile & run `examples/c_abi_embed/host.swift` via `swiftc` end-to-end on Apple Silicon Metal 4!
    let swift_bin = tmp.join("swift_host");
    let sc = Command::new("swiftc")
        .args([
            "-O",
            "-I",
            swift_dir.to_str().unwrap(),
            "-L",
            tmp.to_str().unwrap(),
            "-lzelo_embed",
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            tmp.to_str().unwrap(),
            swift_dir.join("ZeloBindings.swift").to_str().unwrap(),
            host_swift.to_str().unwrap(),
            "-o",
            swift_bin.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke swiftc");
    assert!(
        sc.status.success(),
        "swiftc host.swift failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&sc.stdout),
        String::from_utf8_lossy(&sc.stderr)
    );

    let swift_run = Command::new(&swift_bin)
        .output()
        .expect("failed to execute swift_host");
    assert!(
        swift_run.status.success(),
        "swift_host failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&swift_run.stdout),
        String::from_utf8_lossy(&swift_run.stderr)
    );
    let sw_stdout = String::from_utf8_lossy(&swift_run.stdout);
    let sw_line = sw_stdout.trim();
    assert!(
        sw_line.starts_with("SWIFT_HOST_OK "),
        "unexpected Swift host output: {}",
        sw_line
    );
    assert_eq!(extract_kv(sw_line, "n"), "8192");
    assert_eq!(extract_kv(sw_line, "stepped"), "8192");
    assert_eq!(extract_kv(sw_line, "gpu_n"), "8192");
    assert_eq!(extract_kv(sw_line, "zero_copy"), "1");
    assert_eq!(extract_kv(sw_line, "aligned_16k"), "1");
    let sw_dot: f64 = extract_kv(sw_line, "dot").parse().expect("valid swift dot");
    assert!(
        (sw_dot - 20484.125).abs() < 1e-6,
        "expected exact dot == 20484.125 from Swift host, got {}",
        sw_dot
    );

    // 4. Also verify `--emit-swift <out.swift>` single-file output mode
    let single_swift_dir = tmp.join("swift_single");
    let single_swift_file = single_swift_dir.join("CustomKernel.swift");
    let build_single = Command::new(zelo)
        .args([
            "build",
            "--lib",
            "--release",
            kernel_zl.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--emit-swift",
            single_swift_file.to_str().unwrap(),
        ])
        .output()
        .expect("zelo build --lib --emit-swift file.swift");
    assert!(
        build_single.status.success()
            && single_swift_file.exists()
            && single_swift_dir.join("module.modulemap").exists(),
        "single-file --emit-swift failed:\n{}",
        String::from_utf8_lossy(&build_single.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn c_abi_struct_str_bool_and_buffer_overloads_python_and_swift() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_py_swift_struct_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("create temp dir");

    let zl_path = tmp.join("struct_lib.zl");
    fs::write(
        &zl_path,
        r#"
use std.str

struct Stats {
    sum: f64,
    count: i64,
    valid: bool,
}

pub fn summarize_f64(data: Slice<f64>, mut out_stats: Stats, tag: str) -> i64 {
    let n = data.len()
    var acc: f64 = 0.0
    for i in 0..n {
        acc += data[i]
    }
    out_stats.sum = acc
    out_stats.count = n
    out_stats.valid = n > 0
    n + str.len(tag)
}
"#,
    )
    .unwrap();

    let dylib_path = tmp.join("libstruct_lib.dylib");
    let py_path = tmp.join("struct_lib.py");
    let swift_dir = tmp.join("swift_struct");

    let build = Command::new(zelo)
        .args([
            "build",
            "--lib",
            "--release",
            "--no-cache",
            zl_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--emit-python",
            py_path.to_str().unwrap(),
            "--emit-swift",
            swift_dir.to_str().unwrap(),
        ])
        .output()
        .expect("build struct_lib");
    assert!(
        build.status.success(),
        "build struct_lib failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );

    // 1. Verify Python `ZeloStruct_Stats` + `str` + `UnifiedArray("f64")`
    let py_check = Command::new("python3")
        .args([
            "-c",
            r#"
import importlib.util, sys
spec = importlib.util.spec_from_file_location("sl", sys.argv[1])
sl = importlib.util.module_from_spec(spec)
sys.modules["sl"] = sl
spec.loader.exec_module(sl)

with sl.UnifiedArray(4, "f64") as buf:
    mv = buf.memoryview()
    mv[0], mv[1], mv[2], mv[3] = 1.25, 2.5, 3.75, 4.5
    del mv
    st = sl.ZeloStruct_Stats(0.0, 0, False)
    rc = sl.summarize_f64(buf, st, "zelo!")
    assert rc == 9, rc
    assert st.sum == 12.0 and st.count == 4 and st.valid is True, (st.sum, st.count, st.valid)
print("PY_STRUCT_OK")
"#,
            py_path.to_str().unwrap(),
        ])
        .output()
        .expect("python struct check");
    assert!(
        py_check.status.success()
            && String::from_utf8_lossy(&py_check.stdout).contains("PY_STRUCT_OK"),
        "python struct check failed:\n{}\n{}",
        String::from_utf8_lossy(&py_check.stdout),
        String::from_utf8_lossy(&py_check.stderr)
    );

    // 2. Verify Swift `ZeloStruct_Stats` + `String` + `ZeloUnifiedBuffer<Double>` overload + ARC `deinit`
    let swift_host = tmp.join("struct_host.swift");
    fs::write(
        &swift_host,
        r#"
@main
enum StructHost {
    static func runOnce() -> Bool {
        let buf = ZeloUnifiedBuffer<Double>(count: 4)
        buf[0] = 1.25
        buf[1] = 2.5
        buf[2] = 3.75
        buf[3] = 4.5
        var st = ZeloStruct_Stats(sum: 0.0, count: 0, valid: false)
        let rc = summarize_f64(buf, &st, "zelo!")
        return buf.is16kAligned && rc == 9 && st.sum == 12.0 && st.count == 4 && st.valid
    }
    static func main() {
        // Exercise ARC `deinit` across 64 scoped Unified Memory allocations without manual `.free()`
        for _ in 0..<64 {
            precondition(runOnce(), "StructHost verification failed")
        }
        print("SWIFT_STRUCT_OK")
    }
}
"#,
    )
    .unwrap();

    let swift_bin = tmp.join("struct_host_bin");
    let sc = Command::new("swiftc")
        .args([
            "-O",
            "-I",
            swift_dir.to_str().unwrap(),
            "-L",
            tmp.to_str().unwrap(),
            "-lstruct_lib",
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            tmp.to_str().unwrap(),
            swift_dir.join("ZeloBindings.swift").to_str().unwrap(),
            swift_host.to_str().unwrap(),
            "-o",
            swift_bin.to_str().unwrap(),
        ])
        .output()
        .expect("swiftc struct_host");
    assert!(
        sc.status.success(),
        "swiftc struct_host failed:\n{}",
        String::from_utf8_lossy(&sc.stderr)
    );
    let sr = Command::new(&swift_bin).output().expect("run struct_host_bin");
    assert!(
        sr.status.success()
            && String::from_utf8_lossy(&sr.stdout).contains("SWIFT_STRUCT_OK"),
        "struct_host_bin failed:\n{}\n{}",
        String::from_utf8_lossy(&sr.stdout),
        String::from_utf8_lossy(&sr.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cross_feature_synergy_lsp_ffi_tensor_gpu_rowpar_raii_and_dwarf() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_v13_synergy_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Multi-file workspace combining `extern "C" fn` (`with ffi`), `Ptr<u8>`, `std.tensor` (`View2D`),
    //    Metal 4 256-thread `zl_gpu_rowpar_*` reduction, and nested RAII `struct` + `Result` drops.
    let c_ext_path = tmp.join("c_ext.zl");
    let c_ext_src = r#"@link_name("strlen")
extern "C" fn c_strlen(s: Ptr<u8>) -> i64 with ffi

@link("z")
@link_name("compress")
extern "C" fn z_compress(dest: MutPtr<u8>, mut dest_len: u64, src: Ptr<u8>, src_len: u64) -> i32 with ffi
"#;
    fs::write(&c_ext_path, c_ext_src).unwrap();

    let app_path = tmp.join("synergy_app.zl");
    let app_src = r#"use ./c_ext as cx
use std.tensor as tensor

struct CompressBox {
    buf: Vec<u8>,
    dest_len: u64,
}

struct GpuWorkspace {
    mat: Vec<f32>,
    row_sums: Vec<f32>,
}

fn escaped_str_ptr(tag: i64) -> Ptr<u8> with ffi {
    let s = f"zelo_v13_tag_{tag}"
    s.as_ptr()
}

fn run_synergy() -> Result<i64, str> with ffi {
    let p0 = escaped_str_ptr(42)
    let len0 = cx.c_strlen(p0)
    if p0.is_null() || len0 != 15 {
        return Result<i64, str>::Err("escaped_str_ptr failed")
    }

    var loop_ptr = Ptr<u8>::null()
    for it in 0..8 {
        let msg = f"iter_payload_{it}"
        loop_ptr = msg.as_ptr()
    }
    let loop_len = cx.c_strlen(loop_ptr)
    if loop_len != 14 {
        return Result<i64, str>::Err("loop_ptr arena escape failed")
    }

    var src = Vec<u8>::zeroed(64)
    for i in 0..64 {
        src[i] = ((i & 7) + 65) as u8
    }
    var cbox = CompressBox {
        buf: Vec<u8>::zeroed(128),
        dest_len: 128 as u64,
    }
    let zrc = cx.z_compress(cbox.buf.as_mut_ptr(), mut cbox.dest_len, src.as_ptr(), 64 as u64)
    if zrc != 0 || cbox.dest_len == (0 as u64) || cbox.dest_len >= (64 as u64) {
        return Result<i64, str>::Err("zlib field mut out-ptr failed")
    }

    var gw = GpuWorkspace {
        mat: Vec<f32>::zeroed(4 * 300),
        row_sums: Vec<f32>::zeroed(4),
    }
    var view = tensor.view2d(mut gw.mat[0..1200], 4, 300)
    for r in 0..4 {
        for c in 0..300 {
            view.set(r, c, ((r + 1) as f32) * 0.5)
        }
    }
    let mref = gw.mat
    var out = gw.row_sums
    gpu for row in 0..4 {
        var acc: f32 = 0.0
        for c in 0..300 {
            acc += mref[row * 300 + c]
        }
        out[row] = acc
    }
    let total = (out[0] + out[1] + out[2] + out[3]) as i64
    Result<i64, str>::Ok(total + len0 + loop_len)
}

fn main() -> i64 with io, ffi {
    match run_synergy() {
        Result::Ok(v) => {
            println_i64(v)
            0
        },
        Result::Err(e) => {
            println_str(e)
            1
        },
    }
}
"#;
    fs::write(&app_path, app_src).unwrap();

    // 2. Verify `zelo lsp` multi-file `extern "C"` capability firewall (`E0402`), zero false diagnostics
    //    when allowed, cross-file `definition`/`hover` on `cx.c_strlen`, and dot-completion on `View2D` & `Ptr<u8>`!
    let toml_path = tmp.join("zelo.toml");
    fs::write(
        &toml_path,
        "[package]\nname = \"synergy\"\nversion = \"0.1.0\"\n\n[capabilities]\nallow = [\"io\"]\n",
    )
    .unwrap();

    let app_uri = path_to_file_uri(&app_path);
    let c_ext_uri = path_to_file_uri(&c_ext_path);
    let mut lsp = LspSession::spawn(zelo);
    lsp.send(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#);
    let init_resp = lsp.recv();
    assert!(init_resp.contains("\"version\":\"1.5.0\""), "init: {}", init_resp);

    lsp.send(&format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{{\"textDocument\":{{\"uri\":\"{}\",\"languageId\":\"zelo\",\"version\":1,\"text\":\"{}\"}}}}}}",
        escape_json(&app_uri),
        escape_json(app_src)
    ));
    let diag_denied = lsp.recv();
    assert!(
        diag_denied.contains("E0402"),
        "expected E0402 when zelo.toml omits `ffi`, got: {}",
        diag_denied
    );

    // Grant `ffi` in `zelo.toml` and trigger `didChange`: diagnostics must clear to `[]`!
    fs::write(
        &toml_path,
        "[package]\nname = \"synergy\"\nversion = \"0.1.0\"\n\n[capabilities]\nallow = [\"io\", \"ffi\"]\n",
    )
    .unwrap();
    lsp.send(&format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{{\"textDocument\":{{\"uri\":\"{}\",\"version\":2}},\"contentChanges\":[{{\"text\":\"{}\"}}]}}}}",
        escape_json(&app_uri),
        escape_json(app_src)
    ));
    let diag_ok = lsp.recv();
    assert!(
        diag_ok.contains("\"diagnostics\":[]"),
        "expected clean LSP diagnostics once `ffi` is allowed, got: {}",
        diag_ok
    );

    // Cross-file `textDocument/definition` & `textDocument/hover` on `cx.c_strlen`
    let (def_line, def_col) = find_needle_lsp_pos(app_src, "c_strlen(p0)");
    lsp.send(&format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/definition\",\"params\":{{\"textDocument\":{{\"uri\":\"{}\"}},\"position\":{{\"line\":{},\"character\":{}}}}}}}",
        escape_json(&app_uri),
        def_line,
        def_col + 2
    ));
    let def_resp = lsp.recv();
    assert!(
        def_resp.contains(&c_ext_uri),
        "expected cross-file jump to c_ext.zl extern fn, got: {}",
        def_resp
    );

    lsp.send(&format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/hover\",\"params\":{{\"textDocument\":{{\"uri\":\"{}\"}},\"position\":{{\"line\":{},\"character\":{}}}}}}}",
        escape_json(&app_uri),
        def_line,
        def_col + 2
    ));
    let hover_resp = lsp.recv();
    assert!(
        hover_resp.contains("extern") && hover_resp.contains("c_strlen"),
        "expected extern fn hover signature, got: {}",
        hover_resp
    );

    // Dot-completion on `view.` (`View2D<f32>`) and `p0.` (`Ptr<u8>`)
    let (vline, vcol) = find_needle_lsp_pos(app_src, "view.set(");
    lsp.send(&format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"textDocument/completion\",\"params\":{{\"textDocument\":{{\"uri\":\"{}\"}},\"position\":{{\"line\":{},\"character\":{}}}}}}}",
        escape_json(&app_uri),
        vline,
        vcol + 5
    ));
    let vcomp = lsp.recv();
    for m in ["\"label\":\"get\"", "\"label\":\"set\"", "\"label\":\"row\"", "\"label\":\"rows\""] {
        assert!(vcomp.contains(m), "View2D dot-completion missing {}: {}", m, vcomp);
    }

    let (pline, pcol) = find_needle_lsp_pos(app_src, "p0.is_null()");
    lsp.send(&format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"textDocument/completion\",\"params\":{{\"textDocument\":{{\"uri\":\"{}\"}},\"position\":{{\"line\":{},\"character\":{}}}}}}}",
        escape_json(&app_uri),
        pline,
        pcol + 3
    ));
    let pcomp = lsp.recv();
    assert!(
        pcomp.contains("\"label\":\"is_null\"") && pcomp.contains("\"label\":\"addr\""),
        "Ptr<u8> dot-completion missing methods: {}",
        pcomp
    );
    lsp.shutdown();

    // 3. Compile & execute with `--release` + `ZELO_DSYM=1` and verify:
    //    - `zl_gpu_rowpar_` 256-thread Metal 4 kernel lowering
    //    - Exact FFI + zlib + View2D + GPU sum (`(150 + 300 + 450 + 600) + 15 + 14 = 1529`)
    //    - DWARF `.dSYM` resolves `synergy_app.zl` source lines!
    let bin_path = tmp.join("synergy_bin");
    let build = Command::new(zelo)
        .env("ZELO_DSYM", "1")
        .args([
            "build",
            "--release",
            "--no-cache",
            app_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("build synergy_app");
    assert!(
        build.status.success(),
        "build synergy_app failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let bin_bytes = fs::read(&bin_path).expect("read synergy_bin");
    assert!(
        bin_bytes.windows(b"zl_gpu_rowpar_".len()).any(|w| w == b"zl_gpu_rowpar_"),
        "expected Metal 4 row-parallel `zl_gpu_rowpar_` kernel in unified binary"
    );

    let run = Command::new(&bin_path).output().expect("run synergy_bin");
    assert!(
        run.status.success() && String::from_utf8_lossy(&run.stdout).trim() == "1529",
        "expected 1529 from unified FFI+Tensor+Metal4+RAII binary, got:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let dsym_path = tmp.join("synergy_bin.dSYM");
    let dd = Command::new("/usr/bin/dwarfdump")
        .args(["--debug-info", "--debug-line", dsym_path.to_str().unwrap()])
        .output()
        .expect("dwarfdump synergy_bin.dSYM");
    let dd_out = String::from_utf8_lossy(&dd.stdout);
    assert!(
        dd.status.success() && dd_out.contains("synergy_app.zl") && dd_out.contains("zelo 1.5.0"),
        "dwarfdump missing synergy_app.zl or zelo 1.5.0:\n{}",
        dd_out
    );

    let _ = fs::remove_dir_all(&tmp);
}

