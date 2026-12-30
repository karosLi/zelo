use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zelo_v17_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

#[test]
fn v17_stream_fusion_zero_alloc_direct_arm64_and_closed_form_synergy() {
    let dir = tmp_dir("stream_fusion");
    let src_path = dir.join("stream_fusion.zl");
    let bin_dev = dir.join("stream_dev");
    let bin_rel = dir.join("stream_rel");
    fs::write(
        &src_path,
        r#"
fn main() -> i64 with io {
    // 1. Range pipeline: skip + take + filter + map + sum
    let r1 = (0..100).skip(5).take(40).filter(|x| (x & 1) == 0).map(|x| x * 3).sum()
    // 2. Inclusive range + enumerate + fold
    let r2 = (1..=10).enumerate().fold(0, |acc, idx, x| acc + idx * 100 + x)
    // 3. str.bytes() stream
    let bsum = "ABC".bytes().sum()
    // 4. Parallel stream consumers
    let psum = (0..1000).filter(|x| (x & 3) == 0).map(|x| x * 2).par_sum()
    let pcnt = (0..1000).filter(|x| x % 7 == 0).par_count()
    let pmax = (0..500).map(|x| x * 3 + 1).par_max(-1)

    println_i64(r1)
    println_i64(r2)
    println_i64(bsum)
    println_i64(psum)
    println_i64(pcnt)
    println_i64(pmax)
    0
}
"#,
    )
    .unwrap();

    let bd = Command::new(zelo_bin())
        .args(["build", "--dev", "--no-cache", src_path.to_str().unwrap(), "-o", bin_dev.to_str().unwrap()])
        .output()
        .unwrap();
    let bd_out = String::from_utf8_lossy(&bd.stdout);
    assert!(
        bd.status.success() && bd_out.contains("direct ARM64 Mach-O"),
        "expected direct ARM64 Mach-O for stream_fusion.zl:\nstdout: {}\nstderr: {}",
        bd_out,
        String::from_utf8_lossy(&bd.stderr)
    );

    let br = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", src_path.to_str().unwrap(), "-o", bin_rel.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(br.status.success(), "release build failed:\n{}", String::from_utf8_lossy(&br.stderr));

    let rd = Command::new(&bin_dev).output().unwrap();
    let rr = Command::new(&bin_rel).output().unwrap();
    assert!(rd.status.success() && rr.status.success());
    let sd = String::from_utf8_lossy(&rd.stdout);
    let sr = String::from_utf8_lossy(&rr.stdout);
    assert_eq!(sd, sr, "Direct ARM64 vs LLVM mismatch");
    // "ABC" = 65 + 66 + 67 = 198
    assert!(sr.lines().any(|l| l == "198"), "expected byte sum 198 in:\n{}", sr);

    // 5. Collect + Vec.iter() + Slice.iter() + any/all/min_or/max_or (LLVM 22 --release)
    let col_zl = dir.join("stream_collect.zl");
    let col_bin = dir.join("stream_collect");
    fs::write(
        &col_zl,
        r#"
fn main() -> i64 with io {
    let v = (0..20).filter(|x| x % 3 == 0).map(|x| x + 1).collect()
    let vsum = v.iter().map(|x| x * x).sum()
    let ssum = v[1..v.len()].iter().count()
    let vmin = v.iter().min_or(-1)
    let vmax = v.iter().max_or(-1)
    let has_10 = v.iter().any(|x| x == 10)
    let all_pos = v.iter().all(|x| x > 0)
    assert ssum == 6
    assert vmin == 1
    assert vmax == 19
    assert has_10
    assert all_pos
    println_i64(vsum)
    0
}
"#,
    )
    .unwrap();
    let bcol = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", col_zl.to_str().unwrap(), "-o", col_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bcol.status.success(), "{}", String::from_utf8_lossy(&bcol.stderr));
    let rcol = Command::new(&col_bin).output().unwrap();
    assert!(rcol.status.success());

    // Closed-form synergy: 10^9-element fused stream -> O(log M) floor_sum!
    let cf_zl = dir.join("stream_cf.zl");
    let cf_bin = dir.join("stream_cf");
    let cf_nope = dir.join("stream_cf_nope");
    fs::write(
        &cf_zl,
        r#"
fn run(n: i64) -> i64 {
    (0..n).map(|i| i * 17 + 5).map(|x| x % 997).sum()
}
fn main() -> i64 with io {
    println_i64(run(1000000000))
    0
}
"#,
    )
    .unwrap();
    let bc = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", cf_zl.to_str().unwrap(), "-o", cf_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bc.status.success(), "{}", String::from_utf8_lossy(&bc.stderr));
    let _ = Command::new(&cf_bin).output().unwrap(); // warm OS AMFI/dyld cache
    let t0 = Instant::now();
    let rc = Command::new(&cf_bin).output().unwrap();
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(rc.status.success());
    let out_cf = String::from_utf8_lossy(&rc.stdout).trim().to_string();
    assert_eq!(out_cf, "497999992656");
    assert!(elapsed_ms < 250, "expected O(log M) closed form < 250ms, got {}ms", elapsed_ms);

    // Smaller N parity check with --no-proof-elision
    let small_zl = dir.join("stream_cf_small.zl");
    fs::write(
        &small_zl,
        r#"
fn main() -> i64 with io {
    println_i64((0..100000).map(|i| i * 17 + 5).map(|x| x % 997).sum())
    0
}
"#,
    )
    .unwrap();
    let bnp = Command::new(zelo_bin())
        .args(["build", "--release", "--no-proof-elision", "--no-cache", small_zl.to_str().unwrap(), "-o", cf_nope.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bnp.status.success());
    let rnp = Command::new(&cf_nope).output().unwrap();
    assert!(rnp.status.success());
    let mut exp: i64 = 0;
    for i in 0..100000i64 {
        exp += (i * 17 + 5) % 997;
    }
    assert_eq!(String::from_utf8_lossy(&rnp.stdout).trim(), exp.to_string());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v17_simd_regex_and_streaming_json_query_parity_and_redos_immunity() {
    let dir = tmp_dir("regex_json");
    let log_path = dir.join("server.log");
    let mut log_buf = String::with_capacity(2 * 1024 * 1024);
    let mut expected_err_or_fatal = 0i64;
    let mut expected_struct = 0i64;
    let mut expected_lit = 0i64;
    for i in 0..25000usize {
        if i % 100 == 0 {
            log_buf.push_str(&format!("[2026-12-29] ERROR user_{}: timeout CRITICAL_AUTH_TOKEN_EXPIRED\n", i));
            expected_err_or_fatal += 1;
            expected_struct += 1;
            expected_lit += 1;
        } else if i % 37 == 0 {
            log_buf.push_str(&format!("[2026-12-29] FATAL user_{}: panic in worker\n", i));
            expected_err_or_fatal += 1;
        } else if i % 19 == 0 {
            log_buf.push_str(&format!("[2026-12-29] WARN user_{}: retry\n", i));
        } else {
            log_buf.push_str(&format!("[2026-12-29] INFO user_{}: ok latency={}ms\n", i, (i % 50)));
        }
    }
    fs::write(&log_path, &log_buf).unwrap();

    let src_path = dir.join("regex_json.zl");
    let bin_path = dir.join("regex_json");
    fs::write(
        &src_path,
        format!(
            r#"
use std.regex
use std.json
use std.fs

fn main() -> i64 with io, fs.Read {{
    let p = "{}"
    let raw = fs.read_u8_slice(p, 0, fs.file_size(p))
    let view = raw[0..raw.len()]

    let l_lit = regex.count_lines("CRITICAL_AUTH_TOKEN_EXPIRED", view)
    let p_lit = regex.par_count_lines("CRITICAL_AUTH_TOKEN_EXPIRED", view)
    let f_lit = regex.grep_file_count("CRITICAL_AUTH_TOKEN_EXPIRED", p)
    assert l_lit == p_lit && p_lit == f_lit

    let l_alt = regex.count_lines("ERROR|FATAL|PANIC", view)
    let p_alt = regex.par_count_lines("ERROR|FATAL|PANIC", view)
    let f_alt = regex.grep_file_count("ERROR|FATAL|PANIC", p)
    assert l_alt == p_alt && p_alt == f_alt

    let l_st = regex.count_lines("^\\[2026-[0-9]{{2}}-[0-9]{{2}}\\] (ERROR|FATAL) user_[0-9]+: timeout", view)
    let p_st = regex.par_count_lines("^\\[2026-[0-9]{{2}}-[0-9]{{2}}\\] (ERROR|FATAL) user_[0-9]+: timeout", view)
    assert l_st == p_st

    // ReDoS immunity: linear-time NFA/DFA completes in microseconds
    let redos_hit = regex.is_match("(a+)+b", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaac")
    assert !redos_hit

    // On-demand JSON query with adversarial nested keys & escaped quotes
    let j = "{{\"meta\":{{\"env\":\"prod\"}},\"records\":[{{\"status\":\"ok\",\"meta\":{{\"status\":\"err\",\"latency\":9999}},\"note\":\"a \\\"quote\\\" here\",\"latency\":10}},{{\"latency\":25,\"status\":\"err\"}},{{\"status\":\"ok\",\"latency\":15}}]}}"
    let jb = __rt_str_to_u8_vec(j)
    let jv = jb[0..jb.len()]
    assert str_eq(json.query_str(jv, ".meta.env"), "prod")
    assert json.query_i64(jv, ".records[0].latency", -1) == 10
    assert json.stream_sum_i64(jv, ".records", "latency") == 50
    assert json.stream_count_eq(jv, ".records", "status", "ok") == 2
    assert json.stream_filter_sum_i64(jv, ".records", "status", "ok", "latency") == 25
    assert json.stream_filter_sum_i64(jv, ".records", "status", "err", "latency") == 25

    println_i64(f_lit)
    println_i64(f_alt)
    println_i64(l_st)
    0
}}
"#,
            log_path.display()
        ),
    )
    .unwrap();

    let b = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", src_path.to_str().unwrap(), "-o", bin_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b.status.success(), "build failed:\nstdout: {}\nstderr: {}", String::from_utf8_lossy(&b.stdout), String::from_utf8_lossy(&b.stderr));
    let t0 = Instant::now();
    let r = Command::new(&bin_path).output().unwrap();
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(r.status.success(), "run failed:\nstderr: {}", String::from_utf8_lossy(&r.stderr));
    assert!(elapsed_ms < 2000, "unexpectedly slow regex/ReDoS test: {}ms", elapsed_ms);
    let lines: Vec<&str> = std::str::from_utf8(&r.stdout).unwrap().lines().collect();
    assert_eq!(lines[0], expected_lit.to_string());
    assert_eq!(lines[1], expected_err_or_fatal.to_string());
    assert_eq!(lines[2], expected_struct.to_string());

    // Negative capability test: grep_file_count without `with fs.Read` -> E0401
    let bad_cap = dir.join("bad_cap.zl");
    fs::write(
        &bad_cap,
        r#"
use std.regex
fn main() -> i64 {
    regex.grep_file_count("foo", "/tmp/nonexistent")
}
"#,
    )
    .unwrap();
    let bc = Command::new(zelo_bin()).args(["check", bad_cap.to_str().unwrap()]).output().unwrap();
    let bc_err = format!("{}{}", String::from_utf8_lossy(&bc.stdout), String::from_utf8_lossy(&bc.stderr));
    assert!(!bc.status.success() && bc_err.contains("E0401"), "expected E0401, got:\n{}", bc_err);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v17_algebraic_effects_monomorphized_state_recursion_and_e0401() {
    let dir = tmp_dir("effects");
    let src_path = dir.join("effects.zl");
    let bin_dev = dir.join("effects_dev");
    let bin_rel = dir.join("effects_rel");
    fs::write(
        &src_path,
        r#"
effect Ask {
    fn ask() -> i64
}

effect State {
    fn get() -> i64
    fn put(v: i64) -> void
}

fn sum_down(n: i64) -> i64 with State, Ask {
    if n <= 0 {
        return perform State::get()
    }
    let cur = perform State::get()
    let bias = perform Ask::ask()
    perform State::put(cur + n + bias)
    sum_down(n - 1)
}

fn nested_ask() -> i64 with Ask {
    let outer = perform Ask::ask()
    let inner = handle {
        perform Ask::ask() + 1
    } with Ask {
        ask() => resume(perform Ask::ask() * 10),
    }
    outer + inner
}

fn main() -> i64 with io {
    var st: i64 = 0
    let s = handle {
        sum_down(10)
    } with Ask {
        ask() => 2,
    } with State {
        get() => st,
        put(v) => { st = v },
    }
    let nval = handle {
        nested_ask()
    } with Ask {
        ask() => 5,
    }
    println_i64(s)
    println_i64(st)
    println_i64(nval)
    0
}
"#,
    )
    .unwrap();

    let bd = Command::new(zelo_bin())
        .args(["build", "--dev", "--no-cache", src_path.to_str().unwrap(), "-o", bin_dev.to_str().unwrap()])
        .output()
        .unwrap();
    let bd_out = String::from_utf8_lossy(&bd.stdout);
    assert!(
        bd.status.success() && bd_out.contains("direct ARM64 Mach-O"),
        "expected direct ARM64 Mach-O for effects.zl:\nstdout: {}\nstderr: {}",
        bd_out,
        String::from_utf8_lossy(&bd.stderr)
    );
    let br = Command::new(zelo_bin())
        .args(["build", "--release", "--no-cache", src_path.to_str().unwrap(), "-o", bin_rel.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(br.status.success(), "{}", String::from_utf8_lossy(&br.stderr));

    let rd = Command::new(&bin_dev).output().unwrap();
    let rr = Command::new(&bin_rel).output().unwrap();
    assert!(rd.status.success() && rr.status.success());
    let sd = String::from_utf8_lossy(&rd.stdout);
    let sr = String::from_utf8_lossy(&rr.stdout);
    assert_eq!(sd, sr);
    // sum(1..=10) + 10*2 = 55 + 20 = 75; nested = 5 + (5*10 + 1) = 56
    assert_eq!(sr.trim(), "75\n75\n56");

    // Negative tests: E0401 unhandled perform, E0401 escaping main, E0232 immutable let mutation, E0236 non-tail resume
    let cases = [
        ("unhandled_perform.zl", "E0401", "effect Ask { fn ask() -> i64 }\nfn f() -> i64 { perform Ask::ask() }\nfn main() -> i64 { 0 }\n"),
        ("escape_main.zl", "E0401", "effect Ask { fn ask() -> i64 }\nfn main() -> i64 with Ask { perform Ask::ask() }\n"),
        ("mut_let.zl", "E0232", "effect Set { fn set(v: i64) -> void }\nfn main() -> i64 { let x: i64 = 0\n handle { perform Set::set(1) } with Set { set(v) => { x = v } }\n x }\n"),
        ("nontail_resume.zl", "E0236", "effect Ask { fn ask() -> i64 }\nfn main() -> i64 { handle { perform Ask::ask() } with Ask { ask() => { let r = resume(1)\n r + 1 } } }\n"),
    ];
    for (fname, want_code, code) in cases {
        let p = dir.join(fname);
        fs::write(&p, code).unwrap();
        let o = Command::new(zelo_bin()).args(["check", p.to_str().unwrap()]).output().unwrap();
        let msg = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(!o.status.success() && msg.contains(want_code), "case {} expected {}, got:\n{}", fname, want_code, msg);
    }

    // Verify sidra_showcase.zl compiles on Direct ARM64
    let showcase = repo_root().join("examples/sidra_showcase.zl");
    let show_bin = dir.join("sidra_dev");
    let bs = Command::new(zelo_bin())
        .args(["build", "--dev", "--no-cache", showcase.to_str().unwrap(), "-o", show_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        bs.status.success() && String::from_utf8_lossy(&bs.stdout).contains("direct ARM64 Mach-O"),
        "expected sidra_showcase.zl direct ARM64:\n{}\n{}",
        String::from_utf8_lossy(&bs.stdout),
        String::from_utf8_lossy(&bs.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}
