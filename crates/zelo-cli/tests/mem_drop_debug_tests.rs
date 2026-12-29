use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn zelo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zelo"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zelo_mem_drop_dbg_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("failed to create temp test dir");
    dir
}

fn compile_and_run_c_host(dir: &Path, c_src_path: &Path, dylib_path: &Path) -> std::process::Output {
    let host_bin = dir.join("c_host_bin");
    let dylib_dir = dylib_path.parent().unwrap();
    let status = Command::new("/usr/bin/clang")
        .args(["-O2", "-Wall", "-Wextra", "-Werror"])
        .arg(c_src_path)
        .arg(dylib_path)
        .arg(format!("-Wl,-rpath,{}", dylib_dir.display()))
        .arg("-o")
        .arg(&host_bin)
        .status()
        .expect("failed to invoke clang for C host");
    assert!(status.success(), "clang failed compiling C host");
    Command::new(&host_bin)
        .output()
        .expect("failed to run C host binary")
}

#[test]
fn recursive_raii_drop_zero_leak_struct_enum_result_vec_vec_and_reassignment() {
    let dir = make_temp_dir("raii_drop");
    let zl_path = dir.join("raii_kernel.zl");
    let dylib_path = dir.join("libraii_kernel.dylib");
    let hdr_path = dir.join("raii_kernel.h");

    // Exercises:
    // 1. Recursive Struct -> Option<Vec<i64>>, Vec<i64>, Map<str, i64>
    // 2. Recursive user Enum -> Branch(Vec<Packet>, Vec<i64>), Leaf(Packet), Empty
    // 3. Result<Vec<Vec<i64>>, str> across Ok & Err early-return paths + `?` operator
    // 4. Whole-variable, struct-field, and Vec-element reassignment drops
    // 5. Explicit `take` move (both unconditional & conditional branch `take`)
    // 6. Pattern-match partial move (`PairVec(a, b) => a`, dropping `b`!) + duplicate alias safety
    let zl_src = r#"
struct Packet {
    ids: Vec<i64>,
    scores: Map<str, i64>,
    extra: Option<Vec<i64> >,
}

enum Tree {
    Branch(Vec<Packet>, Vec<i64>),
    Leaf(Packet),
    Empty,
}

enum DualVec {
    Both(Vec<i64>, Vec<i64>),
    Single(Vec<i64>),
}

struct AliasPair {
    left: Vec<i64>,
    right: Vec<i64>,
}

struct MatrixHolder {
    tag: i64,
    inner: Packet,
    matrix: Vec<Vec<i64> >,
}

fn make_packet(seed: i64) -> Packet {
    var ids = Vec<i64>::new()
    ids.push(seed)
    ids.push(seed + 1)
    ids.push(seed + 2)

    var scores = Map<str, i64>::new()
    scores.insert("alpha", seed * 2)
    scores.insert("beta", seed * 3)

    let extra = if (seed & 1) == 0 {
        var ev = Vec<i64>::new()
        ev.push(seed + 10)
        ev.push(seed + 20)
        Option<Vec<i64> >::Some(ev)
    } else {
        Option<Vec<i64> >::None()
    }

    Packet { ids: ids, scores: scores, extra: extra }
}

fn consume_packet(take p: Packet) -> i64 {
    let base = p.ids[0] + p.scores.get_or("alpha", 0)
    let bonus = match p.extra {
        Option::Some(v) => v[0],
        Option::None => 0,
    }
    base + bonus
}

fn build_matrix(seed: i64) -> Result<Vec<Vec<i64> >, str> {
    var mat = Vec<Vec<i64> >::new()
    for r in 0..3 {
        var row = Vec<i64>::new()
        row.push(seed + r)
        row.push(seed + r + 100)
        mat.push(row)
    }
    // Overwrite row 1 in-place (must drop old mat[1]!)
    var repl = Vec<i64>::new()
    repl.push(seed * 5)
    repl.push(seed * 7)
    mat[1] = repl

    if (seed % 4) == 3 {
        // Early Err return MUST recursively drop `mat` and all 3 inner `Vec<i64>` rows!
        return Result<Vec<Vec<i64> >, str>::Err("rejected_mod4")
    }
    Result<Vec<Vec<i64> >, str>::Ok(mat)
}

fn sum_via_try(seed: i64) -> Result<i64, str> {
    var local_guard = make_packet(seed + 5)
    local_guard.ids = Vec<i64>::with_capacity(4)
    local_guard.ids.push(11)
    let mat = build_matrix(seed)?
    let total = mat[0][0] + mat[1][0] + mat[2][1] + local_guard.ids[0]
    Result<i64, str>::Ok(total)
}

fn partial_enum_move(seed: i64) -> i64 {
    var v1 = Vec<i64>::new()
    v1.push(seed + 1)
    var v2 = Vec<i64>::new()
    v2.push(seed + 2)
    let dv = DualVec::Both(v1, v2)
    // Move ONLY `a` out of `dv`; `b` inside `dv` MUST still be dropped!
    let extracted = match dv {
        DualVec::Both(a, _b) => a,
        DualVec::Single(a) => a,
    }
    extracted[0]
}

fn reset_mut_param(mut v: Vec<i64>, mut p: Packet, seed: i64) -> Vec<i64> {
    let old_v = v
    v = Vec<i64>::new()
    v.push(seed + 77)
    p = make_packet(seed + 9)
    old_v
}

fn alias_and_reassign_stress(seed: i64) -> i64 {
    // Whole-variable reassignment inside loop + `mut` parameter replace
    var cur = Vec<i64>::new()
    cur.push(1)
    for k in 0..4 {
        cur = Vec<i64>::with_capacity(16)
        cur.push(seed + k)
    }
    var mut_p = make_packet(seed)
    let prev_cur = reset_mut_param(mut cur, mut mut_p, seed)

    // Duplicate struct field & duplicate Vec push aliasing (must NOT double-free!)
    var shared_v = Vec<i64>::new()
    shared_v.push(seed + 9)
    let pair = AliasPair { left: shared_v, right: shared_v }
    var list = Vec<Vec<i64> >::new()
    for k in 0..3 {
        list.push(shared_v)
    }

    // Nested Tree enum with Vec<Packet>
    var pkts = Vec<Packet>::new()
    pkts.push(make_packet(seed))
    pkts.push(make_packet(seed + 1))
    var weights = Vec<i64>::new()
    weights.push(7)
    var tree = Tree::Branch(pkts, weights)
    if (seed & 1) == 1 {
        tree = Tree::Leaf(make_packet(seed + 2))
    }
    let tree_val = match tree {
        Tree::Branch(ps, ws) => ps.len() + ws[0],
        Tree::Leaf(p) => p.ids[0],
        Tree::Empty => 0,
    }

    // Conditional `take` move
    let p_cond = make_packet(seed + 3)
    let cond_val = if (seed & 2) == 0 {
        consume_packet(take p_cond)
    } else {
        1
    }

    // Nested place projections (`holder.matrix[0]` & `holder.inner.ids[0]` without UAF on `holder`),
    // self-assignments, and field reassignment after whole-struct move (`let moved_p = p; p.ids = ...`)
    var mrows = Vec<Vec<i64> >::new()
    var r0 = Vec<i64>::new()
    r0.push(seed + 5)
    var r1 = Vec<i64>::new()
    r1.push(seed + 6)
    mrows.push(r0)
    mrows.push(r1)
    let holder = MatrixHolder { tag: seed + 1, inner: make_packet(seed + 4), matrix: mrows }
    let row0_view = holder.matrix[0]
    let nested_sum = row0_view[0] + holder.matrix[1][0] + holder.inner.ids[0] + holder.tag

    var p_re = make_packet(seed + 8)
    p_re = p_re
    p_re.ids = p_re.ids
    let moved_p = p_re
    p_re.ids = Vec<i64>::with_capacity(4)
    p_re.ids.push(seed + 99)
    let re_sum = moved_p.ids[0] + p_re.ids[0]

    cur[0] + prev_cur[0] + mut_p.ids[0] + pair.left[0] + pair.right[0] + list[2][0] + tree_val + cond_val + nested_sum + re_sum
}

pub fn run_lifecycle_suite(iters: i64) -> i64 {
    var acc: i64 = 0
    for i in 0..iters {
        let r = sum_via_try(i)
        let v = match r {
            Result::Ok(x) => x,
            Result::Err(_) => -1,
        }
        acc = (acc + v + partial_enum_move(i) + alias_and_reassign_stress(i)) & 2147483647
    }
    acc
}
"#;
    fs::write(&zl_path, zl_src).unwrap();

    let build_out = Command::new(zelo_bin())
        .args([
            "build",
            "--lib",
            "--no-cache",
            zl_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--header",
            hdr_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "zelo build --lib failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    let c_host = dir.join("host_raii.c");
    fs::write(
        &c_host,
        r#"
#include <stdio.h>
#include <inttypes.h>
#include "raii_kernel.h"

int main(void) {
    zelo_lib_init();
    int64_t before = zelo_live_alloc_count();
    int64_t chk = zl_run_lifecycle_suite(5000);
    int64_t after = zelo_live_alloc_count();
    int64_t arena = zelo_str_arena_depth();
    printf("before=%" PRId64 " after=%" PRId64 " arena=%" PRId64 " chk=%" PRId64 "\n",
           before, after, arena, chk);
    return (before == 0 && after == 0 && arena == 0 && chk > 0) ? 0 : 1;
}
"#,
    )
    .unwrap();

    let run = compile_and_run_c_host(&dir, &c_host, &dylib_path);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "RAII zero-leak C host failed!\nstdout: {}\nstderr: {}",
        stdout,
        stderr
    );
    assert!(
        stdout.contains("before=0 after=0 arena=0"),
        "expected exact 0 live allocations and 0 arena strings, got: {}",
        stdout
    );

    // Also verify OS-level peak RSS stays flat (< 48 MiB) across a 20,000-iteration standalone binary
    // (without recursive drop, 20,000 iterations of nested Vec<Vec<i64>>/Map/Packet would leak > 200 MiB!).
    let rss_zl = dir.join("rss_standalone.zl");
    let rss_bin = dir.join("rss_standalone_bin");
    fs::write(
        &rss_zl,
        format!(
            "{}\nfn main() -> i64 with io {{\n    println_i64(run_lifecycle_suite(20000))\n    0\n}}\n",
            zl_src
        ),
    )
    .unwrap();
    let b_rss = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-cache",
            rss_zl.to_str().unwrap(),
            "-o",
            rss_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b_rss.status.success(), "rss_standalone build failed");
    if cfg!(target_os = "macos") {
        let t_out = Command::new("/usr/bin/time")
            .arg("-l")
            .arg(&rss_bin)
            .output()
            .unwrap();
        assert!(t_out.status.success(), "rss_standalone execution failed");
        let t_err = String::from_utf8_lossy(&t_out.stderr);
        if let Some(rss_line) = t_err.lines().find(|l| l.contains("maximum resident set size")) {
            if let Some(num_s) = rss_line.split_whitespace().next() {
                if let Ok(rss_bytes) = num_s.parse::<u64>() {
                    assert!(
                        rss_bytes < 48 * 1024 * 1024,
                        "RSS exceeded 48 MiB ceiling ({} bytes) — suspected leak!\n{}",
                        rss_bytes,
                        t_err
                    );
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn str_returning_fn_reclaims_intermediate_arena_temporaries() {
    let dir = make_temp_dir("str_keep");
    let zl_path = dir.join("str_keep.zl");
    let dylib_path = dir.join("libstr_keep.dylib");
    let hdr_path = dir.join("str_keep.h");

    let zl_src = r#"
pub fn format_summary(id: i64) -> str {
    if id < 0 {
        return "negative_literal"
    }
    var acc = "item"
    for k in 0..80 {
        let piece = f"_{k}"
        acc = acc + piece
        if id == 999999 && k == 5 {
            return f"early_{id}_{k}"
        }
    }
    f"id={id}:len={acc.len()}"
}

pub fn loop_str_callers(iters: i64) -> i64 {
    var total_len: i64 = 0
    for i in 0..iters {
        let s = format_summary(i)
        total_len += s.len()
    }
    let lit = format_summary(-1)
    let early = format_summary(999999)
    total_len + lit.len() + early.len()
}
"#;
    fs::write(&zl_path, zl_src).unwrap();

    let build_out = Command::new(zelo_bin())
        .args([
            "build",
            "--lib",
            "--no-cache",
            zl_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--header",
            hdr_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "zelo build --lib failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    let c_host = dir.join("host_str.c");
    fs::write(
        &c_host,
        r#"
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "str_keep.h"

int main(void) {
    zelo_lib_init();
    const char *s1 = zl_format_summary(42);
    int64_t depth_after_one = zelo_str_arena_depth();
    if (!s1 || strcmp(s1, "id=42:len=234") != 0) {
        fprintf(stderr, "unexpected s1: %s\n", s1 ? s1 : "(null)");
        return 2;
    }
    // Without `zelo_str_release_keep`, 80+ intermediate strings would remain on the arena!
    // With `zelo_str_release_keep`, ONLY the 1 returned string is promoted!
    if (depth_after_one != 1) {
        fprintf(stderr, "expected arena depth 1 after single str return, got %" PRId64 "\n", depth_after_one);
        return 3;
    }

    const char *s_lit = zl_format_summary(-7);
    if (!s_lit || strcmp(s_lit, "negative_literal") != 0 || zelo_str_arena_depth() != 1) {
        fprintf(stderr, "literal return perturbed arena: %s depth=%" PRId64 "\n",
                s_lit ? s_lit : "(null)", zelo_str_arena_depth());
        return 4;
    }

    int64_t total = zl_loop_str_callers(4000);
    int64_t depth_after_loop = zelo_str_arena_depth();
    printf("s1=%s total=%" PRId64 " depth_one=%" PRId64 " depth_after_loop=%" PRId64 "\n",
           s1, total, depth_after_one, depth_after_loop);
    return (depth_after_loop == 1 && total > 40000) ? 0 : 5;
}
"#,
    )
    .unwrap();

    let run = compile_and_run_c_host(&dir, &c_host, &dylib_path);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "str_release_keep test failed!\nstdout: {}\nstderr: {}",
        stdout,
        stderr
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dwarf_debug_info_resolves_zl_filenames_and_source_lines() {
    let dir = make_temp_dir("dwarf");
    let zl_path = dir.join("dwarf_probe.zl");
    let bin_path = dir.join("dwarf_probe_bin");

    let zl_src = r#"fn compute_wave(n: i64, seed: i64) -> i64 {
    var acc: i64 = seed
    for i in 0..n {
        acc = (acc * 33 + (i ^ 17)) & 2147483647
    }
    acc
}

fn main() -> i64 with io, env {
    let n: i64 = if arg_count() > 1 { arg_i64(1) } else { 64 }
    let res = compute_wave(n, 7)
    println_i64(res)
    0
}
"#;
    fs::write(&zl_path, zl_src).unwrap();

    // 1. Verify emitted LLVM IR contains `!DICompileUnit`, `!DIFile`, `!DISubprogram`, and `!DILocation`
    let ir_out = Command::new(zelo_bin())
        .args(["emit-ir", zl_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ir_out.status.success(), "zelo emit-ir failed");
    let ir_text = String::from_utf8_lossy(&ir_out.stdout);
    assert!(ir_text.contains("!DICompileUnit("), "missing !DICompileUnit in IR");
    assert!(
        ir_text.contains("!DIFile(filename: \"dwarf_probe.zl\""),
        "missing dwarf_probe.zl !DIFile in IR:\n{}",
        ir_text
    );
    assert!(
        ir_text.contains("!DISubprogram(name: \"compute_wave\""),
        "missing compute_wave !DISubprogram in IR"
    );
    assert!(ir_text.contains("!DILocation(line:"), "missing !DILocation in IR");

    // 2. Build native release binary and verify `dsymutil` + `dwarfdump --debug-line` resolves `.zl` lines!
    let build_out = Command::new(zelo_bin())
        .args([
            "build",
            "--release",
            "--no-cache",
            zl_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "zelo build --release failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    if cfg!(target_os = "macos") {
        // Because content-addressed `.o` is retained in Zelo's cache dir, `dsymutil` resolves `N_OSO` cleanly!
        let dsym_status = Command::new("/usr/bin/dsymutil")
            .arg(&bin_path)
            .status()
            .expect("failed to run dsymutil");
        assert!(dsym_status.success(), "dsymutil failed on Zelo release binary");

        let dsym_path = PathBuf::from(format!("{}.dSYM", bin_path.display()));
        let dump_out = Command::new("/usr/bin/dwarfdump")
            .args(["--debug-line", dsym_path.to_str().unwrap()])
            .output()
            .expect("failed to run dwarfdump");
        assert!(dump_out.status.success(), "dwarfdump failed");
        let dump_text = String::from_utf8_lossy(&dump_out.stdout);
        assert!(
            dump_text.contains("dwarf_probe.zl"),
            "dwarfdump --debug-line did not contain `dwarf_probe.zl`:\n{}",
            dump_text
        );
        // Line 10..12 in `main` or line 2..6 in `compute_wave` must appear in the DWARF line table
        let has_zl_lines = (1..=13).any(|ln| {
            dump_text
                .lines()
                .any(|l| l.trim_start().starts_with("0x") && l.split_whitespace().nth(1) == Some(&ln.to_string()))
        });
        assert!(
            has_zl_lines,
            "dwarfdump line table had no mapped `.zl` source lines:\n{}",
            dump_text
        );
    }

    // 3. Verify multi-file `use helper_mod` resolves `helper_mod.zl` `!DIFile` despite `mod_<stem>_<4hex>__*` mangling!
    let helper_zl = dir.join("helper_mod.zl");
    let main_multi_zl = dir.join("multi_entry.zl");
    fs::write(
        &helper_zl,
        "pub fn scale_add(x: i64, y: i64) -> i64 {\n    x * 7 + y\n}\n",
    )
    .unwrap();
    fs::write(
        &main_multi_zl,
        "use helper_mod\nfn main() -> i64 {\n    helper_mod.scale_add(3, 4)\n}\n",
    )
    .unwrap();
    let multi_ir_out = Command::new(zelo_bin())
        .args(["emit-ir", main_multi_zl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(multi_ir_out.status.success(), "multi-file emit-ir failed");
    let multi_ir = String::from_utf8_lossy(&multi_ir_out.stdout);
    assert!(
        multi_ir.contains("!DIFile(filename: \"helper_mod.zl\""),
        "expected multi-file DWARF !DIFile for `helper_mod.zl`, got:\n{}",
        multi_ir
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adversarial_value_copy_no_uaf_loop_str_escape_and_nested_lvalues() {
    let dir = make_temp_dir("adv_audit");
    let zl_path = dir.join("adv_audit.zl");
    let dylib_path = dir.join("libadv_audit.dylib");
    let hdr_path = dir.join("adv_audit.h");

    // Covers all 3 adversarial audit reproducers (#18):
    // 1. Live value copies across inner scopes, same-scope reassignment, use-after-copy + return,
    //    returning `holder.matrix[0]` from a local struct, borrowed-param return escape,
    //    live `match` scrutinee reuse, and loop value copies — zero UAF and `zelo_live_alloc_count() == 0`!
    // 2. Helper function pushing allocated `f"..."` strings into an outer `mut Vec<str>` (and `Map<str, i64>`)
    //    inside a loop followed by arena overwrite churn — zero UAF!
    // 3. Nested `HirLValue` assignments (`b.mat[0] = repl`, `b.mat[0][1] = 999`, `mat[1][0] += 50`,
    //    `b.mat[0].push(777)`) updating in-place and dropping overwritten elements cleanly!
    let zl_src = r#"
struct BoxedMat {
    mat: Vec<Vec<i64> >,
    names: Vec<str>,
}

struct SliceHolder {
    data: Slice<str>,
}

struct MapHolder {
    map: Map<i64, str>,
}

enum MaybeVec {
    Has(Vec<i64>),
    Empty,
}

fn pass_vec_with_ensures(take v: Vec<i64>) -> Vec<i64>
    ensures result.len() == v.len()
{
    v
}

fn pass_vec_return_stmt_with_ensures(take v: Vec<i64>, flag: bool) -> Vec<i64>
    ensures result.len() == v.len()
{
    if flag {
        return v
    }
    v
}

fn write_via_slice_holder(h: SliceHolder, idx: i64) {
    var s1 = h.data
    var d = s1
    d[0] = f"holder_slice_str_{idx}"
}

fn write_via_two_hop_slice(mut p_slice: Slice<str>, idx: i64) {
    var s1 = p_slice
    var s2 = s1
    s2[0] = f"two_hop_slice_{idx}"
}

fn write_via_map_holder(mh: MapHolder, idx: i64) {
    let m = mh.map
    m.insert(idx, f"map_holder_val_{idx}")
}

fn sneak_if_reassigned_slice(mut outer_words: Vec<str>, cond: bool) {
    var local_v = Vec<str>::zeroed(2)
    var sl = local_v[0..2]
    if cond {
        sl = outer_words[0..2]
    }
    sl[0] = f"sneaky_after_if_{cond}"
}

fn sneak_loop_backedge_slice(mut outer_words: Vec<str>) {
    var local_v = Vec<str>::zeroed(2)
    var sl = local_v[0..2]
    for step in 0..2 {
        sl[1] = f"backedge_step_{step}"
        sl = outer_words[0..2]
    }
}

fn sneak_if_reassigned_map(outer_map: Map<i64, str>, cond: bool) {
    var m = Map<i64, str>::new()
    if cond {
        m = outer_map
    }
    m.insert(77, f"sneaky_map_{cond}")
}

fn rebind_slice_from_vec(mut s: Slice<str>, src: Vec<str>) {
    s = src[0..2]
}

fn sneak_rebind_from_vec_call(mut outer_words: Vec<str>, cond: bool) {
    var local_v = Vec<str>::zeroed(2)
    var sl = local_v[0..2]
    if cond {
        rebind_slice_from_vec(mut sl, outer_words)
    }
    sl[0] = f"only_rebind_from_vec_{cond}"
}

fn sneak_shadowed_param(mut outer_words: Vec<str>, cond: bool) {
    if cond {
        var outer_words = Vec<str>::zeroed(2)
        outer_words[0] = "dead_shadow"
    }
    outer_words[1] = f"shadow_guarded_{cond}"
}

fn check_two_hop_mut_slice_isolated() {
    var backing2 = Vec<str>::zeroed(2)
    var b2_sl = backing2[1..2]
    write_via_two_hop_slice(mut b2_sl, 99)
    for j in 0..8 {
        let clob = f"INNER_CLOBBER_TWO_HOP_{j}"
        assert clob.len() > 10
    }
    assert backing2[1] == "two_hop_slice_99"
}

fn clone_from_borrow(v: Vec<i64>) -> Vec<i64> {
    v
}

fn return_after_source_read(seed: i64) -> Vec<i64> {
    var v = Vec<i64>::new()
    v.push(seed + 111111)
    let v2 = v
    assert v[0] == seed + 111111
    return v2
}

fn extract_matrix_row_owned(seed: i64) -> Vec<i64> {
    var mat = Vec<Vec<i64> >::new()
    for r in 0..2 {
        var row = Vec<i64>::new()
        row.push(seed + r * 10 + 1)
        row.push(seed + r * 10 + 2)
        mat.push(row)
    }
    let holder = BoxedMat { mat: mat, names: Vec<str>::new() }
    let r = holder.mat[0]
    return r
}

fn push_str_item(mut out: Vec<str>, idx: i64) {
    out.push(f"hello_world_item_{idx}")
}

fn insert_dyn_key(m: Map<str, i64>, idx: i64) {
    m.insert(f"dyn_key_{idx}", idx * 100)
}

pub fn verify_adversarial_soundness(iters: i64) -> i64 {
    var checksum: i64 = 0
    for it in 0..iters {
        // (1A) Inner-scope copy must NOT free outer `v.data` when inner scope exits!
        var v = Vec<i64>::new()
        v.push(999999 + it)
        if true {
            let inner_copy = v
            assert inner_copy[0] == 999999 + it
        }
        for k in 0..32 {
            var overwrite = Vec<i64>::new()
            overwrite.push(-777777 - k)
        }
        assert v[0] == 999999 + it

        // (1B) Same-scope copy + reassignment must NOT free `va`'s buffer!
        var va = Vec<i64>::new()
        va.push(888888 + it)
        var vb = va
        vb = Vec<i64>::new()
        vb.push(123)
        for k in 0..16 {
            var churn = Vec<i64>::new()
            churn.push(-555555 - k)
        }
        assert va[0] == 888888 + it
        assert vb[0] == 123

        // (1C & 1D) Use-after-copy + return, extracted element escape, borrowed param escape, & live match reuse
        let escaped1 = return_after_source_read(it)
        let escaped2 = extract_matrix_row_owned(it)
        let escaped3 = clone_from_borrow(va)
        assert escaped1[0] == it + 111111
        assert escaped2[0] == it + 1
        assert escaped2[1] == it + 2
        assert escaped3[0] == 888888 + it

        let mv = MaybeVec::Has(escaped3)
        let m1 = match mv {
            MaybeVec::Has(x) => x,
            MaybeVec::Empty => Vec<i64>::new(),
        }
        let m2_val = match mv {
            MaybeVec::Has(y) => y[0],
            MaybeVec::Empty => -1,
        }
        assert m1[0] == 888888 + it
        assert m2_val == 888888 + it

        // (2) Helper pushing f-strings into outer `mut Vec<str>` inside loop + string arena overwrite churn
        var names = Vec<str>::new()
        var kmap = Map<str, i64>::new()
        for i in 0..20 {
            push_str_item(mut names, i)
            insert_dyn_key(kmap, i)
        }
        for j in 0..50 {
            let trash = f"ZZZZZZZZZZZZZZZZZZZZZZZZZZZZ_{j}_{it}"
            assert trash.len() > 10
        }
        assert names[0] == "hello_world_item_0"
        assert names[19] == "hello_world_item_19"
        assert kmap.get_or("dyn_key_15", -1) == 1500

        // (3) Nested `HirLValue::VecIndex` & `Field` writes (`b.mat[0] = repl`, `b.mat[0][1] = 999`, `b.mat[1][0] += 50`)
        var init_mat = Vec<Vec<i64> >::new()
        for r in 0..2 {
            var row = Vec<i64>::new()
            row.push(10 + r)
            row.push(20 + r)
            init_mat.push(row)
        }
        var b = BoxedMat { mat: init_mat, names: Vec<str>::new() }
        var repl = Vec<i64>::new()
        repl.push(300)
        repl.push(400)
        b.mat[0] = repl
        b.mat[0][1] = 999
        b.mat[1][0] += 50
        b.mat[0].push(777)
        push_str_item(mut b.names, 42)
        assert b.mat[0][0] == 300
        assert b.mat[0][1] == 999
        assert b.mat[0][2] == 777
        assert b.mat[1][0] == 61
        assert b.names[0] == "hello_world_item_42"

        // (4) Audit #22 regressions:
        //   (a) Loop `VecSlice` (`var sl = words[i..(i + 1)]; sl[0] = f"..."`) escape
        var words = Vec<str>::zeroed(4)
        for i in 0..4 {
            var sl = words[i..(i + 1)]
            sl[0] = f"loop_escaped_word_{i}"
        }
        //   (b) `SliceHolder` / 2-hop `Slice<str>` / `MapHolder` struct-field & transitive aliases
        var backing = Vec<str>::zeroed(2)
        for i in 0..2 {
            write_via_slice_holder(SliceHolder { data: backing[i..(i + 1)] }, i + 7)
        }
        check_two_hop_mut_slice_isolated()
        var mh_map = Map<i64, str>::new()
        for i in 0..4 {
            write_via_map_holder(MapHolder { map: mh_map }, i)
        }
        //   (d) Audit #28 & #31 regressions: `if`/loop `Slice<str>` & `Map` reassignment,
        //       `rebind_slice_from_vec(mut sl, outer_words)`, and shadowed param guard
        var sneak_w = Vec<str>::zeroed(2)
        sneak_if_reassigned_slice(mut sneak_w, true)
        sneak_loop_backedge_slice(mut sneak_w)
        sneak_if_reassigned_map(mh_map, true)
        var rebind_w = Vec<str>::zeroed(2)
        sneak_rebind_from_vec_call(mut rebind_w, true)
        sneak_shadowed_param(mut rebind_w, false)
        // Clobber string arena after all slice/map writes to verify zero premature arena free!
        for j in 0..40 {
            let clob = f"CLOBBER_ARENA_BUFFER_XXXX_{j}_{it}"
            assert clob.len() > 15
        }
        assert words[0] == "loop_escaped_word_0"
        assert words[3] == "loop_escaped_word_3"
        assert backing[0] == "holder_slice_str_7"
        assert backing[1] == "holder_slice_str_8"
        assert mh_map.get_or(2, "") == "map_holder_val_2"
        assert sneak_w[0] == "sneaky_after_if_true"
        assert sneak_w[1] == "backedge_step_1"
        assert mh_map.get_or(77, "") == "sneaky_map_true"
        assert rebind_w[0] == "only_rebind_from_vec_true"
        assert rebind_w[1] == "shadow_guarded_false"

        //   (c) `take` parameter referenced in `ensures result.len() == v.len()` (both tail & `return`)
        var tv1 = Vec<i64>::new()
        tv1.push(10)
        tv1.push(20)
        tv1.push(30)
        let tv1_out = pass_vec_with_ensures(take tv1)
        assert tv1_out.len() == 3 && tv1_out[2] == 30
        let tv2_out = pass_vec_return_stmt_with_ensures(take tv1_out, (it & 1) == 0)
        assert tv2_out.len() == 3 && tv2_out[1] == 20

        checksum = (checksum + v[0] + va[0] + b.mat[0][1] + b.mat[0][2] + b.mat[1][0] + m2_val + tv2_out[0]) & 2147483647
    }
    checksum
}
"#;
    fs::write(&zl_path, zl_src).unwrap();

    let build_out = Command::new(zelo_bin())
        .args([
            "build",
            "--lib",
            "--no-cache",
            zl_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--header",
            hdr_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "zelo build --lib failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    let c_host = dir.join("host_adv.c");
    fs::write(
        &c_host,
        r#"
#include <stdio.h>
#include <inttypes.h>
#include "adv_audit.h"

int main(void) {
    zelo_lib_init();
    int64_t before = zelo_live_alloc_count();
    int64_t chk = zl_verify_adversarial_soundness(200);
    int64_t after = zelo_live_alloc_count();
    int64_t arena = zelo_str_arena_depth();
    printf("ADV_OK before=%" PRId64 " after=%" PRId64 " arena=%" PRId64 " chk=%" PRId64 "\n",
           before, after, arena, chk);
    return (before == 0 && after == 0 && arena == 0 && chk > 0) ? 0 : 1;
}
"#,
    )
    .unwrap();

    let run = compile_and_run_c_host(&dir, &c_host, &dylib_path);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && stdout.contains("ADV_OK before=0 after=0 arena=0"),
        "adversarial audit soundness test failed!\nstdout: {}\nstderr: {}",
        stdout,
        stderr
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn traps_report_file_line_col_backtrace_and_recoverable_c_host_try_call() {
    let dir = make_temp_dir("traps");

    // 1. Verify CLI uncaught traps print `<file>:<line>:<col>` + native stack trace
    let bounds_zl = dir.join("trap_bounds_case.zl");
    fs::write(
        &bounds_zl,
        "fn pick(v: Vec<i64>, idx: i64) -> i64 {\n    v[idx]\n}\nfn main() -> i64 with io, env {\n    var v = Vec<i64>::new()\n    v.push(10)\n    let bad = if arg_count() > 1 { arg_i64(1) } else { 9 }\n    println_i64(pick(v, bad))\n    0\n}\n",
    )
    .unwrap();
    let bounds_run = Command::new(zelo_bin())
        .args(["run", "--release", bounds_zl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bounds_run.status.success(), "OOB access must fail");
    let b_err = String::from_utf8_lossy(&bounds_run.stderr);
    assert!(
        b_err.contains("index out of bounds (index 9, len 1) at trap_bounds_case.zl:2:"),
        "expected file:line:col bounds diagnostic, got:\n{}",
        b_err
    );
    assert!(
        b_err.contains("stack backtrace:"),
        "expected native backtrace in uncaught trap stderr, got:\n{}",
        b_err
    );

    // 2. Verify `--lib` C host catches contract, bounds, and div0 traps cleanly via `zelo_try_call`!
    let lib_zl = dir.join("safe_embed.zl");
    let dylib_path = dir.join("libsafe_embed.dylib");
    let hdr_path = dir.join("safe_embed.h");
    fs::write(
        &lib_zl,
        r#"pub fn checked_compute(arr: Slice<i64>, idx: i64, denom: i64) -> i64
    requires denom >= 0
{
    let x = arr[idx]
    x / denom
}

pub fn alloc_then_trap(idx: i64, huge_cap: i64) -> i64 {
    var rows = Vec<Vec<i64> >::new()
    for r in 0..3 {
        var row = Vec<i64>::with_capacity(16)
        row.push(r + 10)
        rows.push(row)
    }
    var m = Map<str, i64>::new()
    m.insert("k1", 100)
    m.insert("k2", 200)
    let mv = m.get_or("k1", 0)
    let s = f"tmp_{idx}_{mv}"
    if huge_cap != 0 {
        var bad = Vec<i64>::zeroed(huge_cap)
        bad.push(1)
        return bad[0] + s.len()
    }
    rows[0][idx] + s.len()
}
"#,
    )
    .unwrap();

    let b_lib = Command::new(zelo_bin())
        .args([
            "build",
            "--lib",
            "--no-cache",
            lib_zl.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
            "--header",
            hdr_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b_lib.status.success(),
        "zelo build --lib failed: {}",
        String::from_utf8_lossy(&b_lib.stderr)
    );

    let c_host = dir.join("host_traps.c");
    fs::write(
        &c_host,
        r#"
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "safe_embed.h"

typedef struct {
    ZeloSlice_i64 slice;
    int64_t idx;
    int64_t denom;
    int64_t out;
} CallArgs;

static void invoke_kernel(void *vctx) {
    CallArgs *a = (CallArgs *)vctx;
    a->out = zl_checked_compute(&a->slice, a->idx, a->denom);
}

typedef struct {
    int64_t idx;
    int64_t huge_cap;
    int64_t out;
} TrapAllocArgs;

static void invoke_alloc_trap_helper(void *p) {
    TrapAllocArgs *c = (TrapAllocArgs *)p;
    c->out = zl_alloc_then_trap(c->idx, c->huge_cap);
}

int main(void) {
    zelo_lib_init();
    int64_t backing[4] = { 100, 200, 300, 400 };
    ZeloSlice_i64 sl = { .len = 4, .cap = 0, .data = backing };

    // (a) Valid invocation
    CallArgs ok_args = { sl, 2, 10, 0 };
    int32_t rc0 = zelo_try_call(invoke_kernel, &ok_args);
    if (rc0 != ZELO_OK || ok_args.out != 30) {
        fprintf(stderr, "valid call failed: rc=%d out=%" PRId64 "\n", rc0, ok_args.out);
        return 1;
    }

    // (b) Contract violation (`denom = -1` violates `requires denom >= 0`)
    CallArgs contract_args = { sl, 1, -1, 0 };
    int32_t rc1 = zelo_try_call(invoke_kernel, &contract_args);
    const char *e1 = zelo_last_error();
    if (rc1 != ZELO_ERR_CONTRACT || !strstr(e1, "contract violation") || !strstr(e1, "safe_embed.zl:2:")) {
        fprintf(stderr, "contract trap mismatch: rc=%d err=%s\n", rc1, e1);
        return 2;
    }

    // (c) Bounds violation (`idx = 42` >= `len = 4`)
    CallArgs bounds_args = { sl, 42, 5, 0 };
    int32_t rc2 = zelo_try_call(invoke_kernel, &bounds_args);
    const char *e2 = zelo_last_error();
    if (rc2 != ZELO_ERR_BOUNDS || !strstr(e2, "index out of bounds") || !strstr(e2, "safe_embed.zl:4:")) {
        fprintf(stderr, "bounds trap mismatch: rc=%d err=%s\n", rc2, e2);
        return 3;
    }

    // (d) Division-by-zero violation (`denom = 0`)
    CallArgs div_args = { sl, 3, 0, 0 };
    int32_t rc3 = zelo_try_call(invoke_kernel, &div_args);
    const char *e3 = zelo_last_error();
    if (rc3 != ZELO_ERR_DIV0 || !strstr(e3, "division by zero") || !strstr(e3, "safe_embed.zl:5:")) {
        fprintf(stderr, "div0 trap mismatch: rc=%d err=%s\n", rc3, e3);
        return 4;
    }

    // (e) Host process continues cleanly after catching 3 traps!
    CallArgs recovery_args = { sl, 3, 8, 0 };
    int32_t rc4 = zelo_try_call(invoke_kernel, &recovery_args);
    if (rc4 != ZELO_OK || recovery_args.out != 50 || zelo_last_error_code() != ZELO_OK) {
        fprintf(stderr, "post-trap recovery failed: rc=%d out=%" PRId64 "\n", rc4, recovery_args.out);
        return 5;
    }

    // (f) Catching 200 traps mid-function AFTER allocating nested Vec<Vec<i64>>, Map<str,i64>, and str
    //     plus catching 64-bit `cap * sizeof(i64)` wrap-around overflow (`2305843009213693953 * 8 == 8` mod 2^64)
    //     MUST rollback 100% of internal heap + string-arena allocations (`live == 0`, `arena == 0`)!
    for (int i = 0; i < 200; i++) {
        TrapAllocArgs actx = { .idx = 99, .huge_cap = 0, .out = 0 };
        int32_t rct = zelo_try_call(invoke_alloc_trap_helper, &actx);
        if (rct != ZELO_ERR_BOUNDS) {
            fprintf(stderr, "expected ZELO_ERR_BOUNDS in loop, got %d\n", rct);
            return 6;
        }
    }
    TrapAllocArgs ovf_ctx = { .idx = 0, .huge_cap = 2305843009213693953LL, .out = 0 };
    int32_t rc_ovf = zelo_try_call(invoke_alloc_trap_helper, &ovf_ctx);
    if (rc_ovf != ZELO_ERR_ALLOC || !strstr(zelo_last_error(), "invalid allocation size")) {
        fprintf(stderr, "expected ZELO_ERR_ALLOC on 64-bit wrap-around cap, got rc=%d err=%s\n",
                rc_ovf, zelo_last_error());
        return 7;
    }
    if (zelo_live_alloc_count() != 0 || zelo_str_arena_depth() != 0) {
        fprintf(stderr, "leaked across caught traps! live=%" PRId64 " arena=%" PRId64 "\n",
                zelo_live_alloc_count(), zelo_str_arena_depth());
        return 8;
    }

    printf("RECOVERABLE_TRAPS_OK\n");
    return 0;
}
"#,
    )
    .unwrap();

    let run = compile_and_run_c_host(&dir, &c_host, &dylib_path);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && stdout.contains("RECOVERABLE_TRAPS_OK"),
        "recoverable C host trap test failed!\nstdout: {}\nstderr: {}",
        stdout,
        stderr
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vec_struct_hash_fast_path_and_metal_gpu_alignment_preserved() {
    let dir = make_temp_dir("vec_perf_gpu");

    // 1. Verify `vec_struct_hash` emits inline `vpush_fast` + CPU allocator and runs at C `-O3` parity!
    let zl_bench = dir.join("vec_struct_hash.zl");
    let zl_bin = dir.join("vec_struct_hash_zl");
    let c_bench = dir.join("vec_struct_hash.c");
    let c_bin = dir.join("vec_struct_hash_c");

    fs::write(
        &zl_bench,
        r#"
struct Entry {
    key: i64,
    val: i64,
}

fn mix_entry(e: Entry, salt: i64) -> i64 {
    ((e.key * 131 + e.val * 31 + salt) & 2147483647)
}

fn main() -> i64 with io, env {
    let n: i64 = if arg_count() > 1 { arg_i64(1) } else { 2_000_000 }
    var data = Vec<i64>::new()
    for i in 0..n {
        data.push(((i * 17 + 13) & 65535))
    }
    var h: i64 = 5381
    for i in 0..data.len() {
        let e = Entry { key: i & 1023, val: data[i] }
        h = (h * 33 + mix_entry(e, i & 255)) & 2147483647
    }
    println_i64(h)
    0
}
"#,
    )
    .unwrap();

    let ir_out = Command::new(zelo_bin())
        .args(["emit-ir", zl_bench.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ir_out.status.success());
    let ir_text = String::from_utf8_lossy(&ir_out.stdout);
    assert!(
        ir_text.contains("vpush_fast_") && ir_text.contains("@zelo_vec_realloc_cpu"),
        "expected inline Vec::push fast path + CPU realloc in pure-CPU IR"
    );

    fs::write(
        &c_bench,
        r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct { int64_t key; int64_t val; } Entry;
static int64_t mix_entry(Entry e, int64_t salt) { return (e.key * 131LL + e.val * 31LL + salt) & 2147483647LL; }
int main(int argc, char **argv) {
    int64_t n = (argc > 1) ? strtoll(argv[1], NULL, 10) : 2000000LL;
    int64_t cap = 0, len = 0; int64_t *data = NULL;
    for (int64_t i = 0; i < n; i++) {
        if (len == cap) { int64_t ncap = (cap == 0) ? 8 : (cap * 2); data = (int64_t *)realloc(data, (size_t)ncap * sizeof(int64_t)); cap = ncap; }
        data[len++] = (i * 17LL + 13LL) & 65535LL;
    }
    int64_t h = 5381LL;
    for (int64_t i = 0; i < len; i++) { Entry e = { i & 1023LL, data[i] }; h = (h * 33LL + mix_entry(e, i & 255LL)) & 2147483647LL; }
    printf("%lld\n", (long long)h); free(data); return 0;
}
"#,
    )
    .unwrap();

    assert!(
        Command::new(zelo_bin())
            .args([
                "build",
                "--release",
                "--no-cache",
                zl_bench.to_str().unwrap(),
                "-o",
                zl_bin.to_str().unwrap()
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("/usr/bin/clang")
            .args(["-O3", "-mcpu=native", c_bench.to_str().unwrap(), "-o", c_bin.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );

    let measure = |bin: &Path| -> (f64, String) {
        let _ = Command::new(bin).arg("2000000").output().unwrap();
        let mut samples = Vec::new();
        let mut last = String::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let o = Command::new(bin).arg("2000000").output().unwrap();
            assert!(o.status.success());
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            last = String::from_utf8_lossy(&o.stdout).trim().to_string();
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (samples[2], last)
    };

    let (zl_ms, zl_chk) = measure(&zl_bin);
    let (c_ms, c_chk) = measure(&c_bin);
    assert_eq!(zl_chk, "1808009157");
    assert_eq!(c_chk, "1808009157");
    assert!(
        zl_ms <= c_ms * 1.45 + 3.0,
        "expected vec_struct_hash parity with clang -O3 (zl={:.2}ms vs clang={:.2}ms)",
        zl_ms,
        c_ms
    );

    // 2. Verify Metal 4 GPU program preserves 16 KiB VM-page alignment (`@zelo_alloc_aligned` / `@zelo_vec_realloc_gpu`)
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let gpu_zl = dir.join("gpu_align_check.zl");
        fs::write(
            &gpu_zl,
            r#"
fn main() -> i64 with io {
    var xs = Vec<f32>::new()
    for i in 0..2048 {
        xs.push((i as f32) * (0.5 as f32))
    }
    var ys = Vec<f32>::zeroed(2048)
    gpu for i in 0..2048 {
        ys[i] = xs[i] * (2.0 as f32) + (1.0 as f32)
    }
    gpu_sync()
    println_i64((ys[0] as i64) + (ys[100] as i64) + (ys[2047] as i64))
    0
}
"#,
        )
        .unwrap();

        let gpu_ir_out = Command::new(zelo_bin())
            .args(["emit-ir", gpu_zl.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(gpu_ir_out.status.success());
        let gpu_ir = String::from_utf8_lossy(&gpu_ir_out.stdout);
        assert!(
            gpu_ir.contains("@zelo_vec_realloc_gpu") && gpu_ir.contains("@zelo_alloc_aligned"),
            "GPU module must preserve 16 KiB VM-page-aligned Vec allocator for Metal zero-copy"
        );

        let gpu_run = Command::new(zelo_bin())
            .args(["run", "--release", gpu_zl.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            gpu_run.status.success(),
            "GPU zero-copy execution failed: {}",
            String::from_utf8_lossy(&gpu_run.stderr)
        );
        // ys[0] = 1, ys[100] = 101, ys[2047] = 2048 -> sum = 2150
        assert_eq!(String::from_utf8_lossy(&gpu_run.stdout).trim(), "2150");
    }

    let _ = fs::remove_dir_all(&dir);
}
