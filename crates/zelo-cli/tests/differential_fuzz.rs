// crates/zelo-cli/tests/differential_fuzz.rs
// Deterministic Dual-Backend + Proof-Elision Differential Fuzzer & C/Rust Zero-Copy ABI Tests.
// Zero external crate dependencies (self-contained SplitMix64 PRNG).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;

/// Deterministic 64-bit SplitMix64 PRNG (zero external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        debug_assert!(lo <= hi);
        let span = (hi - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }

    fn coin(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        let idx = (self.next_u64() as usize) % slice.len();
        &slice[idx]
    }
}

#[derive(Default)]
struct FuzzStats {
    valid_programs: usize,
    valid_kernels: usize,
    trap_programs: usize,
    direct_arm64_builds: usize,
    llvm_dev_fallback_builds: usize,
    total_elided_bounds: usize,
    total_elided_div0: usize,
}

fn parse_elided_counts(build_stdout: &str) -> (usize, usize) {
    // Matches e.g. `(elided 12 bounds, 3 div0` in `zelo build` output.
    let Some(pos) = build_stdout.find("elided ") else {
        return (0, 0);
    };
    let rest = &build_stdout[pos + "elided ".len()..];
    let mut nums = Vec::new();
    for tok in rest.split(|c: char| !c.is_ascii_digit()) {
        if !tok.is_empty() {
            if let Ok(v) = tok.parse::<usize>() {
                nums.push(v);
                if nums.len() == 2 {
                    break;
                }
            }
        }
    }
    (
        nums.first().copied().unwrap_or(0),
        nums.get(1).copied().unwrap_or(0),
    )
}

fn run_differential_case(
    zelo: &str,
    tmp: &Path,
    name: &str,
    src: &str,
    expect_trap: bool,
    stats: &mut FuzzStats,
) {
    let src_path = tmp.join(format!("{}.zl", name));
    fs::write(&src_path, src).expect("failed to write generated .zl file");

    let bin_dev = tmp.join(format!("{}_dev", name));
    let bin_rel = tmp.join(format!("{}_rel", name));
    let bin_no_alg = tmp.join(format!("{}_no_alg", name));
    let bin_oracle = tmp.join(format!("{}_oracle", name));

    let modes: [(&str, &[&str], &Path); 4] = [
        ("dev", &["build", "--dev", "--no-cache"], &bin_dev),
        ("release", &["build", "--release", "--no-cache"], &bin_rel),
        (
            "release-no-alg-opt",
            &["build", "--release", "--no-alg-opt", "--no-cache"],
            &bin_no_alg,
        ),
        (
            "release-no-proof-elision",
            &["build", "--release", "--no-proof-elision", "--no-cache"],
            &bin_oracle,
        ),
    ];

    let mut dev_backend_tag = "unknown";
    for (label, flags, out_bin) in modes {
        let b = Command::new(zelo)
            .args(flags)
            .arg(&src_path)
            .arg("-o")
            .arg(out_bin)
            .output()
            .expect("failed to invoke zelo build");
        assert!(
            b.status.success(),
            "case `{}` failed to build in mode `{}`!\n--- stderr ---\n{}\n--- stdout ---\n{}\n--- source ---\n{}",
            name,
            label,
            String::from_utf8_lossy(&b.stderr),
            String::from_utf8_lossy(&b.stdout),
            src
        );
        let bout = String::from_utf8_lossy(&b.stdout);
        if label == "dev" {
            if bout.contains("direct ARM64 Mach-O") {
                stats.direct_arm64_builds += 1;
                dev_backend_tag = "direct-arm64";
            } else {
                stats.llvm_dev_fallback_builds += 1;
                dev_backend_tag = "llvm-dev-fallback";
            }
        } else if label == "release" {
            let (eb, ed) = parse_elided_counts(&bout);
            stats.total_elided_bounds += eb;
            stats.total_elided_div0 += ed;
        }
    }

    let r_dev = Command::new(&bin_dev)
        .output()
        .expect("failed to execute dev binary");
    let r_rel = Command::new(&bin_rel)
        .output()
        .expect("failed to execute release binary");
    let r_no_alg = Command::new(&bin_no_alg)
        .output()
        .expect("failed to execute release-no-alg-opt binary");
    let r_oracle = Command::new(&bin_oracle)
        .output()
        .expect("failed to execute oracle binary");

    let _ = fs::remove_file(&bin_dev);
    let _ = fs::remove_file(&bin_rel);
    let _ = fs::remove_file(&bin_no_alg);
    let _ = fs::remove_file(&bin_oracle);

    if expect_trap {
        assert!(
            !r_oracle.status.success(),
            "trap case `{}` ({}) unexpectedly SUCCEEDED in oracle (--no-proof-elision)!\nstdout={}\n--- source ---\n{}",
            name,
            dev_backend_tag,
            String::from_utf8_lossy(&r_oracle.stdout),
            src
        );
        assert!(
            !r_no_alg.status.success(),
            "SOUNDNESS BUG: trap case `{}` ({}) SUCCEEDED in --release --no-alg-opt while oracle trapped!\nstdout={}\n--- source ---\n{}",
            name,
            dev_backend_tag,
            String::from_utf8_lossy(&r_no_alg.stdout),
            src
        );
        assert!(
            !r_rel.status.success(),
            "SOUNDNESS BUG: trap case `{}` ({}) SUCCEEDED in --release (proof elision suppressed a real trap!) while oracle trapped!\nstdout={}\n--- source ---\n{}",
            name,
            dev_backend_tag,
            String::from_utf8_lossy(&r_rel.stdout),
            src
        );
        assert!(
            !r_dev.status.success(),
            "BACKEND BUG: trap case `{}` ({}) SUCCEEDED in --dev while oracle & release trapped!\nstdout={}\n--- source ---\n{}",
            name,
            dev_backend_tag,
            String::from_utf8_lossy(&r_dev.stdout),
            src
        );
        stats.trap_programs += 1;
    } else {
        assert!(
            r_dev.status.success()
                && r_rel.status.success()
                && r_no_alg.status.success()
                && r_oracle.status.success(),
            "valid case `{}` ({}) trapped unexpectedly!\n  dev={:?} stderr={}\n  rel={:?} stderr={}\n  no_alg={:?} stderr={}\n  oracle={:?} stderr={}\n--- source ---\n{}",
            name,
            dev_backend_tag,
            r_dev.status,
            String::from_utf8_lossy(&r_dev.stderr),
            r_rel.status,
            String::from_utf8_lossy(&r_rel.stderr),
            r_no_alg.status,
            String::from_utf8_lossy(&r_no_alg.stderr),
            r_oracle.status,
            String::from_utf8_lossy(&r_oracle.stderr),
            src
        );
        assert_eq!(
            r_dev.status.code(),
            r_rel.status.code(),
            "exit code mismatch (dev vs release) on `{}` ({})",
            name,
            dev_backend_tag
        );
        assert_eq!(
            r_rel.status.code(),
            r_no_alg.status.code(),
            "exit code mismatch (release vs release-no-alg-opt) on `{}` ({})",
            name,
            dev_backend_tag
        );
        assert_eq!(
            r_rel.status.code(),
            r_oracle.status.code(),
            "exit code mismatch (release vs oracle) on `{}` ({})",
            name,
            dev_backend_tag
        );
        assert!(
            !r_rel.stdout.is_empty(),
            "valid case `{}` produced empty stdout",
            name
        );
        assert_eq!(
            r_dev.stdout,
            r_rel.stdout,
            "DIFFERENTIAL MISMATCH (dev [{}] vs release) on `{}`!\n--- dev stdout ---\n{}\n--- release stdout ---\n{}\n--- source ---\n{}",
            dev_backend_tag,
            name,
            String::from_utf8_lossy(&r_dev.stdout),
            String::from_utf8_lossy(&r_rel.stdout),
            src
        );
        assert_eq!(
            r_rel.stdout,
            r_no_alg.stdout,
            "ALG-OPT MISMATCH (release vs --no-alg-opt) on `{}`!\n--- release stdout ---\n{}\n--- no-alg-opt stdout ---\n{}\n--- source ---\n{}",
            name,
            String::from_utf8_lossy(&r_rel.stdout),
            String::from_utf8_lossy(&r_no_alg.stdout),
            src
        );
        assert_eq!(
            r_rel.stdout,
            r_oracle.stdout,
            "PROOF-ELISION MISMATCH (release vs --no-proof-elision oracle) on `{}`!\n--- release stdout ---\n{}\n--- oracle stdout ---\n{}\n--- source ---\n{}",
            name,
            String::from_utf8_lossy(&r_rel.stdout),
            String::from_utf8_lossy(&r_oracle.stdout),
            src
        );
        stats.valid_programs += 1;
    }
}

const COMMON_MIX_PRELUDE: &str = r#"
fn zl_mix(acc: i64, v: i64) -> i64 {
    let x = acc ^ (v + 1664525)
    ((x * 1103515245) + 12345) & 2147483647
}

fn opaque_id(x: i64) -> i64 {
    var r: i64 = x
    if splitmix64(x) == 0 {
        r = r + 0
    }
    r
}
"#;

/// Generates a random valid nested i64 arithmetic expression tree (no UB shifts, no div0, no i64::MIN / -1).
fn gen_arith_expr(rng: &mut SplitMix64, vars: &[&str], depth: usize) -> String {
    if depth == 0 {
        if rng.range(0, 3) == 0 {
            let lit = rng.range(-97, 97);
            if lit < 0 {
                format!("({})", lit)
            } else {
                format!("{}", lit)
            }
        } else {
            (*rng.pick(vars)).to_string()
        }
    } else {
        match rng.range(0, 10) {
            0 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let r = gen_arith_expr(rng, vars, depth - 1);
                format!("(({}) + ({}))", l, r)
            }
            1 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let r = gen_arith_expr(rng, vars, depth - 1);
                format!("(({}) - ({}))", l, r)
            }
            2 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let c = rng.range(-19, 19);
                format!("((({}) & 65535) * ({}))", l, c)
            }
            3 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let r = gen_arith_expr(rng, vars, depth - 1);
                format!("(({}) ^ ({}))", l, r)
            }
            4 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let r = gen_arith_expr(rng, vars, depth - 1);
                format!("(({}) & ({}))", l, r)
            }
            5 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let r = gen_arith_expr(rng, vars, depth - 1);
                format!("(({}) | ({}))", l, r)
            }
            6 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let sh = rng.range(1, 5);
                format!("((({}) & 65535) << {})", l, sh)
            }
            7 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let sh = rng.range(1, 5);
                format!("(({}) >> {})", l, sh)
            }
            8 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let mut d = rng.range(-17, 17);
                if d == 0 || d == -1 {
                    d = 7;
                }
                format!("(((({}) & 1048575) - 524288) / ({}))", l, d)
            }
            9 => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                let mut d = rng.range(-19, 19);
                if d == 0 || d == -1 {
                    d = 11;
                }
                format!("(((({}) & 1048575) - 524288) % ({}))", l, d)
            }
            _ => {
                let l = gen_arith_expr(rng, vars, depth - 1);
                format!("(-((({}) & 65535) - 32768))", l)
            }
        }
    }
}

fn append_batch_main(src: &mut String, kernel_count: usize) {
    src.push_str("\nfn main() -> i64 with io {\n");
    src.push_str("    var checksum: i64 = 1469598103\n");
    for k in 0..kernel_count {
        let _ = writeln!(src, "    let r{} = kernel_{}()", k, k);
        let _ = writeln!(src, "    println_i64(r{})", k);
        let _ = writeln!(src, "    checksum = zl_mix(checksum, r{})", k);
    }
    src.push_str("    println_i64(checksum)\n");
    src.push_str("    0\n}\n");
}

/// Batch 0 (7 kernels, Direct ARM64): Nested arithmetic, guarded & unguarded division/modulo, safe shifts, contracts.
fn gen_batch_0_arith_div(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
fn opaque_nz(k: i64) -> i64 {
    let r = opaque_id(k) % 19
    if r == 0 { 5 } else { r }
}

fn checked_div(x: i64, d: i64) -> i64 requires d > 0 {
    (x / d) + (x % d) * 3
}
"#,
    );
    let count = 7;
    for k in 0..count {
        let a0 = rng.range(-4000, 4000);
        let b0 = rng.range(-4000, 4000);
        let c0 = rng.range(-4000, 4000);
        let d_raw = rng.range(-12, 12);
        let d_pos = rng.range(1, 29);
        let e1 = gen_arith_expr(rng, &["a", "b", "c"], 3);
        let e2 = gen_arith_expr(rng, &["a", "b", "c", "t1"], 3);
        let e3 = gen_arith_expr(rng, &["t1", "t2", "c"], 2);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    let a: i64 = {a0}
    let b: i64 = {b0}
    let c: i64 = {c0}
    var acc: i64 = 17
    let t1: i64 = ({e1}) & 1048575
    let t2: i64 = (({e2}) & 1048575) - 524288
    let t3: i64 = (({e3}) & 1048575) - 524288
    acc = zl_mix(acc, t1)
    acc = zl_mix(acc, t2)
    acc = zl_mix(acc, t3)
    // Octagon-proved guarded division & remainder (`if d != 0`)
    let d: i64 = opaque_id({d_raw})
    if d != 0 {{
        acc = zl_mix(acc, (t2 / d) + (t3 % d))
    }} else {{
        acc = zl_mix(acc, t2 ^ t3)
    }}
    // Contract-proved positive divisor (`requires d > 0`)
    let dp: i64 = opaque_id({d_pos})
    if dp > 0 {{
        acc = zl_mix(acc, checked_div(t2, dp))
    }}
    // Dynamic unproved-yet-safe divisor (runtime div0 guard executes in all 3 modes)
    let dyn_d = opaque_nz(a + b + {k} * 13)
    acc = zl_mix(acc, (t2 / dyn_d) ^ (t3 % dyn_d))
    acc
}}
"#,
            k = k,
            a0 = a0,
            b0 = b0,
            c0 = c0,
            e1 = e1,
            e2 = e2,
            e3 = e3,
            d_raw = d_raw,
            d_pos = d_pos
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 1 (7 kernels, Direct ARM64): Control flow (`if`/`else if`/`else`, `while` with `break`/`continue`, `for` `..` & `..=`, integer `match`).
fn gen_batch_1_control_flow(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    let count = 7;
    for k in 0..count {
        let seed = rng.range(10, 900);
        let fuel = rng.range(12, 28);
        let skip_m = rng.range(3, 6);
        let brk_lim = rng.range(200, 900);
        let for_lo = rng.range(-4, 3);
        let for_hi = rng.range(10, 22);
        let inc_hi = rng.range(4, 11);
        let modulus = rng.range(4, 7);
        let m0 = rng.range(-50, 50);
        let m1 = rng.range(-50, 50);
        let m2 = rng.range(-50, 50);
        let m_def = rng.range(-50, 50);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var acc: i64 = {seed}
    var fuel: i64 = {fuel}
    var cur: i64 = {seed}
    while fuel > 0 {{
        fuel = fuel - 1
        cur = (cur * 3 + fuel) & 4095
        if (cur % {skip_m}) == 0 {{
            acc = zl_mix(acc, fuel)
            continue
        }}
        let picked: i64 = if (cur & 3) == 0 {{
            cur + 17
        }} else if (cur & 3) == 1 {{
            cur - 23
        }} else {{
            cur ^ 91
        }}
        acc = zl_mix(acc, picked)
        if cur > {brk_lim} && fuel < 4 {{
            break
        }}
    }}
    for i in {for_lo}..{for_hi} {{
        let tag = (i + {seed}) % {modulus}
        let delta = match tag {{
            0 => i * 2 + ({m0}),
            1 => i * 3 + ({m1}),
            2 => (i ^ 7) + ({m2}),
            _ => i + ({m_def}),
        }}
        acc = zl_mix(acc, delta)
    }}
    for j in 0..={inc_hi} {{
        if (j & 1) == 0 {{
            acc = zl_mix(acc, j * j + {k})
        }} else {{
            acc = zl_mix(acc, j * 5 - {k})
        }}
    }}
    acc
}}
"#,
            k = k,
            seed = seed,
            fuel = fuel,
            skip_m = skip_m,
            brk_lim = brk_lim,
            for_lo = for_lo,
            for_hi = for_hi,
            inc_hi = inc_hi,
            modulus = modulus,
            m0 = m0,
            m1 = m1,
            m2 = m2,
            m_def = m_def
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 2 (6 kernels, Direct ARM64): Enum ADTs + exhaustive `match` destructuring + Structs + `become` tail calls.
fn gen_batch_2_enums_structs_tail(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
enum Node {
    Leaf(i64),
    Pair(i64, i64),
    Empty,
}

struct State {
    x: i64,
    y: i64,
    z: i64,
}

fn make_node(k: i64, bias: i64) -> Node {
    let rem = (k & 3)
    if rem == 0 {
        Node::Leaf(k * 5 + bias)
    } else if rem == 1 {
        Node::Pair(k + bias, k * 2 - bias)
    } else if rem == 2 {
        Node::Leaf((k ^ bias) + 11)
    } else {
        Node::Empty
    }
}

fn eval_node(n: Node, scale: i64) -> i64 {
    match n {
        Node::Leaf(v) => v * scale + 1,
        Node::Pair(a, b) => a * scale - b * 2,
        Node::Empty => scale + 7,
    }
}

fn score_state(s: State, w: i64) -> i64 {
    s.x * w + s.y * 3 - s.z
}

fn tail_accum(steps: i64, acc: i64, c1: i64, c2: i64) -> i64 {
    if steps <= 0 {
        return acc
    }
    let next = zl_mix(acc, steps * c1 + c2)
    become tail_accum(steps - 1, next, c1, c2)
}
"#,
    );
    let count = 6;
    for k in 0..count {
        let sx = rng.range(-50, 50);
        let sy = rng.range(-50, 50);
        let sz = rng.range(-50, 50);
        let loops = rng.range(8, 18);
        let bias = rng.range(-30, 30);
        let scale = rng.range(2, 9);
        let tsteps = rng.range(12, 32);
        let c1 = rng.range(3, 19);
        let c2 = rng.range(-40, 40);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var st = State {{ x: {sx}, y: {sy}, z: {sz} }}
    var acc: i64 = 101
    for i in 0..{loops} {{
        let nd = make_node(i + {k} * 7, {bias})
        let v = eval_node(nd, {scale})
        st.x = (st.x + v) & 65535
        st.y = (st.y ^ (v + i)) & 65535
        st.z = (st.z + i * 3) & 65535
        acc = zl_mix(acc, score_state(st, {scale}))
    }}
    let tr = tail_accum({tsteps}, acc, {c1}, {c2})
    zl_mix(acc, tr)
}}
"#,
            k = k,
            sx = sx,
            sy = sy,
            sz = sz,
            loops = loops,
            bias = bias,
            scale = scale,
            tsteps = tsteps,
            c1 = c1,
            c2 = c2
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 3 (7 kernels, Direct ARM64): `Vec<i64>` (`zeroed` & `new`+`push`), binary search, sliding window, guarded indexing, `requires`.
fn gen_batch_3_vec_octagon(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
fn bsearch(arr: Vec<i64>, target: i64) -> i64 {
    var lo: i64 = 0
    var hi: i64 = arr.len()
    while lo < hi {
        let mid = lo + (hi - lo) / 2
        let v = arr[mid]
        if v == target {
            return mid
        }
        if v < target {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    -1
}

fn range_sum(arr: Vec<i64>, lo: i64, hi: i64) -> i64
    requires lo >= 0 && lo <= hi && hi <= arr.len()
{
    var s: i64 = 0
    for i in lo..hi {
        s = zl_mix(s, arr[i])
    }
    s
}
"#,
    );
    let count = 7;
    for k in 0..count {
        let n = rng.range(18, 44);
        let push_n = rng.range(18, 52); // crosses 8 -> 16 -> 32 -> 64 growth
        let step = rng.range(2, 7);
        let base = rng.range(-20, 20);
        let hit_idx = rng.range(0, n - 1);
        let hit_val = base + hit_idx * step;
        let miss_val = base + hit_idx * step + 1;
        let rlo = rng.range(0, n / 2);
        let rhi = rng.range(rlo + 1, n);
        let probe_neg = rng.range(-8, -1);
        let probe_in = rng.range(0, n - 1);
        let probe_hi = rng.range(n, n + 6);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var acc: i64 = 33
    // 1. Dynamic Vec::new() + .push() across reallocation boundaries
    var dv = Vec<i64>::new()
    for i in 0..{push_n} {{
        dv.push(i * {step} + ({base}))
    }}
    for i in 0..dv.len() {{
        acc = zl_mix(acc, dv[i])
    }}
    // 2. Sorted Vec::zeroed(n) + Octagon-proved sliding window + binary search
    var v = Vec<i64>::zeroed({n})
    for i in 0..{n} {{
        v[i] = ({base}) + i * {step}
    }}
    let m = v.len()
    for i in 0..(m - 3) {{
        acc = zl_mix(acc, v[i] + v[i + 1] + v[i + 2] + v[i + 3])
    }}
    acc = zl_mix(acc, bsearch(v, {hit_val}))
    acc = zl_mix(acc, bsearch(v, {miss_val}))
    // 3. Guarded dynamic indexing (negative, in-bounds, and OOB probes)
    let p1 = opaque_id({probe_neg})
    if p1 >= 0 {{
        if p1 < v.len() {{
            acc = zl_mix(acc, v[p1])
        }}
    }}
    let p2 = opaque_id({probe_in})
    if p2 >= 0 {{
        if p2 < v.len() {{
            acc = zl_mix(acc, v[p2])
        }}
    }}
    let p3 = opaque_id({probe_hi})
    if p3 >= 0 {{
        if p3 < v.len() {{
            acc = zl_mix(acc, v[p3])
        }}
    }}
    // 4. Contract-guarded slice sum
    let lo: i64 = {rlo}
    let hi: i64 = {rhi}
    if lo >= 0 {{
        if lo <= hi {{
            if hi <= v.len() {{
                acc = zl_mix(acc, range_sum(v, lo, hi))
            }}
        }}
    }}
    acc
}}
"#,
            k = k,
            push_n = push_n,
            step = step,
            base = base,
            n = n,
            hit_val = hit_val,
            miss_val = miss_val,
            probe_neg = probe_neg,
            probe_in = probe_in,
            probe_hi = probe_hi,
            rlo = rlo,
            rhi = rhi
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 4 (7 kernels, Direct ARM64): `Slice<i64>` creation, sub-slicing, shadowing (`let s = s2`), `mut Slice<i64>`, `match` returning Slice.
fn gen_batch_4_slices_shadow(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
fn sum_slice(s: Slice<i64>) -> i64 {
    var acc: i64 = 0
    for i in 0..s.len() {
        acc = zl_mix(acc, s[i])
    }
    acc
}

fn add_slice(mut s: Slice<i64>, delta: i64) {
    for i in 0..s.len() {
        s[i] = s[i] + delta
    }
}

fn head_pair(s: Slice<i64>, bias: i64) -> i64 {
    if s.len() >= 2 {
        s[0] * 3 + s[1] + bias
    } else if s.len() == 1 {
        s[0] + bias
    } else {
        bias
    }
}
"#,
    );
    let count = 7;
    for k in 0..count {
        let vn = rng.range(18, 36);
        let wn = rng.range(6, 14);
        let a = rng.range(1, 5);
        let b = rng.range(a + 6, vn - 1);
        let sub_len = b - a;
        let c = rng.range(1, 2);
        let d = rng.range(c + 2, sub_len);
        let delta = rng.range(-15, 15);
        let shrink_first = rng.coin();
        let selector = rng.range(0, 2);
        let bias = rng.range(-100, 100);
        let shadow_block = if shrink_first {
            format!(
                r#"
    let s = v[0..{vn}]
    acc = zl_mix(acc, s[{vn_m1}])
    let s2 = w[0..{wn}]
    let s = s2
    acc = zl_mix(acc, sum_slice(s))
    acc = zl_mix(acc, s[{wn_m1}])
"#,
                vn = vn,
                vn_m1 = vn - 1,
                wn = wn,
                wn_m1 = wn - 1
            )
        } else {
            format!(
                r#"
    let s = w[0..{wn}]
    acc = zl_mix(acc, s[{wn_m1}])
    let s2 = v[{a}..{b}]
    let s = s2
    acc = zl_mix(acc, sum_slice(s))
    acc = zl_mix(acc, s[{sub_m1}])
"#,
                wn = wn,
                wn_m1 = wn - 1,
                a = a,
                b = b,
                sub_m1 = sub_len - 1
            )
        };
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var v = Vec<i64>::zeroed({vn})
    for i in 0..{vn} {{
        v[i] = i * 7 + {k} * 3 + 1
    }}
    var w = Vec<i64>::zeroed({wn})
    for i in 0..{wn} {{
        w[i] = (i + 1) * 11 - {k}
    }}
    var acc: i64 = 55
    // In-place mutation through mutable sub-slice
    add_slice(v[{a}..{b}], {delta})
    let outer_s = v[{a}..{b}]
    let inner_s = outer_s[{c}..{d}]
    acc = zl_mix(acc, sum_slice(inner_s))
    // Shadowing `let s = s2` with distinct lengths
    {shadow_block}
    // `match` yielding VecSlice inside multi-arg call
    let mres = head_pair(match {selector} {{ 0 => v[{a}..{b}], _ => w[0..{wn}] }}, {bias} + {k})
    acc = zl_mix(acc, mres)
    acc
}}
"#,
            k = k,
            vn = vn,
            wn = wn,
            a = a,
            b = b,
            c = c,
            d = d,
            delta = delta,
            shadow_block = shadow_block,
            selector = selector,
            bias = bias
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 5 (6 kernels, Direct ARM64): Overlapping sequential slice updates (`dst = v[shift..n]; src = v[0..n-shift]`)
/// for both `Vec<i64>` and exact integer-valued `Vec<f64>` (catches illegal SIMD vectorization across aliases!).
fn gen_batch_5_overlapping_slices(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    let count = 6;
    for k in 0..count {
        let n = rng.range(16, 36);
        let shift = rng.range(1, 4);
        let span = n - shift;
        let c1 = rng.range(1, 3);
        let c2 = rng.range(-13, 17);
        let f_step = rng.range(1, 5);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var v = Vec<i64>::zeroed({n})
    for i in 0..{shift} {{
        v[i] = (i + 1) * 5 + {k}
    }}
    var dst = v[{shift}..{n}]
    let src = v[0..{span}]
    for i in 0..{span} {{
        dst[i] = (src[i] * {c1} + ({c2})) & 65535
    }}
    var acc: i64 = 91
    for i in 0..{n} {{
        acc = zl_mix(acc, v[i])
    }}
    // Second pass with reverse-indexed sequential write on overlapping slices
    var dst2 = v[1..{n}]
    let src2 = v[0..{nm1}]
    for i in 0..{nm1} {{
        let idx = ({nm1} - 1) - i
        dst2[idx] = (dst2[idx] + src2[idx]) & 65535
    }}
    for i in 0..{n} {{
        acc = zl_mix(acc, v[i])
    }}
    // Exact integer-valued f64 overlapping slice recurrence (MUST NOT mis-vectorize with NEON!)
    var vf = Vec<f64>::zeroed({n})
    vf[0] = 1.0
    var df = vf[1..{n}]
    let sf = vf[0..{nm1}]
    for i in 0..{nm1} {{
        df[i] = sf[i] + ({f_step}.0)
    }}
    acc = zl_mix(acc, vf[{nm1}] as i64)
    acc
}}
"#,
            k = k,
            n = n,
            shift = shift,
            span = span,
            nm1 = n - 1,
            c1 = c1,
            c2 = c2,
            f_step = f_step
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 6 (7 kernels, Direct ARM64): Closures (`|x| ...` with scalar captures, 0-arg, 2-arg, typed & generic HOFs).
fn gen_batch_6_closures_hof(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
fn apply1(x: i64, f: fn(i64) -> i64) -> i64 {
    f(x)
}

fn apply2(a: i64, b: i64, f: fn(i64, i64) -> i64) -> i64 {
    f(a, b)
}

fn fold_slice<F>(s: Slice<i64>, init: i64, f: F) -> i64 {
    var acc = init
    for i in 0..s.len() {
        acc = f(acc, s[i])
    }
    acc
}

fn named_transform(x: i64) -> i64 {
    (x * 7 + 19) ^ (x >> 2)
}
"#,
    );
    let count = 7;
    for k in 0..count {
        let n = rng.range(10, 24);
        let lo = rng.range(1, 3);
        let hi = rng.range(lo + 4, n);
        let scale = rng.range(2, 11);
        let bias = rng.range(-40, 40);
        let div_c = rng.range(2, 9);
        let x0 = rng.range(-200, 200);
        let y0 = rng.range(-200, 200);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var v = Vec<i64>::zeroed({n})
    for i in 0..{n} {{
        v[i] = i * {scale} + ({bias})
    }}
    let scale: i64 = {scale}
    let bias: i64 = {bias}
    let div_c: i64 = {div_c}
    let f1 = |x: i64| (x * scale + bias) / div_c
    let r1 = apply1({x0}, f1)
    let r2 = apply1({x0}, named_transform)
    let r3 = apply2({x0}, {y0}, |a: i64, b: i64| (a + b) * scale - bias)
    let z0 = || scale * 13 + bias * 5
    let folded = fold_slice(v[{lo}..{hi}], 17, |acc: i64, x: i64| {{
        let d = if div_c != 0 {{ x / div_c }} else {{ x }}
        zl_mix(acc, d * scale + bias)
    }})
    var out: i64 = 7
    out = zl_mix(out, r1)
    out = zl_mix(out, r2)
    out = zl_mix(out, r3)
    out = zl_mix(out, z0())
    out = zl_mix(out, folded)
    out
}}
"#,
            k = k,
            n = n,
            lo = lo,
            hi = hi,
            scale = scale,
            bias = bias,
            div_c = div_c,
            x0 = x0,
            y0 = y0
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 7 (6 kernels, Direct ARM64): Traits (`impl Trait for Struct` & `impl Trait for i64`, default methods, generic bounds).
fn gen_batch_7_traits(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
trait Metric {
    fn score(self) -> i64
    fn scaled(self, k: i64) -> i64 {
        self.score() * k + 5
    }
}

trait Zero {
    fn zero() -> Self
    fn id(self) -> Self {
        let copy: Self = self
        copy
    }
}

struct Pair {
    x: i64,
    y: i64,
}

struct Triple {
    x: i64,
    y: i64,
    z: i64,
}

impl Metric for Pair {
    fn score(self) -> i64 {
        self.x * 3 + self.y * 5
    }
}

impl Metric for Triple {
    fn score(self) -> i64 {
        self.x + self.y * 2 - self.z * 3
    }
}

impl Metric for i64 {
    fn score(self) -> i64 {
        if self < 0 { -self } else { self }
    }
}

impl Zero for i64 {
    fn zero() -> Self { 0 }
}

fn make_zero<T: Zero>() -> T {
    T::zero()
}

fn best_scaled<T: Metric>(a: T, b: T, k: i64) -> i64 {
    let sa = a.scaled(k)
    let sb = b.scaled(k)
    if sa > sb { sa } else { sb }
}
"#,
    );
    let count = 6;
    for k in 0..count {
        let px1 = rng.range(-40, 40);
        let py1 = rng.range(-40, 40);
        let px2 = rng.range(-40, 40);
        let py2 = rng.range(-40, 40);
        let tx = rng.range(-40, 40);
        let ty = rng.range(-40, 40);
        let tz = rng.range(-40, 40);
        let iv1 = rng.range(-90, 90);
        let iv2 = rng.range(-90, 90);
        let mult = rng.range(2, 9);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    let p1 = Pair {{ x: {px1}, y: {py1} }}
    let p2 = Pair {{ x: {px2}, y: {py2} }}
    let t1 = Triple {{ x: {tx}, y: {ty}, z: {tz} }}
    let t2 = Triple {{ x: {tx} + 3, y: {ty} - 2, z: {tz} + 1 }}
    let r1 = best_scaled(p1, p2, {mult})
    let r2 = Metric::score(p1) + Metric::score(t1)
    let r3 = best_scaled(t1, t2, {mult})
    let r4 = best_scaled({iv1}, {iv2}, {mult})
    let z: i64 = make_zero<i64>()
    let r5 = z + ({iv1}).id()
    var acc: i64 = 19
    acc = zl_mix(acc, r1)
    acc = zl_mix(acc, r2)
    acc = zl_mix(acc, r3)
    acc = zl_mix(acc, r4)
    acc = zl_mix(acc, r5)
    acc
}}
"#,
            k = k,
            px1 = px1,
            py1 = py1,
            px2 = px2,
            py2 = py2,
            tx = tx,
            ty = ty,
            tz = tz,
            iv1 = iv1,
            iv2 = iv2,
            mult = mult
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 8 (7 kernels, Direct ARM64): SoA `table` loops (`i64` & exact integer-valued `f64` NEON tables, sliding windows, guarded indexing).
fn gen_batch_8_soa_tables(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
table Ledger {
    a: i64,
    b: i64,
    c: i64,
}

table Motion {
    x: f64,
    vx: f64,
}

fn step_ledger(mut t: Ledger, k: i64) -> i64 {
    let n = t.len()
    var acc: i64 = 0
    for i in 0..n {
        t.c[i] = t.a[i] * k + t.b[i]
        acc = zl_mix(acc, t.c[i])
    }
    acc
}
"#,
    );
    let count = 7;
    for k in 0..count {
        let n = rng.range(16, 40);
        let mult = rng.range(2, 9);
        let bias = rng.range(-25, 25);
        let steps = rng.range(2, 6);
        let probe = rng.range(0, n - 1);
        let oob_probe = n + rng.range(0, 5);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var t = Ledger::zeroed({n})
    for i in 0..{n} {{
        t.a[i] = i * 3 + ({bias})
        t.b[i] = (i ^ 5) * 2 - {k}
    }}
    var acc: i64 = step_ledger(mut t, {mult})
    let m = t.len()
    for i in 0..(m - 2) {{
        acc = zl_mix(acc, t.a[i] + t.b[i + 1] + t.c[i + 2])
    }}
    let p_in = opaque_id({probe})
    if p_in >= 0 {{
        if p_in < t.len() {{
            acc = zl_mix(acc, t.c[p_in])
        }}
    }}
    let p_out = opaque_id({oob_probe})
    if p_out >= 0 {{
        if p_out < t.len() {{
            acc = zl_mix(acc, t.c[p_out])
        }}
    }}
    // Exact integer-valued f64 SoA table loop (exercises Direct ARM64 NEON FMLA.2D!)
    var b = Motion::zeroed({n})
    for i in 0..{n} {{
        b.x[i] = (i * 2) as f64
        b.vx[i] = 4.0
    }}
    for s in 0..{steps} {{
        for i in 0..{n} {{
            b.x[i] = b.x[i] + b.vx[i] * 0.5
        }}
    }}
    var fsum: f64 = 0.0
    for i in 0..{n} {{
        fsum += b.x[i]
    }}
    acc = zl_mix(acc, fsum as i64)
    acc
}}
"#,
            k = k,
            n = n,
            mult = mult,
            bias = bias,
            steps = steps,
            probe = probe,
            oob_probe = oob_probe
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Batch 9 (6 kernels, LLVM-fallback under `--dev`): Slice reassignment (`s = s2`), slice-returning helpers,
/// tail-recursive `become` on `Slice<i64>`, `par for` + `par reduce` over SoA `table`, Struct-returning helper,
/// and `impl<T> Trait for Vec<T>`.
fn gen_batch_9_llvm_fallback_mixed(rng: &mut SplitMix64) -> (String, usize) {
    let mut src = String::from(COMMON_MIX_PRELUDE);
    src.push_str(
        r#"
table ParData {
    a: i64,
    b: i64,
    out: i64,
}

struct Box2 {
    x: i64,
    y: i64,
}

trait Measurable {
    fn size(self) -> i64
}

impl<T> Measurable for Vec<T> {
    fn size(self) -> i64 {
        self.len()
    }
}

fn make_box2(x: i64, y: i64) -> Box2 {
    Box2 { x: x, y: y }
}

fn sub_window(v: Vec<i64>, lo: i64, hi: i64) -> Slice<i64> {
    v[lo..hi]
}

fn sum_slice_tail(s: Slice<i64>, acc: i64) -> i64 {
    if s.len() == 0 {
        return acc
    }
    become sum_slice_tail(s[1..s.len()], zl_mix(acc, s[0]))
}
"#,
    );
    let count = 6;
    for k in 0..count {
        let big = rng.range(24, 48);
        let small = rng.range(6, 14);
        let wlo = rng.range(1, 3);
        let whi = rng.range(wlo + 3, small);
        let c1 = rng.range(2, 7);
        let c2 = rng.range(-20, 20);
        let par_n = rng.range(64, 192);
        let _ = write!(
            src,
            r#"
fn kernel_{k}() -> i64 {{
    var v = Vec<i64>::zeroed({big})
    for i in 0..{big} {{
        v[i] = i * {c1} + ({c2})
    }}
    var w = Vec<i64>::zeroed({small})
    for i in 0..{small} {{
        w[i] = (i + 2) * 9 - {k}
    }}
    var acc: i64 = v.size() + w.size()
    // Reassignment `s = s2` shrinking slice length across two backing Vecs
    var s = v[0..{big}]
    acc = zl_mix(acc, s[{big_m1}])
    let s2 = w[0..{small}]
    s = s2
    for i in 0..s.len() {{
        acc = zl_mix(acc, s[i])
    }}
    // Reassignment from slice-returning helper + tail-recursive `become` over Slice<i64>
    s = sub_window(w, {wlo}, {whi})
    acc = zl_mix(acc, sum_slice_tail(s, 11))
    // Struct-returning helper
    let bx = make_box2(acc & 4095, {k} * 17 + ({c2}))
    acc = zl_mix(acc, bx.x + bx.y * 3)
    // Deterministic multicore `par for` + `par reduce(+, 0)` on SoA table
    var pd = ParData::zeroed({par_n})
    for i in 0..{par_n} {{
        pd.a[i] = i * 3 + {k}
        pd.b[i] = (i & 15) - 7
    }}
    par for i in 0..{par_n} {{
        pd.out[i] = pd.a[i] * {c1} + pd.b[i] + ({c2})
    }}
    let psum = par reduce(+, 0) i in 0..{par_n} {{
        pd.out[i]
    }}
    acc = zl_mix(acc, psum)
    acc
}}
"#,
            k = k,
            big = big,
            big_m1 = big - 1,
            small = small,
            wlo = wlo,
            whi = whi,
            c1 = c1,
            c2 = c2,
            par_n = par_n
        );
    }
    append_batch_main(&mut src, count);
    (src, count)
}

/// Generates 10 randomized dynamic-trapping programs covering Vec OOB, negative OOB,
/// slice OOB, reassigned-slice stale-length OOB (P0-1), slice-creation OOB, table OOB,
/// broken while-loop invariant OOB, dynamic div0, guarded-then-clobbered rem0, and write OOB.
fn gen_dynamic_trapping_cases(rng: &mut SplitMix64) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(10);

    // Trap 0: Dynamic Vec upper-bound OOB (Direct ARM64)
    {
        let n = rng.range(8, 32);
        let delta = rng.range(0, 8);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var v = Vec<i64>::zeroed({n})
    let idx = opaque_id({n} + {delta})
    println_i64(v[idx])
    0
}}
"#
        );
        out.push(("trap_0_dyn_vec_oob_hi".into(), src));
    }

    // Trap 1: Dynamic Vec negative OOB (Direct ARM64)
    {
        let n = rng.range(8, 32);
        let delta = rng.range(1, 9);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var v = Vec<i64>::zeroed({n})
    let idx = opaque_id(-{delta})
    println_i64(v[idx])
    0
}}
"#
        );
        out.push(("trap_1_dyn_vec_oob_neg".into(), src));
    }

    // Trap 2: Dynamic sub-slice view OOB (Direct ARM64)
    {
        let n = rng.range(16, 36);
        let lo = rng.range(2, 6);
        let hi = rng.range(lo + 3, lo + 8);
        let slen = hi - lo;
        let delta = rng.range(0, 4);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var v = Vec<i64>::zeroed({n})
    let s = v[{lo}..{hi}]
    let idx = opaque_id({slen} + {delta})
    println_i64(s[idx])
    0
}}
"#
        );
        out.push(("trap_2_dyn_slice_oob".into(), src));
    }

    // Trap 3: P0-1 class — reassigned slice from opaque helper shrinking length (LLVM fallback + proof oracle)
    {
        let big = rng.range(48, 120);
        let small = rng.range(1, 5);
        let probe = rng.range(small + 2, big - 1);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn id_slice(s: Slice<i64>) -> Slice<i64> {{ s }}
fn oob_after_reassign(v: Vec<i64>, w: Vec<i64>) -> i64
    requires v.len() == {big} && w.len() == {small}
{{
    var s = v[0..{big}]
    s = id_slice(w[0..{small}])
    s[{probe}]
}}
fn main() -> i64 with io {{
    let v = Vec<i64>::zeroed({big})
    let w = Vec<i64>::zeroed({small})
    println_i64(oob_after_reassign(v, w))
    0
}}
"#
        );
        out.push(("trap_3_dyn_slice_reassign_shrink".into(), src));
    }

    // Trap 4: Dynamic invalid slice creation range `v[lo..hi]` where `hi > len` (Direct ARM64)
    {
        let n = rng.range(10, 28);
        let lo = rng.range(1, 5);
        let delta = rng.range(1, 7);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var v = Vec<i64>::zeroed({n})
    let hi = opaque_id({n} + {delta})
    let s = v[{lo}..hi]
    println_i64(s.len())
    0
}}
"#
        );
        out.push(("trap_4_dyn_slice_range_oob".into(), src));
    }

    // Trap 5: Dynamic SoA table column OOB (Direct ARM64)
    {
        let n = rng.range(10, 30);
        let delta = rng.range(0, 6);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
table Cells {{
    a: i64,
    b: i64,
}}
fn main() -> i64 with io {{
    var c = Cells::zeroed({n})
    let idx = opaque_id({n} + {delta})
    println_i64(c.a[idx])
    0
}}
"#
        );
        out.push(("trap_5_dyn_table_col_oob".into(), src));
    }

    // Trap 6: Broken `while` loop invariant violating `i >= 0` (tests Octagon widening soundness, Direct ARM64)
    {
        let n = rng.range(12, 28);
        let step = rng.range(1, 3);
        let start = rng.range(0, 2);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var arr = Vec<i64>::zeroed({n})
    var i: i64 = {start}
    let hi: i64 = arr.len()
    var acc: i64 = 0
    while i < hi {{
        acc += arr[i]
        i = i - opaque_id({step})
    }}
    println_i64(acc)
    0
}}
"#
        );
        out.push(("trap_6_dyn_while_broken_inv".into(), src));
    }

    // Trap 7: Dynamic integer division by zero (Direct ARM64)
    {
        let num = rng.range(100, 9999);
        let k = rng.range(7, 97);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    let d = opaque_id({k}) - {k}
    println_i64({num} / d)
    0
}}
"#
        );
        out.push(("trap_7_dyn_div_zero".into(), src));
    }

    // Trap 8: Guarded `if d != 0` then clobbered to dynamic 0 before `%` (tests Octagon invalidation, Direct ARM64)
    {
        let num = rng.range(100, 9999);
        let init_d = rng.range(3, 19);
        let m = rng.range(11, 89);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var d: i64 = {init_d}
    var acc: i64 = 0
    if d != 0 {{
        acc = {num} / d
        d = opaque_id({m}) - {m}
        acc = acc + ({num} % d)
    }}
    println_i64(acc)
    0
}}
"#
        );
        out.push(("trap_8_dyn_rem_zero_clobbered".into(), src));
    }

    // Trap 9: Dynamic Vec lvalue write OOB (Direct ARM64)
    {
        let n = rng.range(10, 26);
        let delta = rng.range(0, 5);
        let val = rng.range(1, 500);
        let src = format!(
            r#"{COMMON_MIX_PRELUDE}
fn main() -> i64 with io {{
    var v = Vec<i64>::zeroed({n})
    let idx = opaque_id({n} + {delta})
    v[idx] = {val}
    println_i64(v[0])
    0
}}
"#
        );
        out.push(("trap_9_dyn_vec_write_oob".into(), src));
    }

    out
}

#[test]
fn differential_fuzz_dual_backend_and_proof_oracle() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_diff_fuzz_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("failed to create temp dir");

    let mut rng = SplitMix64::new(0x5A45_4C4F_D1FF_F022);
    let mut stats = FuzzStats::default();

    let valid_batches: [(&str, (String, usize)); 10] = [
        ("batch_0_arith_div", gen_batch_0_arith_div(&mut rng)),
        ("batch_1_control_flow", gen_batch_1_control_flow(&mut rng)),
        ("batch_2_enums_structs_tail", gen_batch_2_enums_structs_tail(&mut rng)),
        ("batch_3_vec_octagon", gen_batch_3_vec_octagon(&mut rng)),
        ("batch_4_slices_shadow", gen_batch_4_slices_shadow(&mut rng)),
        ("batch_5_overlapping_slices", gen_batch_5_overlapping_slices(&mut rng)),
        ("batch_6_closures_hof", gen_batch_6_closures_hof(&mut rng)),
        ("batch_7_traits", gen_batch_7_traits(&mut rng)),
        ("batch_8_soa_tables", gen_batch_8_soa_tables(&mut rng)),
        ("batch_9_llvm_fallback_mixed", gen_batch_9_llvm_fallback_mixed(&mut rng)),
    ];

    for (name, (src, kernel_count)) in &valid_batches {
        run_differential_case(zelo, &tmp, name, src, false, &mut stats);
        stats.valid_kernels += *kernel_count;
    }

    let trap_cases = gen_dynamic_trapping_cases(&mut rng);
    for (name, src) in &trap_cases {
        run_differential_case(zelo, &tmp, name, src, true, &mut stats);
    }

    eprintln!(
        "DIFF_FUZZ_SUMMARY valid_programs={} valid_kernels={} trap_programs={} total_cases={} direct_arm64={} llvm_dev_fallback={} elided_bounds={} elided_div0={}",
        stats.valid_programs,
        stats.valid_kernels,
        stats.trap_programs,
        stats.valid_kernels + stats.trap_programs,
        stats.direct_arm64_builds,
        stats.llvm_dev_fallback_builds,
        stats.total_elided_bounds,
        stats.total_elided_div0
    );

    assert!(
        stats.valid_kernels >= 60,
        "expected >= 60 randomized valid kernels, got {}",
        stats.valid_kernels
    );
    assert_eq!(stats.trap_programs, 10, "expected 10 trapping cases");
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert!(
            stats.direct_arm64_builds >= 10,
            "expected Direct ARM64 Mach-O coverage >= 10 programs, got {} (llvm_fallback={})",
            stats.direct_arm64_builds,
            stats.llvm_dev_fallback_builds
        );
    }
    assert!(
        stats.llvm_dev_fallback_builds >= 2,
        "expected LLVM dev-fallback coverage >= 2 programs (Batch 9 + Trap 3), got {}",
        stats.llvm_dev_fallback_builds
    );
    assert!(
        stats.total_elided_bounds > 0 && stats.total_elided_div0 > 0,
        "expected Octagon to elide both bounds ({}) and div0 ({}) checks in release mode",
        stats.total_elided_bounds,
        stats.total_elided_div0
    );

    let _ = fs::remove_dir_all(&tmp);
}

fn extract_kv<'a>(line: &'a str, key: &str) -> &'a str {
    let prefix = format!("{}=", key);
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing `{}` in output line: {}", key, line))
}

#[test]
fn c_abi_zero_copy_c_and_rust_host_embedding() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root");
    let embed_dir = root.join("examples").join("c_abi_embed");
    let kernel_zl = embed_dir.join("kernel.zl");
    let host_c = embed_dir.join("host.c");
    let rust_host_rs = embed_dir.join("rust_host.rs");

    let tmp = std::env::temp_dir().join(format!("zelo_c_abi_embed_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("failed to create temp dir");

    let dylib_path = tmp.join("libzelo_embed.dylib");
    let header_path = tmp.join("libzelo_embed.h");

    // 1. Build `examples/c_abi_embed/kernel.zl` as a C ABI shared library + auto-generated `.h`
    let build = Command::new(zelo)
        .args([
            "build",
            "--lib",
            "--release",
            "--no-cache",
            kernel_zl.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke zelo build --lib");
    assert!(
        build.status.success(),
        "zelo build --lib failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(dylib_path.exists(), "missing output dylib {}", dylib_path.display());
    assert!(header_path.exists(), "missing generated header {}", header_path.display());

    // 2. Verify generated `.h` header contents & C ABI symbols
    let hdr = fs::read_to_string(&header_path).expect("failed to read generated .h");
    for required in [
        "ZeloSlice_f32",
        "ZeloTable_Particles",
        "zelo_lib_init",
        "zelo_alloc_unified",
        "zelo_free_unified",
        "zelo_gpu_sync",
        "zl_step_particles_cpu",
        "zl_saxpy_gpu",
        "zl_dot_slice_cpu",
    ] {
        assert!(
            hdr.contains(required),
            "generated header missing `{}`!\n--- header ---\n{}",
            required,
            hdr
        );
    }

    // 3. Compile & run C host with strict `-O3 -Wall -Wextra -Werror`
    let c_bin = tmp.join("c_host");
    let cc = Command::new("clang")
        .args([
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            host_c.to_str().unwrap(),
            "-I",
            tmp.to_str().unwrap(),
            "-L",
            tmp.to_str().unwrap(),
            "-lzelo_embed",
            &format!("-Wl,-rpath,{}", tmp.display()),
            "-lm",
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke clang");
    assert!(
        cc.status.success(),
        "clang host.c failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cc.stdout),
        String::from_utf8_lossy(&cc.stderr)
    );

    let c_run = Command::new(&c_bin)
        .output()
        .expect("failed to execute c_host");
    assert!(
        c_run.status.success(),
        "c_host failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&c_run.stdout),
        String::from_utf8_lossy(&c_run.stderr)
    );
    let c_stdout = String::from_utf8_lossy(&c_run.stdout);
    let c_line = c_stdout.trim();
    assert!(
        c_line.starts_with("C_HOST_OK "),
        "unexpected C host output: {}",
        c_line
    );
    assert_eq!(extract_kv(c_line, "n"), "8192");
    assert_eq!(extract_kv(c_line, "stepped"), "8192");
    assert_eq!(extract_kv(c_line, "gpu_n"), "8192");
    assert_eq!(extract_kv(c_line, "zero_copy"), "1");
    assert_eq!(extract_kv(c_line, "aligned_16k"), "1");
    let c_dot: f32 = extract_kv(c_line, "dot").parse().expect("valid c dot float");
    let c_err: f32 = extract_kv(c_line, "max_err")
        .parse()
        .expect("valid c max_err float");
    assert!(c_err <= 1e-4, "C host numerical error too large: {}", c_err);

    // 4. Compile & run pure `rustc` host linking `libzelo_embed.dylib`
    let rs_bin = tmp.join("rust_host");
    let rc = Command::new("rustc")
        .args([
            "-O",
            rust_host_rs.to_str().unwrap(),
            "-L",
            &format!("native={}", tmp.display()),
            "-l",
            "dylib=zelo_embed",
            "-C",
            &format!("link-arg=-Wl,-rpath,{}", tmp.display()),
            "-o",
            rs_bin.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke rustc");
    assert!(
        rc.status.success(),
        "rustc rust_host.rs failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rc.stdout),
        String::from_utf8_lossy(&rc.stderr)
    );

    let rs_run = Command::new(&rs_bin)
        .output()
        .expect("failed to execute rust_host");
    assert!(
        rs_run.status.success(),
        "rust_host failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rs_run.stdout),
        String::from_utf8_lossy(&rs_run.stderr)
    );
    let rs_stdout = String::from_utf8_lossy(&rs_run.stdout);
    let rs_line = rs_stdout.trim();
    assert!(
        rs_line.starts_with("RUST_HOST_OK "),
        "unexpected Rust host output: {}",
        rs_line
    );
    assert_eq!(extract_kv(rs_line, "n"), "8192");
    assert_eq!(extract_kv(rs_line, "stepped"), "8192");
    assert_eq!(extract_kv(rs_line, "gpu_n"), "8192");
    assert_eq!(extract_kv(rs_line, "zero_copy"), "1");
    assert_eq!(extract_kv(rs_line, "aligned_16k"), "1");
    let rs_dot: f32 = extract_kv(rs_line, "dot")
        .parse()
        .expect("valid rust dot float");
    let rs_err: f32 = extract_kv(rs_line, "max_err")
        .parse()
        .expect("valid rust max_err float");
    assert!(rs_err <= 1e-4, "Rust host numerical error too large: {}", rs_err);

    // 5. Cross-check independent reference dot product + C vs Rust bit-exact parity!
    let mut ref_dot: f32 = 0.0;
    for i in 0..8192usize {
        let sx = (((i % 7) as i32 - 3) as f32) * 0.5;
        let sy = (((i % 5) as i32 - 2) as f32) * 0.25;
        let sy_after = 2.5 * sx + sy;
        ref_dot += sx * sy_after;
    }
    assert!(
        (c_dot - ref_dot).abs() <= 1e-4 && (rs_dot - ref_dot).abs() <= 1e-4,
        "dot mismatch vs test oracle: c={} rs={} ref={}",
        c_dot,
        rs_dot,
        ref_dot
    );
    assert_eq!(
        extract_kv(c_line, "dot"),
        extract_kv(rs_line, "dot"),
        "C host and Rust host produced different dot products!"
    );

    eprintln!("{}\n{}", c_line, rs_line);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn carbon_c_abi_egraph_and_musttail_regression() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let tmp = std::env::temp_dir().join(format!("zelo_carbon_reg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // P0-1: C ABI rejects Slice return, by-value Struct param, mut Vec param, and bare f16 scalar
    for (name, src, expect_substr) in [
        (
            "abi_ret_slice",
            "pub fn f(s: Slice<f32>) -> Slice<f32> requires s.len() >= 1 { s[1..s.len()] }",
            "cannot return",
        ),
        (
            "abi_byval_struct",
            "struct S { a: i64, b: i64, c: i64 }\npub fn f(s: S) -> i64 { s.a + s.b + s.c }",
            "as `ref` or `mut` pointer",
        ),
        (
            "abi_mut_vec",
            "pub fn f(mut v: Vec<f32>, x: f32) { v.push(x) }",
            "cannot be `mut Vec",
        ),
        (
            "abi_scalar_f16",
            "pub fn f(x: f16) -> f16 { x }",
            "cannot return",
        ),
    ] {
        let p = tmp.join(format!("{}.zl", name));
        let out_lib = tmp.join(format!("lib{}.dylib", name));
        fs::write(&p, src).unwrap();
        let o = Command::new(zelo)
            .args(["build", "--lib", p.to_str().unwrap(), "-o", out_lib.to_str().unwrap()])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&o.stderr);
        assert!(
            !o.status.success() && stderr.contains(expect_substr),
            "{}: expected rejection containing `{}`, got status={:?} stderr:\n{}",
            name,
            expect_substr,
            o.status.code(),
            stderr
        );
    }

    // P0-2 + P0-3 + P1-4: static const `.rodata` input to Metal GPU (zero SIGBUS!),
    // nested struct passed by `mut` pointer (zero dropped fields!), digit-leading header `2d.h`,
    // C/C++ keywords (`default`, `class`) & `ref str` (`const char* const*`), AND static `.a` archive!
    let kernel_src = tmp.join("2d_nested.zl");
    fs::write(
        &kernel_src,
        r#"
struct Inner { a: i64, b: i64 }
struct Outer { head: Inner, tail: i64 }

pub fn set_outer_tail(mut o: Outer, default: i64, class: i64, ref tag: str) -> i64 {
    o.tail = o.head.a + o.head.b + default + class
    o.tail
}

pub fn rodata_gpu_saxpy(mut y: Slice<f32>, x: Slice<f32>, alpha: f32, n: i64) -> i64
    requires n >= 0 && n <= y.len() && n <= x.len()
{
    gpu for i in 0..n {
        y[i] = alpha * x[i] + y[i]
    }
    gpu_sync()
    n
}
"#,
    )
    .unwrap();
    let dylib = tmp.join("lib2d_nested.dylib");
    let hdr = tmp.join("2d.h");
    let b = Command::new(zelo)
        .args([
            "build",
            "--lib",
            "--no-cache",
            kernel_src.to_str().unwrap(),
            "-o",
            dylib.to_str().unwrap(),
            "--header",
            hdr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b.status.success(), "lib build failed:\n{}", String::from_utf8_lossy(&b.stderr));
    let hdr_txt = fs::read_to_string(&hdr).unwrap();
    assert!(hdr_txt.contains("#ifndef ZELO_HDR_2D_H"), "bad guard:\n{}", hdr_txt);
    assert!(hdr_txt.contains("ZeloStruct_Inner head;"), "missing nested field:\n{}", hdr_txt);
    assert!(hdr_txt.contains("const char* const* tag"), "bad ref str decl:\n{}", hdr_txt);

    // Also test `.a` static archive creation
    let static_a = tmp.join("lib2d_nested.a");
    let ba = Command::new(zelo)
        .args([
            "build",
            "--lib",
            "--no-cache",
            kernel_src.to_str().unwrap(),
            "-o",
            static_a.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(ba.status.success() && static_a.exists(), "static .a failed:\n{}", String::from_utf8_lossy(&ba.stderr));

    let c_test = tmp.join("test_rodata_nested.c");
    fs::write(
        &c_test,
        r#"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "2d.h"

static const float k_rodata_x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };

int main(void) {
    zelo_lib_init();
    ZeloStruct_Outer o = { .head = { .a = 10, .b = 20 }, .tail = 0 };
    const char *tag = "ok";
    int64_t r = zl_set_outer_tail(&o, 3, 4, &tag);
    assert(r == 37 && o.tail == 37 && o.head.a == 10 && o.head.b == 20);

    float *y_buf = (float *)zelo_alloc_unified(4 * sizeof(float));
    for (int i = 0; i < 4; i++) y_buf[i] = 10.0f;
    ZeloSlice_f32 y = { .len = 4, .cap = 4, .data = y_buf };
    ZeloSlice_f32 x = { .len = 4, .cap = 4, .data = (float *)k_rodata_x };
    int64_t n = zl_rodata_gpu_saxpy(&y, &x, 2.5f, 4);
    assert(n == 4);
    assert(fabsf(y_buf[0] - 12.5f) < 1e-5f && fabsf(y_buf[3] - 20.0f) < 1e-5f);
    zelo_free_unified(y_buf);
    printf("CARBON_CABI_OK\n");
    return 0;
}
"#,
    )
    .unwrap();
    let c_bin = tmp.join("test_rodata_nested");
    let cc = Command::new("clang")
        .args([
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            c_test.to_str().unwrap(),
            &format!("-I{}", tmp.display()),
            &format!("-L{}", tmp.display()),
            "-l2d_nested",
            &format!("-Wl,-rpath,{}", tmp.display()),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cc.status.success(), "clang nested/rodata failed:\n{}", String::from_utf8_lossy(&cc.stderr));
    let cr = Command::new(&c_bin).output().unwrap();
    assert!(cr.status.success() && String::from_utf8_lossy(&cr.stdout).contains("CARBON_CABI_OK"));

    // P1-1: E-Graph must NEVER fold away trapping `v[oob] * 0` or `(100 / zero) & 0`!
    let trap_mul0 = tmp.join("trap_mul0.zl");
    fs::write(
        &trap_mul0,
        r#"
fn dyn_idx(k: i64) -> i64 { k * 33 }
fn main() -> i64 with io {
    var v = Vec<i64>::zeroed(4)
    let oob = dyn_idx(3)
    println_i64(v[oob] * 0)
    0
}
"#,
    )
    .unwrap();
    for args in [
        vec!["run", "--dev", trap_mul0.to_str().unwrap()],
        vec!["run", "--release", trap_mul0.to_str().unwrap()],
        vec!["run", "--release", "--no-proof-elision", trap_mul0.to_str().unwrap()],
    ] {
        let r = Command::new(zelo).args(&args).output().unwrap();
        assert!(!r.status.success(), "v[oob] * 0 MUST trap under {:?}!", args);
    }

    // P1-2 + P1-5: Cross-arity `become` + `ensures` contract verified across `--release` & `--no-proof-elision`
    let become_ens = tmp.join("become_ensures.zl");
    fs::write(
        &become_ens,
        r#"
fn sum_acc(n: i64, acc: i64) -> i64 {
    if n <= 0 { return acc }
    become sum_acc(n - 1, acc + n)
}
fn sum_to(n: i64) -> i64 requires n >= 0 ensures result >= 0 {
    become sum_acc(n, 0)
}
fn main() -> i64 with io {
    println_i64(sum_to(100))
    0
}
"#,
    )
    .unwrap();
    for args in [
        vec!["run", "--release", become_ens.to_str().unwrap()],
        vec!["run", "--release", "--no-proof-elision", become_ens.to_str().unwrap()],
    ] {
        let r = Command::new(zelo).args(&args).output().unwrap();
        assert!(r.status.success(), "cross-arity become failed ({:?}): {}", args, String::from_utf8_lossy(&r.stderr));
        assert_eq!(String::from_utf8_lossy(&r.stdout).trim(), "5050");
    }

    // P1-3: Hoisted `@zelo_gpu_sync()` — verify `zl_dot_slice_cpu` has ZERO syncs inside `for_body`!
    let ir_out = Command::new(zelo)
        .args(["emit-ir", root.join("examples/c_abi_embed/kernel.zl").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ir_out.status.success());
    let ir = String::from_utf8_lossy(&ir_out.stdout);
    let dot_fn_start = ir.find("@zl_dot_slice_cpu(").expect("zl_dot_slice_cpu in IR");
    let dot_fn_body = &ir[dot_fn_start..];
    let dot_fn_end = dot_fn_body.find("\n}\n").unwrap_or(dot_fn_body.len());
    let dot_fn_ir = &dot_fn_body[..dot_fn_end];
    let sync_count = dot_fn_ir.matches("call void @zelo_gpu_sync()").count();
    assert_eq!(
        sync_count, 1,
        "expected exactly 1 hoisted entry @zelo_gpu_sync() in zl_dot_slice_cpu (zero inside loop!), found {}:\n{}",
        sync_count, dot_fn_ir
    );

    let _ = fs::remove_dir_all(&tmp);
}
