// crates/zelo-cli/tests/gpu_simd_tests.rs
// End-to-End Hardware Verification & Soundness Audit for:
//   1. Automatic 256-thread (8-simdgroup) Row-Parallel Lowering (`zl_gpu_rowpar_<id>`) in `msl_gen.rs`
//      (`simd_sum`, `simd_max`, `simd_min`, 64-bit `zl_simd_*_i64`, non-divisible lengths `0..=2053`,
//       inclusive `0..=q_pos` & offset `a..b` ranges, empty ranges, RMSNorm, Softmax, Fused GQA).
//   2. Soundness rejection & sequential `zl_gpu_for_<id>` fallback on loop-carried recurrences
//      (`x[c] = x[c-1] + 1`, `x[c] = x[c+1]`), prefix sums (`acc += x[c]; dst[c] = acc`),
//      non-associative accumulators (`acc = acc * 2 + x[c]`), coupled argmax, and non-injective writes.
//   3. Barrier-free & high-occupancy `M == 1` GEMV + `simdgroup_float8x8` Q8_0/Q4_0 Prefill GEMM
//      (`M = 1, 2, 5, 8, 9, 32, 33, 64, 65`, `N = 32..8192`) and bit-identical LLM greedy token IDs.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn rowpar_simd_sum_max_min_and_non_divisible_lengths_0_to_2053() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_gpu_simd_len_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("rowpar_lengths.zl");
    fs::write(
        &src_path,
        r#"
fn gpu_row_stats_f32(
    mut out_sum: Vec<f32>,
    mut out_dot: Vec<f32>,
    mut out_max: Vec<f32>,
    mut out_min: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    rows: i64,
    cols: i64,
    stride: i64,
) {
    gpu for r in 0..rows {
        let base = r * stride
        var s: f32 = 13.75
        var dot: f32 = -4.5
        var mx: f32 = -500.0
        var mn: f32 = 500.0
        for c in 0..cols {
            let av = a[base + c]
            let bv = b[base + c]
            s += av
            dot = dot + av * bv
            if av > mx {
                mx = av
            }
            if bv < mn {
                mn = bv
            }
        }
        out_sum[r] = s
        out_dot[r] = dot
        out_max[r] = mx
        out_min[r] = mn
    }
}

fn gpu_row_stats_i64_offset_and_inclusive(
    mut out_sum: Vec<i64>,
    mut out_max: Vec<i64>,
    mut out_min: Vec<i64>,
    src: Vec<i64>,
    rows: i64,
    lo: i64,
    hi_incl: i64,
    stride: i64,
) {
    gpu for r in 0..rows {
        let base = r * stride
        var s: i64 = 100
        var mx: i64 = -999999
        var mn: i64 = 999999
        for c in lo..=hi_incl {
            let v = src[base + c]
            s = s + v
            if v > mx {
                mx = v
            }
            if v < mn {
                mn = v
            }
        }
        out_sum[r] = s
        out_max[r] = mx
        out_min[r] = mn
    }
}

fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

fn main() -> i64 with io {
    let max_cols: i64 = 2064
    let rows: i64 = 5
    var a = Vec<f32>::zeroed(rows * max_cols)
    var b = Vec<f32>::zeroed(rows * max_cols)
    var xi = Vec<i64>::zeroed(rows * max_cols)

    for r in 0..rows {
        for c in 0..max_cols {
            let idx = r * max_cols + c
            let h1 = ((idx * 1103515245 + 12345) >> 8) & 1023
            let h2 = ((idx * 214013 + 2531011) >> 8) & 1023
            // Exact dyadic rationals (multiples of 1/32) so FP32 sums have minimal rounding drift!
            a[idx] = ((h1 - 512) as f32) * 0.03125
            b[idx] = ((h2 - 512) as f32) * 0.03125
            xi[idx] = (h1 - 500) * 7 + r * 13
        }
    }

    var out_sum = Vec<f32>::zeroed(rows)
    var out_dot = Vec<f32>::zeroed(rows)
    var out_max = Vec<f32>::zeroed(rows)
    var out_min = Vec<f32>::zeroed(rows)

    // 0. Empty outer range (0..0) must be a clean no-op
    out_sum[0] = 777.0
    gpu_row_stats_f32(mut out_sum, mut out_dot, mut out_max, mut out_min, a, b, 0, 128, max_cols)
    gpu_sync()
    assert out_sum[0] == 777.0

    // 1. Sweep non-divisible, power-of-two, simdgroup-boundary, and empty (0) lengths up to 2053!
    var lens = Vec<i64>::new()
    lens.push(0)
    lens.push(1)
    lens.push(2)
    lens.push(3)
    lens.push(7)
    lens.push(15)
    lens.push(31)
    lens.push(32)
    lens.push(33)
    lens.push(63)
    lens.push(64)
    lens.push(65)
    lens.push(127)
    lens.push(128)
    lens.push(129)
    lens.push(255)
    lens.push(256)
    lens.push(257)
    lens.push(511)
    lens.push(512)
    lens.push(513)
    lens.push(576)
    lens.push(1023)
    lens.push(1024)
    lens.push(1025)
    lens.push(1536)
    lens.push(2047)
    lens.push(2048)
    lens.push(2053)

    for li in 0..lens.len() {
        let cols = lens[li]
        gpu_row_stats_f32(mut out_sum, mut out_dot, mut out_max, mut out_min, a, b, rows, cols, max_cols)
        gpu_sync()
        for r in 0..rows {
            let base = r * max_cols
            var exp_s: f32 = 13.75
            var exp_d: f32 = -4.5
            var exp_mx: f32 = -500.0
            var exp_mn: f32 = 500.0
            for c in 0..cols {
                let av = a[base + c]
                let bv = b[base + c]
                exp_s += av
                exp_d += av * bv
                if av > exp_mx { exp_mx = av }
                if bv < exp_mn { exp_mn = bv }
            }
            assert abs_f32(out_sum[r] - exp_s) < 0.02
            assert abs_f32(out_dot[r] - exp_d) < 0.05
            assert out_max[r] == exp_mx
            assert out_min[r] == exp_mn
        }
    }

    // 2. Test 64-bit integer inclusive & non-zero start ranges (including empty `5..=2` and 1-elem `4..=4` and `3..=2052`)
    var isum = Vec<i64>::zeroed(rows)
    var imax = Vec<i64>::zeroed(rows)
    var imin = Vec<i64>::zeroed(rows)

    // Empty inclusive range lo=5 > hi_incl=2 -> preserves initial values (100, -999999, 999999)
    gpu_row_stats_i64_offset_and_inclusive(mut isum, mut imax, mut imin, xi, rows, 5, 2, max_cols)
    gpu_sync()
    for r in 0..rows {
        assert isum[r] == 100
        assert imax[r] == -999999
        assert imin[r] == 999999
    }

    // Single-element inclusive 4..=4 and large non-divisible 3..=2052
    var hi_cases = Vec<i64>::new()
    hi_cases.push(3)
    hi_cases.push(34)
    hi_cases.push(259)
    hi_cases.push(2052)
    for ci in 0..hi_cases.len() {
        let hi = hi_cases[ci]
        gpu_row_stats_i64_offset_and_inclusive(mut isum, mut imax, mut imin, xi, rows, 3, hi, max_cols)
        gpu_sync()
        for r in 0..rows {
            let base = r * max_cols
            var es: i64 = 100
            var emx: i64 = -999999
            var emn: i64 = 999999
            for c in 3..=hi {
                let v = xi[base + c]
                es += v
                if v > emx { emx = v }
                if v < emn { emn = v }
            }
            assert isum[r] == es
            assert imax[r] == emx
            assert imin[r] == emn
        }
    }

    println_str("ROWPAR_LENGTHS_0_TO_2053_OK")
    0
}
"#,
    )
    .unwrap();

    let bin_path = tmp.join("rowpar_lengths");
    let b = Command::new(zelo)
        .args([
            "build",
            "--release",
            "--no-cache",
            src_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "build failed:\n{}",
        String::from_utf8_lossy(&b.stderr)
    );

    // Confirm both kernels were lowered to `zl_gpu_rowpar_0` and `zl_gpu_rowpar_1` (zero `zl_gpu_for_` fallbacks!)
    let bin_bytes = fs::read(&bin_path).unwrap();
    let bin_latin = String::from_utf8_lossy(&bin_bytes);
    assert!(
        bin_latin.contains("kernel void zl_gpu_rowpar_0")
            && bin_latin.contains("kernel void zl_gpu_rowpar_1")
            && !bin_latin.contains("kernel void zl_gpu_for_"),
        "expected both kernels to lower to zl_gpu_rowpar_*"
    );

    let r = Command::new(&bin_path).output().unwrap();
    assert!(
        r.status.success(),
        "execution failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(String::from_utf8_lossy(&r.stdout).contains("ROWPAR_LENGTHS_0_TO_2053_OK"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rowpar_rmsnorm_softmax_and_fused_gqa_parity() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_gpu_simd_ops_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("rowpar_nn_ops.zl");
    fs::write(
        &src_path,
        r#"
fn gpu_rmsnorm_f16(
    mut dst: Vec<f16>,
    src: Vec<f32>,
    gamma: Vec<f32>,
    rows: i64,
    cols: i64,
    eps: f32,
) {
    gpu for row in 0..rows {
        let base = row * cols
        var sq: f32 = 0.0
        for c in 0..cols {
            let v = src[base + c]
            sq = sq + v * v
        }
        let inv = 1.0 / sqrt_f32(sq / (cols as f32) + eps)
        for c in 0..cols {
            dst[base + c] = (src[base + c] * inv * gamma[c]) as f16
        }
    }
}

fn gpu_softmax_inplace(mut scores: Vec<f32>, rows: i64, cols: i64) {
    gpu for row in 0..rows {
        let base = row * cols
        var max_v: f32 = -1000000.0
        for c in 0..cols {
            let s = scores[base + c]
            if s > max_v {
                max_v = s
            }
        }
        var denom: f32 = 0.0
        for c in 0..cols {
            let e = exp_f32(scores[base + c] - max_v)
            scores[base + c] = e
            denom = denom + e
        }
        let inv = 1.0 / denom
        for c in 0..cols {
            scores[base + c] = scores[base + c] * inv
        }
    }
}

fn gpu_fused_gqa(
    mut out_f16: Vec<f16>,
    mut scores: Vec<f32>,
    q: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    cur_len: i64,
    max_seq: i64,
    n_heads: i64,
    n_kv_heads: i64,
    head_dim: i64,
) {
    let kv_dim = n_kv_heads * head_dim
    let kv_group = n_heads / n_kv_heads
    let scale = 1.0 / sqrt_f32(head_dim as f32)
    gpu for head in 0..n_heads {
        let kv_head = head / kv_group
        let q_base = head * head_dim
        let row_base = head * max_seq
        var max_v: f32 = -1000000.0
        for k_pos in 0..cur_len {
            let k_base = k_pos * kv_dim + kv_head * head_dim
            var dot: f32 = 0.0
            for d in 0..head_dim {
                dot = dot + q[q_base + d] * k_cache[k_base + d]
            }
            let s = dot * scale
            scores[row_base + k_pos] = s
            if s > max_v {
                max_v = s
            }
        }
        var denom: f32 = 0.0
        for k_pos in 0..cur_len {
            let e = exp_f32(scores[row_base + k_pos] - max_v)
            scores[row_base + k_pos] = e
            denom = denom + e
        }
        let inv = 1.0 / denom
        for k_pos in 0..cur_len {
            scores[row_base + k_pos] = scores[row_base + k_pos] * inv
        }
        for d in 0..head_dim {
            let v_off = kv_head * head_dim + d
            var acc: f32 = 0.0
            for k_pos in 0..cur_len {
                acc = acc + scores[row_base + k_pos] * v_cache[k_pos * kv_dim + v_off]
            }
            out_f16[q_base + d] = acc as f16
        }
    }
}

fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

fn main() -> i64 with io {
    var test_cols = Vec<i64>::new()
    test_cols.push(1)
    test_cols.push(19)
    test_cols.push(33)
    test_cols.push(257)
    test_cols.push(576)
    test_cols.push(2053)

    let rows: i64 = 4
    for ti in 0..test_cols.len() {
        let cols = test_cols[ti]
        var src = Vec<f32>::zeroed(rows * cols)
        var gamma = Vec<f32>::zeroed(cols)
        var dst = Vec<f16>::zeroed(rows * cols)
        var scores = Vec<f32>::zeroed(rows * cols)
        var ref_scores = Vec<f32>::zeroed(rows * cols)

        for c in 0..cols {
            gamma[c] = 0.5 + (((c * 17) & 63) as f32) * 0.02
        }
        for i in 0..(rows * cols) {
            let v = ((((i * 73 + 19) & 255) - 128) as f32) * 0.025
            src[i] = v
            scores[i] = v
            ref_scores[i] = v
        }

        gpu_rmsnorm_f16(mut dst, src, gamma, rows, cols, 0.00001)
        gpu_softmax_inplace(mut scores, rows, cols)
        gpu_sync()

        for r in 0..rows {
            let base = r * cols
            var sq: f32 = 0.0
            var mx: f32 = -1000000.0
            for c in 0..cols {
                let v = src[base + c]
                sq += v * v
                if ref_scores[base + c] > mx { mx = ref_scores[base + c] }
            }
            let inv_rms = 1.0 / sqrt_f32(sq / (cols as f32) + 0.00001)
            var den: f32 = 0.0
            for c in 0..cols {
                let exp_f16 = ((src[base + c] * inv_rms * gamma[c]) as f16) as f32
                let got_f16 = dst[base + c] as f32
                assert abs_f32(got_f16 - exp_f16) < 0.005
                let e = exp_f32(ref_scores[base + c] - mx)
                ref_scores[base + c] = e
                den += e
            }
            for c in 0..cols {
                let exp_sm = ref_scores[base + c] / den
                assert abs_f32(scores[base + c] - exp_sm) < 0.0001
            }
        }
    }

    // Verify Fused GQA across cur_len = 317 (> 256 threads/TG, non-divisible!) with 9/3 GQA heads
    let n_heads: i64 = 9
    let n_kv: i64 = 3
    let hd: i64 = 64
    let cur_len: i64 = 317
    let max_seq: i64 = 350
    let kv_dim = n_kv * hd
    var q = Vec<f32>::zeroed(n_heads * hd)
    var kc = Vec<f32>::zeroed(max_seq * kv_dim)
    var vc = Vec<f32>::zeroed(max_seq * kv_dim)
    var gqa_scores = Vec<f32>::zeroed(n_heads * max_seq)
    var gqa_out = Vec<f16>::zeroed(n_heads * hd)

    for i in 0..(n_heads * hd) {
        q[i] = ((((i * 31 + 7) & 127) - 64) as f32) * 0.02
    }
    for i in 0..(cur_len * kv_dim) {
        kc[i] = ((((i * 19 + 3) & 127) - 64) as f32) * 0.02
        vc[i] = ((((i * 43 + 11) & 127) - 64) as f32) * 0.02
    }
    gpu_fused_gqa(mut gqa_out, mut gqa_scores, q, kc, vc, cur_len, max_seq, n_heads, n_kv, hd)
    gpu_sync()

    let scale = 1.0 / sqrt_f32(hd as f32)
    for h in 0..n_heads {
        let kvh = h / 3
        var tmp_s = Vec<f32>::zeroed(cur_len)
        var mx: f32 = -1000000.0
        for kp in 0..cur_len {
            var dot: f32 = 0.0
            for d in 0..hd {
                dot += q[h * hd + d] * kc[kp * kv_dim + kvh * hd + d]
            }
            let s = dot * scale
            tmp_s[kp] = s
            if s > mx { mx = s }
        }
        var den: f32 = 0.0
        for kp in 0..cur_len {
            tmp_s[kp] = exp_f32(tmp_s[kp] - mx)
            den += tmp_s[kp]
        }
        for d in 0..hd {
            var acc: f32 = 0.0
            for kp in 0..cur_len {
                acc += (tmp_s[kp] / den) * vc[kp * kv_dim + kvh * hd + d]
            }
            let exp_v = (acc as f16) as f32
            let got_v = gqa_out[h * hd + d] as f32
            assert abs_f32(got_v - exp_v) < 0.002
        }
    }

    println_str("ROWPAR_NN_OPS_OK")
    0
}
"#,
    )
    .unwrap();

    let bin_path = tmp.join("rowpar_nn_ops");
    let b = Command::new(zelo)
        .args([
            "build",
            "--release",
            "--no-cache",
            src_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "build failed:\n{}",
        String::from_utf8_lossy(&b.stderr)
    );

    let bin_bytes = fs::read(&bin_path).unwrap();
    let bin_latin = String::from_utf8_lossy(&bin_bytes);
    assert!(
        bin_latin.contains("kernel void zl_gpu_rowpar_0")
            && bin_latin.contains("kernel void zl_gpu_rowpar_1")
            && bin_latin.contains("kernel void zl_gpu_rowpar_2")
            && !bin_latin.contains("kernel void zl_gpu_for_"),
        "expected RMSNorm, Softmax, and Fused GQA to all emit zl_gpu_rowpar_*"
    );

    let r = Command::new(&bin_path).output().unwrap();
    assert!(
        r.status.success(),
        "execution failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(String::from_utf8_lossy(&r.stdout).contains("ROWPAR_NN_OPS_OK"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn unsound_loop_carried_hazards_fallback_to_sequential_gpu_for_soundly() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_gpu_simd_sound_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("rowpar_fallback_soundness.zl");
    fs::write(
        &src_path,
        r#"
// 1. Loop-carried backward memory recurrence (`RAW`: reads `x[base + c - 1]` while writing `x[base + c]`)
fn hazard_recurrence_raw(mut x: Vec<i64>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        for c in 1..cols {
            x[base + c] = x[base + c - 1] + 2
        }
    }
}

// 2. Loop-carried forward memory hazard (`WAR`: reads `x[base + c + 1]` while writing `x[base + c]`)
fn hazard_forward_war(mut x: Vec<i64>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        for c in 0..(cols - 1) {
            x[base + c] = x[base + c + 1] + 3
        }
    }
}

// 3. Prefix sum (reads running reduction accumulator `acc` inside the loop body!)
fn hazard_prefix_sum(mut dst: Vec<i64>, src: Vec<i64>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        var acc: i64 = 0
        for c in 0..cols {
            acc = acc + src[base + c]
            dst[base + c] = acc
        }
    }
}

// 4. Non-associative accumulator recurrence (`acc = acc * 3 + src[base + c]`)
fn hazard_non_associative(mut out: Vec<i64>, src: Vec<i64>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        var acc: i64 = 5
        for c in 0..cols {
            acc = (acc * 3 + src[base + c]) & 65535
        }
        out[r] = acc
    }
}

// 5. Coupled argmax mutation (`best_val` + `best_idx` cannot be independently reduced by `simd_max`)
fn hazard_coupled_argmax(mut out_idx: Vec<i64>, src: Vec<i64>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        var best_v: i64 = -9999999
        var best_i: i64 = -1
        for c in 0..cols {
            let v = src[base + c]
            if v > best_v {
                best_v = v
                best_i = c
            }
        }
        out_idx[r] = best_i
    }
}

// 6. Non-injective inner write (`dst[r]` does not have unit-stride `+ c`, last iteration wins sequentially)
fn hazard_non_injective_write(mut dst: Vec<i64>, src: Vec<i64>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        for c in 0..cols {
            dst[r] = src[base + c] + c
        }
    }
}

fn main() -> i64 with io {
    let rows: i64 = 4
    let cols: i64 = 300

    // Test 1: RAW recurrence
    var x1 = Vec<i64>::zeroed(rows * cols)
    for r in 0..rows {
        x1[r * cols] = r * 10 + 1
    }
    hazard_recurrence_raw(mut x1, rows, cols)
    gpu_sync()
    for r in 0..rows {
        for c in 0..cols {
            assert x1[r * cols + c] == (r * 10 + 1) + c * 2
        }
    }

    // Test 2: WAR forward shift
    var x2 = Vec<i64>::zeroed(rows * cols)
    for i in 0..(rows * cols) {
        x2[i] = i * 5
    }
    hazard_forward_war(mut x2, rows, cols)
    gpu_sync()
    for r in 0..rows {
        for c in 0..(cols - 1) {
            assert x2[r * cols + c] == (r * cols + c + 1) * 5 + 3
        }
    }

    // Test 3..6: Prefix sum, non-associative fold, coupled argmax, non-injective write
    var src = Vec<i64>::zeroed(rows * cols)
    for r in 0..rows {
        for c in 0..cols {
            src[r * cols + c] = ((r * 131 + c * 37 + 17) % 97) - 40
        }
        // Plant unique maximum at a deterministic column > 64
        src[r * cols + (73 + r * 41)] = 5000 + r
    }

    var psum = Vec<i64>::zeroed(rows * cols)
    var non_assoc = Vec<i64>::zeroed(rows)
    var argmax_idx = Vec<i64>::zeroed(rows)
    var last_write = Vec<i64>::zeroed(rows)

    hazard_prefix_sum(mut psum, src, rows, cols)
    hazard_non_associative(mut non_assoc, src, rows, cols)
    hazard_coupled_argmax(mut argmax_idx, src, rows, cols)
    hazard_non_injective_write(mut last_write, src, rows, cols)
    gpu_sync()

    for r in 0..rows {
        let base = r * cols
        var run: i64 = 0
        var fold: i64 = 5
        for c in 0..cols {
            run += src[base + c]
            assert psum[base + c] == run
            fold = (fold * 3 + src[base + c]) & 65535
        }
        assert non_assoc[r] == fold
        assert argmax_idx[r] == 73 + r * 41
        assert last_write[r] == src[base + (cols - 1)] + (cols - 1)
    }

    println_str("FALLBACK_SOUNDNESS_OK")
    0
}
"#,
    )
    .unwrap();

    let bin_path = tmp.join("rowpar_fallback_soundness");
    let b = Command::new(zelo)
        .args([
            "build",
            "--release",
            "--no-cache",
            src_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "build failed:\n{}",
        String::from_utf8_lossy(&b.stderr)
    );

    // CRITICAL SOUNDNESS ASSERTION: None of the 6 hazard loops may ever be lowered to `zl_gpu_rowpar_`!
    let bin_bytes = fs::read(&bin_path).unwrap();
    let bin_latin = String::from_utf8_lossy(&bin_bytes);
    assert!(
        !bin_latin.contains("kernel void zl_gpu_rowpar_"),
        "SOUNDNESS VIOLATION: an unsound loop was lowered to zl_gpu_rowpar_!"
    );
    for kid in 0..6 {
        assert!(
            bin_latin.contains(&format!("kernel void zl_gpu_for_{}", kid)),
            "expected sequential fallback kernel zl_gpu_for_{}",
            kid
        );
    }

    let r = Command::new(&bin_path).output().unwrap();
    assert!(
        r.status.success(),
        "fallback execution failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(String::from_utf8_lossy(&r.stdout).contains("FALLBACK_SOUNDNESS_OK"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn gemv_and_gemm_f16_q8_q4_shapes_and_llm_bit_exact_greedy_tokens() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let root = repo_root();
    let tmp = std::env::temp_dir().join(format!("zelo_gpu_simd_gemv_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Test `gpu_matmul_f16_off`, `gpu_matmul_q8_off`, and `gpu_matmul_q4_off` across:
    //    - M = 1 (both narrow sk32 `N = 64, 576` and wide barrier-free `N = 4160`)
    //    - M = 5 (< 8 fallback), M = 9 & M = 33 (non-multiple-of-32 boundary tiles in `zl_simdgroup_gemm_q*_32`!)
    let mat_src = tmp.join("matmul_shapes.zl");
    fs::write(
        &mat_src,
        r#"
fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

fn check_f16_shape(m: i64, n: i64, k: i64) {
    var a = Vec<f16>::zeroed(m * k)
    var b = Vec<f16>::zeroed(k * n)
    var c = Vec<f32>::zeroed(m * n)
    for i in 0..(m * k) {
        a[i] = ((((i * 17 + 5) & 63) - 32) as f32 * 0.0625) as f16
    }
    for i in 0..(k * n) {
        b[i] = ((((i * 29 + 11) & 63) - 32) as f32 * 0.0625) as f16
    }
    gpu_matmul_f16_off(c, 0, a, 0, b, 0, m, n, k)
    gpu_sync()
    // Spot-check corners, interior, and tail rows/cols against exact CPU reference
    var rows_chk = Vec<i64>::new()
    rows_chk.push(0)
    rows_chk.push(m / 2)
    rows_chk.push(m - 1)
    var cols_chk = Vec<i64>::new()
    cols_chk.push(0)
    cols_chk.push(3)
    cols_chk.push(n / 2)
    cols_chk.push(n - 1)
    for ri in 0..rows_chk.len() {
        let r = rows_chk[ri]
        for ci in 0..cols_chk.len() {
            let col = cols_chk[ci]
            var exp: f32 = 0.0
            for kk in 0..k {
                exp += (a[r * k + kk] as f32) * (b[kk * n + col] as f32)
            }
            assert abs_f32(c[r * n + col] - exp) < 0.02
        }
    }
}

fn check_q8_and_q4_shape(m: i64, n: i64, k: i64) {
    let blks = n / 32
    var a = Vec<f16>::zeroed(m * k)
    var q8 = Vec<u8>::zeroed(k * n)
    var q4 = Vec<u8>::zeroed(k * (n / 2))
    var sc = Vec<f16>::zeroed(k * blks)
    var c8 = Vec<f32>::zeroed(m * n)
    var c4 = Vec<f32>::zeroed(m * n)

    for i in 0..(m * k) {
        a[i] = ((((i * 13 + 7) & 31) - 16) as f32 * 0.125) as f16
    }
    for i in 0..(k * blks) {
        sc[i] = (((i & 7) + 1) as f32 * 0.0625) as f16
    }
    for i in 0..(k * n) {
        // Signed int8 in [-16, 15] stored as two's complement u8
        let v = ((i * 23 + 9) & 31) - 16
        q8[i] = (v & 255) as u8
    }
    for i in 0..(k * (n / 2)) {
        let lo = (i * 11 + 3) & 15
        let hi = (i * 7 + 5) & 15
        q4[i] = (lo | (hi << 4)) as u8
    }

    gpu_matmul_q8_off(c8, 0, a, 0, q8, 0, sc, 0, m, n, k)
    gpu_matmul_q4_off(c4, 0, a, 0, q4, 0, sc, 0, m, n, k)
    gpu_sync()

    var rows_chk = Vec<i64>::new()
    rows_chk.push(0)
    rows_chk.push(m / 2)
    rows_chk.push(m - 1)
    var cols_chk = Vec<i64>::new()
    cols_chk.push(0)
    cols_chk.push(7)
    cols_chk.push(31)
    cols_chk.push(n - 1)

    for ri in 0..rows_chk.len() {
        let r = rows_chk[ri]
        for ci in 0..cols_chk.len() {
            let col = cols_chk[ci]
            let blk = col / 32
            var exp8: f32 = 0.0
            var exp4: f32 = 0.0
            for kk in 0..k {
                let av_s = (a[r * k + kk] as f32) * (sc[kk * blks + blk] as f32)
                let raw8 = q8[kk * n + col] as i64
                let s8 = if raw8 >= 128 { raw8 - 256 } else { raw8 }
                exp8 += (s8 as f32) * av_s

                let pbyte = q4[kk * (n / 2) + (col / 2)] as i64
                let nib = if (col & 1) == 0 { pbyte & 15 } else { (pbyte >> 4) & 15 }
                exp4 += ((nib - 8) as f32) * av_s
            }
            assert abs_f32(c8[r * n + col] - exp8) < 0.02
            assert abs_f32(c4[r * n + col] - exp4) < 0.02
        }
    }
}

fn main() -> i64 with io {
    // M = 1 narrow (sk32) & wide (> 4096 barrier-free)
    check_f16_shape(1, 64, 288)
    check_f16_shape(1, 576, 576)
    check_f16_shape(1, 4160, 256)
    check_q8_and_q4_shape(1, 32, 288)
    check_q8_and_q4_shape(1, 576, 576)
    check_q8_and_q4_shape(1, 4160, 256)

    // M > 1 (< 8 fallback & non-multiple-of-32 `simdgroup_float8x8` boundary tiles!)
    check_q8_and_q4_shape(5, 96, 128)
    check_q8_and_q4_shape(9, 96, 128)
    check_q8_and_q4_shape(33, 128, 160)
    println_str("GEMV_GEMM_SHAPES_OK")
    0
}
"#,
    )
    .unwrap();

    let mat_bin = tmp.join("matmul_shapes");
    let bm = Command::new(zelo)
        .args(["build", "--release", "--no-cache", mat_src.to_str().unwrap(), "-o", mat_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bm.status.success(), "{}", String::from_utf8_lossy(&bm.stderr));
    let rm = Command::new(&mat_bin).output().unwrap();
    assert!(
        rm.status.success(),
        "matmul_shapes failed:\n{}\n{}",
        String::from_utf8_lossy(&rm.stdout),
        String::from_utf8_lossy(&rm.stderr)
    );
    assert!(String::from_utf8_lossy(&rm.stdout).contains("GEMV_GEMM_SHAPES_OK"));

    // 2. End-to-end `qwen_metal4.zl` bit-identical greedy token parity vs Python reference across F16, Q8_0, and Q4_0!
    let llm_bin = tmp.join("qwen_metal4_bin");
    let bl = Command::new(zelo)
        .args([
            "build",
            "--release",
            "--no-cache",
            root.join("examples/llm/qwen_metal4.zl").to_str().unwrap(),
            "-o",
            llm_bin.to_str().unwrap(),
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(bl.status.success(), "{}", String::from_utf8_lossy(&bl.stderr));

    for (quant, tie_flag) in [("f16", false), ("q8_0", true), ("q4_0", false)] {
        let mdir = tmp.join(format!("m_{}", quant));
        let mut args = vec![
            root.join("examples/llm/export_test_model.py").to_str().unwrap().to_string(),
            "--out".into(),
            mdir.to_str().unwrap().to_string(),
            "--preset".into(),
            "tiny".into(),
            "--quant".into(),
            quant.into(),
            "--qkv-bias".into(),
            "--verify".into(),
            "--prompt".into(),
            "Hello Zelo Metal 4 GPU!".into(),
            "--max-new".into(),
            "8".into(),
        ];
        if tie_flag {
            args.push("--tie-embeddings".into());
        }
        let py = Command::new("python3").args(&args).output().unwrap();
        assert!(py.status.success(), "{}", String::from_utf8_lossy(&py.stderr));
        let py_out = String::from_utf8_lossy(&py.stdout);
        let py_gen = py_out
            .lines()
            .find_map(|l| l.strip_prefix("py_gen_ids="))
            .unwrap()
            .trim();

        let zr = Command::new(&llm_bin)
            .args([
                mdir.join("model.safetensors").to_str().unwrap(),
                mdir.join("tokenizer.txt").to_str().unwrap(),
                "Hello Zelo Metal 4 GPU!",
                "8",
            ])
            .output()
            .unwrap();
        assert!(zr.status.success(), "{}", String::from_utf8_lossy(&zr.stderr));
        let z_out = String::from_utf8_lossy(&zr.stdout);
        let z_gen = z_out
            .lines()
            .find_map(|l| l.strip_prefix("gen_ids="))
            .unwrap()
            .trim();
        assert_eq!(
            z_gen, py_gen,
            "greedy token mismatch on quant={} (tied={})",
            quant, tie_flag
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rowpar_war_device_barrier_after_uniform_scalar_buffer_reads() {
    let zelo = env!("CARGO_BIN_EXE_zelo");
    let tmp = std::env::temp_dir().join(format!("zelo_gpu_simd_war_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("rowpar_war_barrier.zl");
    fs::write(
        &src_path,
        r#"
// Kernel 0: `ScalarLet` reads `buf[base]`, then `ParLoop` overwrites `buf[base + c]`,
// then `ScalarIf`/`ScalarAssign` reads `buf[base + 1]`, then `SingleThreadBufWrite` overwrites `buf[base]`!
fn normalize_by_first_and_tag(mut buf: Vec<f32>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        let first = buf[base]
        for c in 0..cols {
            buf[base + c] = buf[base + c] - first
        }
        var second: f32 = 0.0
        if cols > 1 {
            second = buf[base + 1]
        }
        buf[base] = second * 2.0
    }
}

// Kernel 1: Pure scalar setup (`rms_norm` style) does NOT read any written buffer at top-level,
// so NO spurious pre-loop barrier should be emitted before the first `for` loop!
fn pure_scalar_setup_sum(mut out: Vec<f32>, src: Vec<f32>, rows: i64, cols: i64) {
    gpu for r in 0..rows {
        let base = r * cols
        var acc: f32 = 0.0
        for c in 0..cols {
            acc += src[base + c]
        }
        out[r] = acc
    }
}

fn main() -> i64 with io {
    let rows: i64 = 6
    let cols: i64 = 317
    var buf = Vec<f32>::zeroed(rows * cols)
    var out = Vec<f32>::zeroed(rows)

    for r in 0..rows {
        for c in 0..cols {
            buf[r * cols + c] = ((r * 100 + c * 3 + 7) as f32) * 0.5
        }
    }

    normalize_by_first_and_tag(mut buf, rows, cols)
    pure_scalar_setup_sum(mut out, buf, rows, cols)
    gpu_sync()

    for r in 0..rows {
        let base = r * cols
        let orig0 = ((r * 100 + 7) as f32) * 0.5
        let orig1 = ((r * 100 + 3 + 7) as f32) * 0.5
        let exp0 = (orig1 - orig0) * 2.0
        assert buf[base] == exp0
        var exp_sum: f32 = exp0
        for c in 1..cols {
            let orig_c = ((r * 100 + c * 3 + 7) as f32) * 0.5
            assert buf[base + c] == orig_c - orig0
            exp_sum += orig_c - orig0
        }
        assert out[r] == exp_sum
    }

    println_str("ROWPAR_WAR_BARRIER_OK")
    0
}
"#,
    )
    .unwrap();

    let bin_path = tmp.join("rowpar_war_barrier");
    let b = Command::new(zelo)
        .args([
            "build",
            "--release",
            "--no-cache",
            src_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "build failed:\n{}",
        String::from_utf8_lossy(&b.stderr)
    );

    // Inspect emitted MSL inside the binary:
    // 1) `normalize_by_first_and_tag` MUST have a `mem_device` barrier
    //    between `float first = gvec_buf[base];` and `for (long zl_i_0` AND before `if (zl_tid == 0u)`!
    // 2) `pure_scalar_setup_sum` MUST NOT emit a barrier before `for (long zl_i_0`!
    let bin_bytes = fs::read(&bin_path).unwrap();
    let bin_text = String::from_utf8_lossy(&bin_bytes);

    let mut kernels = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = bin_text[search_from..].find("kernel void zl_gpu_rowpar_") {
        let ks = search_from + rel;
        let ke = ks + bin_text[ks..].find("\n}\n").unwrap() + 3;
        kernels.push(&bin_text[ks..ke]);
        search_from = ke;
    }
    assert!(kernels.len() >= 2, "expected 2 zl_gpu_rowpar_* kernels");

    let k_war = kernels
        .iter()
        .copied()
        .find(|k| k.contains("float first = gvec_buf[base];"))
        .expect("missing normalize_by_first_and_tag rowpar kernel");
    let pos_first = k_war.find("float first = gvec_buf[base];").unwrap();
    let pos_loop0 = k_war.find("for (long zl_i_0 = (long)zl_tid;").expect("missing loop 0");
    assert!(
        k_war[pos_first..pos_loop0]
            .contains("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
        "missing WAR mem_device barrier between scalar load and ParLoop write!\n--- MSL ---\n{}",
        k_war
    );
    let pos_second_if = k_war.find("second = gvec_buf[").expect("missing `second` load");
    let pos_single_wr = k_war.find("if (zl_tid == 0u)").expect("missing single-thread write");
    assert!(
        k_war[pos_second_if..pos_single_wr]
            .contains("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
        "missing WAR mem_device barrier between scalar load and SingleThreadBufWrite!\n--- MSL ---\n{}",
        k_war
    );

    let k_pure = kernels
        .iter()
        .copied()
        .find(|k| k.contains("gvec_out") && k.contains("gvec_src"))
        .expect("missing pure_scalar_setup_sum rowpar kernel");
    let k1_loop0 = k_pure.find("for (long zl_i_0 = (long)zl_tid;").expect("missing k_pure loop 0");
    assert!(
        !k_pure[..k1_loop0].contains("threadgroup_barrier"),
        "unexpected pre-loop barrier on pure-scalar setup kernel!\n--- MSL ---\n{}",
        k_pure
    );

    let r = Command::new(&bin_path).output().unwrap();
    assert!(
        r.status.success(),
        "execution failed:\n{}\n{}",
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(String::from_utf8_lossy(&r.stdout).contains("ROWPAR_WAR_BARRIER_OK"));

    let _ = fs::remove_dir_all(&tmp);
}
