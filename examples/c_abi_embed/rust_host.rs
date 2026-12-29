// examples/c_abi_embed/rust_host.rs
// Pure `rustc` host binary (zero Cargo dependencies) embedding a Zelo C ABI library
// (`libzelo_embed.dylib`) over 16 KiB VM-page-aligned Apple Silicon Unified Memory.

use std::ffi::c_void;
use std::time::Instant;

#[repr(C)]
struct ZeloSliceF32 {
    len: i64,
    cap: i64,
    data: *mut f32,
}

#[repr(C)]
struct ZeloTableParticles {
    len: i64,
    cap: i64,
    x: *mut f32,
    y: *mut f32,
    vx: *mut f32,
    vy: *mut f32,
}

extern "C" {
    fn zelo_lib_init();
    fn zelo_alloc_unified(bytes: usize) -> *mut c_void;
    fn zelo_free_unified(ptr: *mut c_void);
    fn zelo_gpu_sync();

    fn zl_step_particles_cpu(p: *mut ZeloTableParticles, dt: f32) -> i64;
    fn zl_saxpy_gpu(y: *mut ZeloSliceF32, x: *const ZeloSliceF32, alpha: f32, n: i64) -> i64;
    fn zl_dot_slice_cpu(a: *const ZeloSliceF32, b: *const ZeloSliceF32) -> f32;
}

struct UnifiedF32Buf {
    ptr: *mut f32,
    len: usize,
}

impl UnifiedF32Buf {
    fn alloc(len: usize) -> Self {
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("allocation size overflow");
        let raw = unsafe { zelo_alloc_unified(bytes) } as *mut f32;
        assert!(!raw.is_null(), "zelo_alloc_unified returned null");
        assert_eq!(
            (raw as usize) & 16383usize,
            0usize,
            "zelo_alloc_unified buffer {:p} is not 16 KiB VM-page-aligned",
            raw
        );
        Self { ptr: raw, len }
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for UnifiedF32Buf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { zelo_free_unified(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

fn main() {
    let n_usize: usize = 8192; // 32 KiB per f32 buffer = 2 Apple Silicon 16 KiB VM pages
    let n: i64 = n_usize as i64;
    let dt: f32 = 0.25;
    let alpha: f32 = 2.5;

    unsafe { zelo_lib_init() };

    let mut px = UnifiedF32Buf::alloc(n_usize);
    let mut py = UnifiedF32Buf::alloc(n_usize);
    let mut pvx = UnifiedF32Buf::alloc(n_usize);
    let mut pvy = UnifiedF32Buf::alloc(n_usize);
    let mut sx = UnifiedF32Buf::alloc(n_usize);
    let mut sy = UnifiedF32Buf::alloc(n_usize);

    // Populate with exact dyadic IEEE-754 f32 values matching `host.c`.
    for i in 0..n_usize {
        px.as_mut_slice()[i] = ((i & 63) as f32) * 0.25;
        py.as_mut_slice()[i] = ((i & 31) as f32) * 0.5;
        pvx.as_mut_slice()[i] = (((i & 15) as i32 - 8) as f32) * 0.5;
        pvy.as_mut_slice()[i] = (((i % 13) as i32 - 6) as f32) * 0.25;

        sx.as_mut_slice()[i] = (((i % 7) as i32 - 3) as f32) * 0.5;
        sy.as_mut_slice()[i] = (((i % 5) as i32 - 2) as f32) * 0.25;
    }

    let orig_px = px.ptr;
    let orig_py = py.ptr;
    let orig_pvx = pvx.ptr;
    let orig_pvy = pvy.ptr;
    let orig_sx = sx.ptr;
    let orig_sy = sy.ptr;

    let mut particles = ZeloTableParticles {
        len: n,
        cap: n,
        x: px.ptr,
        y: py.ptr,
        vx: pvx.ptr,
        vy: pvy.ptr,
    };

    let slice_x = ZeloSliceF32 {
        len: n,
        cap: n,
        data: sx.ptr,
    };
    let mut slice_y = ZeloSliceF32 {
        len: n,
        cap: n,
        data: sy.ptr,
    };

    let t0 = Instant::now();
    let stepped = unsafe { zl_step_particles_cpu(&mut particles as *mut ZeloTableParticles, dt) };
    let t1 = Instant::now();
    let gpu_n = unsafe {
        zl_saxpy_gpu(
            &mut slice_y as *mut ZeloSliceF32,
            &slice_x as *const ZeloSliceF32,
            alpha,
            n,
        )
    };
    unsafe { zelo_gpu_sync() };
    let t2 = Instant::now();
    let dot_got = unsafe {
        zl_dot_slice_cpu(
            &slice_x as *const ZeloSliceF32,
            &slice_y as *const ZeloSliceF32,
        )
    };
    let t3 = Instant::now();

    assert_eq!(stepped, n, "zl_step_particles_cpu returned wrong count");
    assert_eq!(gpu_n, n, "zl_saxpy_gpu returned wrong count");

    // Verify strict zero-copy pointer invariance across CPU and Metal 4 GPU calls.
    assert_eq!(particles.x, orig_px, "particles.x pointer changed");
    assert_eq!(particles.y, orig_py, "particles.y pointer changed");
    assert_eq!(particles.vx, orig_pvx, "particles.vx pointer changed");
    assert_eq!(particles.vy, orig_pvy, "particles.vy pointer changed");
    assert_eq!(particles.len, n, "particles.len changed");
    assert_eq!(particles.cap, n, "particles.cap changed");
    assert_eq!(slice_x.data, orig_sx, "slice_x.data pointer changed");
    assert_eq!(slice_y.data, orig_sy, "slice_y.data pointer changed");
    assert_eq!(slice_x.len, n, "slice_x.len changed");
    assert_eq!(slice_y.len, n, "slice_y.len changed");

    // Verify exact floating-point results against Rust reference computation.
    let mut max_err: f32 = 0.0;
    let mut dot_ref: f32 = 0.0;
    let got_x = px.as_slice();
    let got_y = py.as_slice();
    let got_sy = sy.as_slice();

    for i in 0..n_usize {
        let init_x = ((i & 63) as f32) * 0.25;
        let init_y = ((i & 31) as f32) * 0.5;
        let init_vx = (((i & 15) as i32 - 8) as f32) * 0.5;
        let init_vy = (((i % 13) as i32 - 6) as f32) * 0.25;
        let exp_x = init_x + init_vx * dt;
        let exp_y = init_y + init_vy * dt;

        max_err = max_err.max((got_x[i] - exp_x).abs());
        max_err = max_err.max((got_y[i] - exp_y).abs());

        let init_sx = (((i % 7) as i32 - 3) as f32) * 0.5;
        let init_sy = (((i % 5) as i32 - 2) as f32) * 0.25;
        let exp_sy = alpha * init_sx + init_sy;
        max_err = max_err.max((got_sy[i] - exp_sy).abs());

        dot_ref += init_sx * exp_sy;
    }

    let dot_err = (dot_got - dot_ref).abs();
    max_err = max_err.max(dot_err);

    assert!(
        dot_got.is_finite() && max_err <= 1e-4,
        "numerical mismatch: dot_got={} dot_ref={} max_err={}",
        dot_got,
        dot_ref,
        max_err
    );

    let cpu_us = (t1 - t0).as_nanos() as f64 / 1000.0;
    let gpu_us = (t2 - t1).as_nanos() as f64 / 1000.0;
    let dot_us = (t3 - t2).as_nanos() as f64 / 1000.0;
    let total_us = (t3 - t0).as_nanos() as f64 / 1000.0;

    println!(
        "RUST_HOST_OK n={} stepped={} gpu_n={} dot={:.6} max_err={:.6e} zero_copy=1 aligned_16k=1 cpu_us={:.2} gpu_us={:.2} dot_us={:.2} total_us={:.2}",
        n, stepped, gpu_n, dot_got, max_err, cpu_us, gpu_us, dot_us, total_us
    );
}
