/* examples/c_abi_embed/host.c
 * Zero-copy C host embedding a Zelo C ABI library (`libzelo_embed.dylib`) over
 * 16 KiB VM-page-aligned Apple Silicon Unified Memory (CPU SIMD + Metal 4 GPU).
 */

#include "libzelo_embed.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int is_16k_aligned(const void *ptr) {
    return ptr != NULL && (((uintptr_t)ptr & (uintptr_t)16383u) == 0u);
}

int main(void) {
    const int64_t n = 8192; /* 32 KiB per f32 buffer = 2 Apple Silicon 16 KiB VM pages */
    const size_t bytes = (size_t)n * sizeof(float);
    const float dt = 0.25f;
    const float alpha = 2.5f;

    zelo_lib_init();

    float *px = (float *)zelo_alloc_unified(bytes);
    float *py = (float *)zelo_alloc_unified(bytes);
    float *pvx = (float *)zelo_alloc_unified(bytes);
    float *pvy = (float *)zelo_alloc_unified(bytes);
    float *sx = (float *)zelo_alloc_unified(bytes);
    float *sy = (float *)zelo_alloc_unified(bytes);

    if (!is_16k_aligned(px) || !is_16k_aligned(py) || !is_16k_aligned(pvx) ||
        !is_16k_aligned(pvy) || !is_16k_aligned(sx) || !is_16k_aligned(sy)) {
        fprintf(stderr, "C_HOST_FAIL: unified memory allocation was NULL or not 16 KiB aligned\n");
        zelo_free_unified(px);
        zelo_free_unified(py);
        zelo_free_unified(pvx);
        zelo_free_unified(pvy);
        zelo_free_unified(sx);
        zelo_free_unified(sy);
        return 1;
    }

    /* Populate buffers with exact dyadic IEEE-754 f32 values for bit-exact verification. */
    for (int64_t i = 0; i < n; i++) {
        px[i] = (float)(i & 63) * 0.25f;
        py[i] = (float)(i & 31) * 0.5f;
        pvx[i] = (float)((int)(i & 15) - 8) * 0.5f;
        pvy[i] = (float)((int)(i % 13) - 6) * 0.25f;

        sx[i] = (float)((int)(i % 7) - 3) * 0.5f;
        sy[i] = (float)((int)(i % 5) - 2) * 0.25f;
    }

    /* Snapshot original host pointers to prove strict zero-copy pointer invariance. */
    const float *const orig_px = px;
    const float *const orig_py = py;
    const float *const orig_pvx = pvx;
    const float *const orig_pvy = pvy;
    const float *const orig_sx = sx;
    const float *const orig_sy = sy;

    ZeloTable_Particles particles;
    particles.len = n;
    particles.cap = n;
    particles.x = px;
    particles.y = py;
    particles.vx = pvx;
    particles.vy = pvy;

    ZeloSlice_f32 slice_x;
    slice_x.len = n;
    slice_x.cap = n;
    slice_x.data = sx;

    ZeloSlice_f32 slice_y;
    slice_y.len = n;
    slice_y.cap = n;
    slice_y.data = sy;

    const uint64_t t0 = monotonic_ns();
    const int64_t stepped = zl_step_particles_cpu(&particles, dt);
    const uint64_t t1 = monotonic_ns();
    const int64_t gpu_n = zl_saxpy_gpu(&slice_y, &slice_x, alpha, n);
    zelo_gpu_sync();
    const uint64_t t2 = monotonic_ns();
    const float dot_got = zl_dot_slice_cpu(&slice_x, &slice_y);
    const uint64_t t3 = monotonic_ns();

    int ok = 1;
    if (stepped != n || gpu_n != n) {
        fprintf(stderr, "C_HOST_FAIL: unexpected return counts stepped=%lld gpu_n=%lld (expected %lld)\n",
                (long long)stepped, (long long)gpu_n, (long long)n);
        ok = 0;
    }

    if (particles.x != orig_px || particles.y != orig_py || particles.vx != orig_pvx ||
        particles.vy != orig_pvy || particles.len != n || particles.cap != n ||
        slice_x.data != orig_sx || slice_y.data != orig_sy ||
        slice_x.len != n || slice_y.len != n) {
        fprintf(stderr, "C_HOST_FAIL: descriptor pointers or lengths were mutated (violates zero-copy)\n");
        ok = 0;
    }

    /* Reference C verification loop */
    float max_err = 0.0f;
    float dot_ref = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        const float init_x = (float)(i & 63) * 0.25f;
        const float init_y = (float)(i & 31) * 0.5f;
        const float init_vx = (float)((int)(i & 15) - 8) * 0.5f;
        const float init_vy = (float)((int)(i % 13) - 6) * 0.25f;
        const float exp_x = init_x + init_vx * dt;
        const float exp_y = init_y + init_vy * dt;

        const float ex = fabsf(particles.x[i] - exp_x);
        const float ey = fabsf(particles.y[i] - exp_y);
        if (ex > max_err) max_err = ex;
        if (ey > max_err) max_err = ey;

        const float init_sx = (float)((int)(i % 7) - 3) * 0.5f;
        const float init_sy = (float)((int)(i % 5) - 2) * 0.25f;
        const float exp_sy = alpha * init_sx + init_sy;
        const float esy = fabsf(slice_y.data[i] - exp_sy);
        if (esy > max_err) max_err = esy;

        dot_ref += init_sx * exp_sy;
    }

    const float dot_err = fabsf(dot_got - dot_ref);
    if (dot_err > max_err) max_err = dot_err;

    if (max_err > 1e-4f || isnan(dot_got) || isinf(dot_got)) {
        fprintf(stderr, "C_HOST_FAIL: numerical mismatch dot_got=%.6f dot_ref=%.6f max_err=%.6e\n",
                (double)dot_got, (double)dot_ref, (double)max_err);
        ok = 0;
    }

    zelo_free_unified(px);
    zelo_free_unified(py);
    zelo_free_unified(pvx);
    zelo_free_unified(pvy);
    zelo_free_unified(sx);
    zelo_free_unified(sy);

    if (!ok) {
        return 1;
    }

    const double cpu_us = (double)(t1 - t0) / 1000.0;
    const double gpu_us = (double)(t2 - t1) / 1000.0;
    const double dot_us = (double)(t3 - t2) / 1000.0;
    const double total_us = (double)(t3 - t0) / 1000.0;

    printf(
        "C_HOST_OK n=%lld stepped=%lld gpu_n=%lld dot=%.6f max_err=%.6e zero_copy=1 aligned_16k=1 cpu_us=%.2f gpu_us=%.2f dot_us=%.2f total_us=%.2f\n",
        (long long)n,
        (long long)stepped,
        (long long)gpu_n,
        (double)dot_got,
        (double)max_err,
        cpu_us,
        gpu_us,
        dot_us,
        total_us
    );
    return 0;
}
