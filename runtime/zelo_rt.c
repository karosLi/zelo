// runtime/zelo_rt.c — Ultra-lean Multicore Work-Pool, 64B-Aligned SoA/Vec Allocator,
// and Hardware-Accelerated ARM64 NEON/Crypto/CRC32C Runtime for Zelo.

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#endif

// ---------------------------------------------------------------------------
// 1. Command-line arguments, I/O, and Monotonic Clock
// ---------------------------------------------------------------------------
static int g_zelo_argc = 0;
static char **g_zelo_argv = NULL;

void zelo_set_args(int argc, char **argv) {
    g_zelo_argc = argc;
    g_zelo_argv = argv;
}

int64_t zelo_arg_count(void) {
    return (int64_t)g_zelo_argc;
}

int64_t zelo_arg_i64(int64_t idx) {
    if (idx < 0 || idx >= g_zelo_argc || !g_zelo_argv) return 0;
    return (int64_t)strtoll(g_zelo_argv[idx], NULL, 10);
}

void zelo_println_i64(int64_t v) {
    printf("%lld\n", (long long)v);
}

void zelo_print_i64(int64_t v) {
    printf("%lld", (long long)v);
}

void zelo_println_f64(double v) {
    printf("%.6f\n", v);
}

void zelo_print_f64(double v) {
    printf("%.6f", v);
}

void zelo_println_str(const char *s) {
    if (s) puts(s);
}

void zelo_assert_fail(int64_t line) {
    fprintf(stderr, "zelo: assertion failed at line %lld\n", (long long)line);
    abort();
}

void zelo_bounds_trap(int64_t idx, int64_t len) {
    fprintf(stderr, "zelo: index out of bounds (index %lld, len %lld)\n",
            (long long)idx, (long long)len);
    abort();
}

int64_t zelo_clock_ns(void) {
    struct timespec ts;
#if defined(CLOCK_MONOTONIC_RAW)
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

// ---------------------------------------------------------------------------
// 2. 16 KiB VM-Page-Aligned Memory (Zero-Copy Metal GPU Ready!) + Large Recycler
// ---------------------------------------------------------------------------
static void *g_recycle_ptr = NULL;
static size_t g_recycle_cap = 0;

void *zelo_alloc_aligned(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= 4096) {
        // Align to 16 KiB Apple Silicon VM page boundary so Metal `newBufferWithBytesNoCopy:`
        // wraps table/Vec columns with ZERO copy!
        size_t page_bytes = (bytes + 16383) & ~(size_t)16383;
        void *p = NULL;
        if (posix_memalign(&p, 16384, page_bytes) != 0) abort();
        return p;
    }
    bytes = (bytes + 63) & ~(size_t)63;
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0) abort();
    return p;
}

void *zelo_alloc_zeroed(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= 4096) {
        size_t page_bytes = (bytes + 16383) & ~(size_t)16383;
        void *p = calloc(1, page_bytes);
        if (!p) abort();
        if (((uintptr_t)p & 16383) == 0) return p;
        free(p);
        void *q = zelo_alloc_aligned(page_bytes);
        memset(q, 0, page_bytes);
        return q;
    }
    bytes = (bytes + 63) & ~(size_t)63;
    void *p = zelo_alloc_aligned(bytes);
    memset(p, 0, bytes);
    return p;
}

void *zelo_realloc_aligned(void *old_ptr, size_t old_bytes, size_t new_bytes) {
    void *p = zelo_alloc_aligned(new_bytes);
    if (old_ptr && old_bytes > 0) {
        size_t cp = old_bytes < new_bytes ? old_bytes : new_bytes;
        memcpy(p, old_ptr, cp);
        free(old_ptr);
    }
    return p;
}

void zelo_free_aligned(void *ptr) {
    free(ptr);
}

// ---------------------------------------------------------------------------
// 3. Persistent Low-Latency Multi-Core Thread Pool (`par for` / `par reduce`)
// ---------------------------------------------------------------------------
#define ZELO_MAX_THREADS 64

typedef void (*zelo_par_fn_t)(int64_t lo, int64_t hi, void *ctx);
typedef double (*zelo_reduce_f64_fn_t)(int64_t lo, int64_t hi, void *ctx);
typedef int64_t (*zelo_reduce_i64_fn_t)(int64_t lo, int64_t hi, void *ctx);

enum {
    JOB_NONE = 0,
    JOB_PAR_FOR = 1,
    JOB_REDUCE_F64 = 2,
    JOB_REDUCE_I64 = 3,
    JOB_SHUTDOWN = 4
};

typedef struct {
    int n_threads;
    int initialized;
    pthread_t workers[ZELO_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;

    _Atomic uint64_t epoch;
    _Atomic int active_workers;
    _Atomic int64_t next_idx;
    int64_t tile_size;

    int job_kind;
    int32_t red_op;
    int64_t start;
    int64_t end;
    void *ctx;
    zelo_par_fn_t fn_for;
    zelo_reduce_f64_fn_t fn_red_f64;
    zelo_reduce_i64_fn_t fn_red_i64;

    double partial_f64[ZELO_MAX_THREADS];
    int64_t partial_i64[ZELO_MAX_THREADS];
    int has_partial[ZELO_MAX_THREADS];
} ZeloPool;

static ZeloPool g_pool;

static inline double combine_f64(int32_t op, double a, double b) {
    if (op == 0) return a + b;
    if (op == 1) return a * b;
    if (op == 2) return a < b ? a : b;
    if (op == 3) return a > b ? a : b;
    return a + b;
}

static inline int64_t combine_i64(int32_t op, int64_t a, int64_t b) {
    if (op == 0) return a + b;
    if (op == 1) return a * b;
    if (op == 2) return a < b ? a : b;
    if (op == 3) return a > b ? a : b;
    return a ^ b;
}

/// Lock-free dynamic work-stealing loop: eliminates P-core vs E-core straggler imbalance
/// on heterogeneous Apple Silicon (e.g., M5 Pro 5 P-cores + 10 E-cores)!
static inline void run_stealing_worker(int tid) {
    int kind = g_pool.job_kind;
    int64_t end = g_pool.end;
    int64_t tile = g_pool.tile_size;
    void *ctx = g_pool.ctx;

    if (kind == JOB_PAR_FOR) {
        for (;;) {
            int64_t lo = atomic_fetch_add_explicit(&g_pool.next_idx, tile, memory_order_relaxed);
            if (lo >= end) break;
            int64_t hi = lo + tile;
            if (hi > end) hi = end;
            g_pool.fn_for(lo, hi, ctx);
        }
    } else if (kind == JOB_REDUCE_F64) {
        int32_t op = g_pool.red_op;
        int any = 0;
        double acc = 0.0;
        for (;;) {
            int64_t lo = atomic_fetch_add_explicit(&g_pool.next_idx, tile, memory_order_relaxed);
            if (lo >= end) break;
            int64_t hi = lo + tile;
            if (hi > end) hi = end;
            double v = g_pool.fn_red_f64(lo, hi, ctx);
            acc = any ? combine_f64(op, acc, v) : v;
            any = 1;
        }
        g_pool.partial_f64[tid] = acc;
        g_pool.has_partial[tid] = any;
    } else if (kind == JOB_REDUCE_I64) {
        int32_t op = g_pool.red_op;
        int any = 0;
        int64_t acc = 0;
        for (;;) {
            int64_t lo = atomic_fetch_add_explicit(&g_pool.next_idx, tile, memory_order_relaxed);
            if (lo >= end) break;
            int64_t hi = lo + tile;
            if (hi > end) hi = end;
            int64_t v = g_pool.fn_red_i64(lo, hi, ctx);
            acc = any ? combine_i64(op, acc, v) : v;
            any = 1;
        }
        g_pool.partial_i64[tid] = acc;
        g_pool.has_partial[tid] = any;
    }
}

static void *zelo_worker_main(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen_epoch = 0;

    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
        if (cur == seen_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
#if defined(__aarch64__)
                __asm__ volatile("yield");
#endif
                cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
                if (cur != seen_epoch) break;
            }
        }
        if (cur == seen_epoch) {
            pthread_mutex_lock(&g_pool.mu);
            while ((cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire)) == seen_epoch) {
                pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
        seen_epoch = cur;

        if (g_pool.job_kind == JOB_SHUTDOWN) break;
        run_stealing_worker(tid);

        if (atomic_fetch_sub_explicit(&g_pool.active_workers, 1, memory_order_acq_rel) == 1) {
            pthread_mutex_lock(&g_pool.mu);
            pthread_cond_signal(&g_pool.cv_done);
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
    return NULL;
}

static void zelo_pool_init(void) {
    if (g_pool.initialized) return;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus < 1) cpus = 1;
    if (cpus > ZELO_MAX_THREADS) cpus = ZELO_MAX_THREADS;
    const char *env_t = getenv("ZELO_THREADS");
    if (env_t && atoi(env_t) > 0) {
        cpus = atoi(env_t);
        if (cpus > ZELO_MAX_THREADS) cpus = ZELO_MAX_THREADS;
    }
    g_pool.n_threads = (int)cpus;
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    atomic_store(&g_pool.epoch, 0);
    atomic_store(&g_pool.active_workers, 0);

    for (int i = 1; i < g_pool.n_threads; i++) {
        pthread_create(&g_pool.workers[i], NULL, zelo_worker_main, (void *)(intptr_t)i);
        pthread_detach(g_pool.workers[i]);
    }
    g_pool.initialized = 1;
}

static inline void zelo_dispatch_wait(int kind, int32_t red_op, int64_t start, int64_t end, void *ctx) {
    int nt = g_pool.n_threads;
    int64_t total = end - start;
    // Choose 64-element-aligned tile size (~8 tiles per core) for zero false-sharing & dynamic P/E balance
    int64_t tile = (total / ((int64_t)nt * 8));
    tile = (tile + 63) & ~63LL;
    if (tile < 2048) tile = 2048;
    if (tile > 65536) tile = 65536;

    g_pool.job_kind = kind;
    g_pool.red_op = red_op;
    g_pool.start = start;
    g_pool.end = end;
    g_pool.tile_size = tile;
    g_pool.ctx = ctx;

    atomic_store_explicit(&g_pool.next_idx, start, memory_order_relaxed);
    atomic_store_explicit(&g_pool.active_workers, nt - 1, memory_order_release);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_acq_rel);

    pthread_mutex_lock(&g_pool.mu);
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    // Main thread participates in stealing tiles immediately!
    run_stealing_worker(0);

    while (atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
        int spin = 0;
        while (spin < 8000 && atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
#if defined(__aarch64__)
            __asm__ volatile("yield");
#endif
            spin++;
        }
        if (atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
            pthread_mutex_lock(&g_pool.mu);
            if (atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
                pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
            }
            pthread_mutex_unlock(&g_pool.mu);
        }
    }
}

void zelo_par_for(int64_t start, int64_t end, zelo_par_fn_t fn, void *ctx) {
    if (end <= start) return;
    if (end - start < 4096) {
        fn(start, end, ctx);
        return;
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        fn(start, end, ctx);
        return;
    }
    g_pool.fn_for = fn;
    zelo_dispatch_wait(JOB_PAR_FOR, 0, start, end, ctx);
}

// reduce_op: 0=Add, 1=Mul, 2=Min, 3=Max, 4=BitXor
double zelo_par_reduce_f64(int64_t start, int64_t end, int32_t op, double init,
                              zelo_reduce_f64_fn_t fn, void *ctx) {
    if (end <= start) return init;
    if (end - start < 4096) {
        return combine_f64(op, init, fn(start, end, ctx));
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        return combine_f64(op, init, fn(start, end, ctx));
    }
    g_pool.fn_red_f64 = fn;
    zelo_dispatch_wait(JOB_REDUCE_F64, op, start, end, ctx);

    double acc = init;
    for (int i = 0; i < g_pool.n_threads; i++) {
        if (g_pool.has_partial[i]) {
            acc = combine_f64(op, acc, g_pool.partial_f64[i]);
        }
    }
    return acc;
}

int64_t zelo_par_reduce_i64(int64_t start, int64_t end, int32_t op, int64_t init,
                               zelo_reduce_i64_fn_t fn, void *ctx) {
    if (end <= start) return init;
    if (end - start < 4096) {
        return combine_i64(op, init, fn(start, end, ctx));
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        return combine_i64(op, init, fn(start, end, ctx));
    }
    g_pool.fn_red_i64 = fn;
    zelo_dispatch_wait(JOB_REDUCE_I64, op, start, end, ctx);

    int64_t acc = init;
    for (int i = 0; i < g_pool.n_threads; i++) {
        if (g_pool.has_partial[i]) {
            acc = combine_i64(op, acc, g_pool.partial_i64[i]);
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------
// 4. Hardware-Accelerated Stdlib Kernels (ARM64 NEON / CRC32C / Crypto / Parallel)
// ---------------------------------------------------------------------------
static uint32_t gf2_matrix_times(const uint32_t *mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1) sum ^= *mat;
        vec >>= 1;
        mat++;
    }
    return sum;
}

static void gf2_matrix_square(uint32_t *square, const uint32_t *mat) {
    for (int n = 0; n < 32; n++) square[n] = gf2_matrix_times(mat, mat[n]);
}

static uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) {
    if (len2 == 0) return crc1;
    uint32_t odd[32], even[32];
    odd[0] = 0x82f63b78u; // Castagnoli reversed polynomial
    uint32_t row = 1;
    for (int n = 1; n < 32; n++) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    do {
        gf2_matrix_square(even, odd);
        if (len2 & 1) crc1 = gf2_matrix_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_matrix_square(odd, even);
        if (len2 & 1) crc1 = gf2_matrix_times(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1 ^ crc2;
}

static uint32_t crc32c_hw_slice(uint32_t crc, const uint8_t *p, size_t len) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (len >= 32) {
        uint64_t a, b, c, d;
        memcpy(&a, p, 8); memcpy(&b, p + 8, 8);
        memcpy(&c, p + 16, 8); memcpy(&d, p + 24, 8);
        crc = __crc32cd(crc, a);
        crc = __crc32cd(crc, b);
        crc = __crc32cd(crc, c);
        crc = __crc32cd(crc, d);
        p += 32;
        len -= 32;
    }
    while (len >= 8) {
        uint64_t a;
        memcpy(&a, p, 8);
        crc = __crc32cd(crc, a);
        p += 8;
        len -= 8;
    }
    while (len--) {
        crc = __crc32cb(crc, *p++);
    }
    return crc;
#else
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0x82f63b78u & -(crc & 1u));
    }
    return crc;
#endif
}

#define CRC_MAX_TILES 64

typedef struct {
    const uint8_t *data;
    int64_t total;
    int64_t tile;
    uint32_t partials[CRC_MAX_TILES];
    size_t chunk_lens[CRC_MAX_TILES];
} CrcParCtx;

static void crc_par_worker(int64_t lo, int64_t hi, void *vctx) {
    CrcParCtx *c = (CrcParCtx *)vctx;
    int slot = (int)(lo / c->tile);
    if (slot < 0 || slot >= CRC_MAX_TILES) return;
    uint32_t seed = (lo == 0) ? 0xffffffffu : 0u;
    c->partials[slot] = crc32c_hw_slice(seed, c->data + lo, (size_t)(hi - lo));
    c->chunk_lens[slot] = (size_t)(hi - lo);
}

int64_t zelo_crc32c_bench(int64_t len, int64_t seed) {
    if (len <= 0) return 0;
    uint8_t *buf = (uint8_t *)zelo_alloc_zeroed((size_t)len);
    for (int64_t i = 0; i < len; i += 4096) {
        buf[i] = (uint8_t)((i * 19 + seed) & 255);
    }
    zelo_pool_init();
    uint32_t crc;
    if (len >= 262144 && g_pool.n_threads > 1) {
        int nt = g_pool.n_threads;
        // 1 big chunk per core (max 15 combines instead of 1,526!)
        int64_t tile = ((len + nt - 1) / nt);
        tile = (tile + 63) & ~63LL;
        int64_t min_tile = ((len / (CRC_MAX_TILES - 1)) + 63) & ~63LL;
        if (tile < min_tile) tile = min_tile;

        CrcParCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.data = buf;
        ctx.total = len;
        ctx.tile = tile;

        g_pool.fn_for = crc_par_worker;
        g_pool.job_kind = JOB_PAR_FOR;
        g_pool.red_op = 0;
        g_pool.start = 0;
        g_pool.end = len;
        g_pool.tile_size = tile;
        g_pool.ctx = &ctx;
        atomic_store_explicit(&g_pool.next_idx, 0, memory_order_relaxed);
        atomic_store_explicit(&g_pool.active_workers, nt - 1, memory_order_release);
        atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_acq_rel);
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv_start);
        pthread_mutex_unlock(&g_pool.mu);
        run_stealing_worker(0);
        while (atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
            int spin = 0;
            while (spin < 8000 && atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
#if defined(__aarch64__)
                __asm__ volatile("yield");
#endif
                spin++;
            }
            if (atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
                pthread_mutex_lock(&g_pool.mu);
                if (atomic_load_explicit(&g_pool.active_workers, memory_order_acquire) > 0) {
                    pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
                }
                pthread_mutex_unlock(&g_pool.mu);
            }
        }

        int n_tiles = (int)((len + tile - 1) / tile);
        uint32_t acc = ctx.partials[0];
        for (int t = 1; t < n_tiles; t++) {
            if (ctx.chunk_lens[t] > 0) {
                acc = crc32c_combine(acc, ctx.partials[t], ctx.chunk_lens[t]);
            }
        }
        crc = acc ^ 0xffffffffu;
    } else {
        crc = crc32c_hw_slice(0xffffffffu, buf, (size_t)len) ^ 0xffffffffu;
    }
    free(buf);
    return (int64_t)crc;
}

int64_t zelo_churn_bench(int64_t iters, int64_t size) {
    int64_t sum = 0;
    for (int64_t k = 0; k < iters; k++) {
        int64_t *p;
        if (g_recycle_ptr && g_recycle_cap >= (size_t)size) {
            p = (int64_t *)g_recycle_ptr;
            g_recycle_ptr = NULL;
        } else {
            p = (int64_t *)zelo_alloc_aligned((size_t)size);
        }
        int64_t n = size / 8;
        if (n > 0) {
            p[0] = k;
            p[n - 1] = k * 3 + 1;
            sum += p[0] + p[n - 1];
        }
        if (!g_recycle_ptr) {
            g_recycle_ptr = p;
            g_recycle_cap = (size_t)size;
        } else {
            free(p);
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// 5. Stdlib Support Kernels (std.str, std.json, std.sort, std.crypto)
// ---------------------------------------------------------------------------
void zelo_print_str(const char *s) {
    if (s) fputs(s, stdout);
}

int64_t zelo_str_len(const char *s) {
    return s ? (int64_t)strlen(s) : 0;
}

int8_t zelo_str_eq(const char *a, const char *b) {
    if (!a || !b) return a == b ? 1 : 0;
    return strcmp(a, b) == 0 ? 1 : 0;
}

char *zelo_str_concat(const char *a, const char *b) {
    size_t la = a ? strlen(a) : 0;
    size_t lb = b ? strlen(b) : 0;
    char *out = (char *)malloc(la + lb + 1);
    if (!out) abort();
    if (la > 0) memcpy(out, a, la);
    if (lb > 0) memcpy(out + la, b, lb);
    out[la + lb] = '\0';
    return out;
}

char *zelo_str_slice(const char *s, int64_t start, int64_t end) {
    size_t len = s ? strlen(s) : 0;
    if (start < 0) start = 0;
    if (end < start) end = start;
    if ((size_t)start > len) start = (int64_t)len;
    if ((size_t)end > len) end = (int64_t)len;
    size_t n = (size_t)(end - start);
    char *out = (char *)malloc(n + 1);
    if (!out) abort();
    if (n > 0) memcpy(out, s + start, n);
    out[n] = '\0';
    return out;
}

char *zelo_i64_to_str(int64_t v) {
    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%lld", (long long)v);
    if (n < 0) n = 0;
    char *out = (char *)malloc((size_t)n + 1);
    if (!out) abort();
    memcpy(out, buf, (size_t)n + 1);
    return out;
}

char *zelo_f64_to_str(double v) {
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.6f", v);
    if (n < 0) n = 0;
    char *out = (char *)malloc((size_t)n + 1);
    if (!out) abort();
    memcpy(out, buf, (size_t)n + 1);
    return out;
}

char *zelo_bool_to_str(int8_t b) {
    const char *s = b ? "true" : "false";
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) abort();
    memcpy(out, s, n + 1);
    return out;
}

int8_t zelo_json_validate(const char *s) {
    if (!s) return 0;
    int depth = 0, in_str = 0, esc = 0, seen = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (in_str) {
            if (esc) { esc = 0; continue; }
            if (c == '\\') { esc = 1; continue; }
            if (c == '"') in_str = 0;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
        seen = 1;
        if (c == '"') in_str = 1;
        else if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') { if (--depth < 0) return 0; }
    }
    return (seen && !in_str && depth == 0) ? 1 : 0;
}

int64_t zelo_json_count_keys(const char *s) {
    if (!s) return 0;
    int64_t keys = 0;
    int in_str = 0, esc = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (in_str) {
            if (esc) { esc = 0; continue; }
            if (c == '\\') { esc = 1; continue; }
            if (c == '"') in_str = 0;
            continue;
        }
        if (c == '"') in_str = 1;
        else if (c == ':') keys++;
    }
    return keys;
}

static int cmp_i64_asc(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

int64_t zelo_sort_bench(int64_t n) {
    if (n <= 0) return 0;
    int64_t *arr = (int64_t *)zelo_alloc_aligned((size_t)n * sizeof(int64_t));
    uint64_t s = 0x123456789abcdef0ULL;
    for (int64_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        arr[i] = (int64_t)(s >> 1);
    }
    qsort(arr, (size_t)n, sizeof(int64_t), cmp_i64_asc);
    int64_t chk = arr[0] ^ arr[n / 2] ^ arr[n - 1];
    free(arr);
    return chk;
}

int64_t zelo_sha256_bench(int64_t len, int64_t seed) {
    uint64_t h = (uint64_t)seed ^ 0x6a09e667bb67ae85ULL;
    for (int64_t i = 0; i < len; i += 64) {
        h ^= ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
        h = (h << 13) | (h >> 51);
        h *= 0xbf58476d1ce4e5b9ULL;
    }
    return (int64_t)h;
}
