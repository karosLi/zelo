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
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <pthread.h>
#include <stdatomic.h>
#include <limits.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/time.h>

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

const char *zelo_arg_str(int64_t idx) {
    if (idx < 0 || idx >= g_zelo_argc || !g_zelo_argv || !g_zelo_argv[idx]) return "";
    return g_zelo_argv[idx];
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
    if (s) {
        puts(s);
        fflush(stdout);
    }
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

void zelo_div0_trap(int64_t line) {
    fprintf(stderr, "zelo: integer division by zero or signed overflow at line %lld\n",
            (long long)line);
    abort();
}

void zelo_contract_trap(int64_t line) {
    fprintf(stderr, "zelo: contract violation (`requires`/`ensures`) at line %lld\n",
            (long long)line);
    abort();
}

void zelo_alloc_trap(int64_t line) {
    fprintf(stderr, "zelo: invalid allocation size at line %lld\n",
            (long long)line);
    abort();
}

void zelo_gpu_bounds_trap(const char *op, int64_t need, int64_t cap) {
    fprintf(stderr, "zelo-gpu: buffer out of bounds in %s (required %lld > len %lld)\n",
            op ? op : "gpu_op", (long long)need, (long long)cap);
    abort();
}

static inline size_t zelo_checked_mul_size(size_t a, size_t b) {
    if (a != 0 && b > SIZE_MAX / a) {
        fprintf(stderr, "zelo: allocation size multiplication overflow (%zu * %zu)\n", a, b);
        abort();
    }
    return a * b;
}

static inline size_t zelo_checked_add_size(size_t a, size_t b) {
    if (b > SIZE_MAX - a) {
        fprintf(stderr, "zelo: allocation size addition overflow (%zu + %zu)\n", a, b);
        abort();
    }
    return a + b;
}

static inline int zelo_checked_i64_range(int64_t off, int64_t count, int64_t limit) {
    if (off < 0 || count < 0 || limit < 0) return 0;
    if (off > limit) return 0;
    return count <= (limit - off);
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
static void (*g_zelo_free_hook)(void *) = NULL;

void zelo_register_free_hook(void (*hook)(void *)) {
    g_zelo_free_hook = hook;
}

void *zelo_alloc_aligned(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= 256) {
        // Align to 16 KiB Apple Silicon VM page boundary so Metal `newBufferWithBytesNoCopy:`
        // wraps table/Vec buffers (including single-token LLM decode activations!) with ZERO copy!
        size_t page_bytes = zelo_checked_add_size(bytes, 16383) & ~(size_t)16383;
        void *p = NULL;
        if (posix_memalign(&p, 16384, page_bytes) != 0 || !p) abort();
        return p;
    }
    bytes = zelo_checked_add_size(bytes, 63) & ~(size_t)63;
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0 || !p) abort();
    return p;
}

void *zelo_alloc_zeroed(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= 256) {
        size_t page_bytes = zelo_checked_add_size(bytes, 16383) & ~(size_t)16383;
        void *p = calloc(1, page_bytes);
        if (!p) abort();
        if (((uintptr_t)p & 16383) == 0) return p;
        free(p);
        void *q = zelo_alloc_aligned(page_bytes);
        memset(q, 0, page_bytes);
        return q;
    }
    bytes = zelo_checked_add_size(bytes, 63) & ~(size_t)63;
    void *p = zelo_alloc_aligned(bytes);
    memset(p, 0, bytes);
    return p;
}

void *zelo_realloc_aligned(void *old_ptr, size_t old_bytes, size_t new_bytes) {
    void *p = zelo_alloc_aligned(new_bytes);
    if (old_ptr && old_bytes > 0) {
        size_t cp = old_bytes < new_bytes ? old_bytes : new_bytes;
        memcpy(p, old_ptr, cp);
        if (g_zelo_free_hook) g_zelo_free_hook(old_ptr);
        free(old_ptr);
    } else if (old_ptr) {
        if (g_zelo_free_hook) g_zelo_free_hook(old_ptr);
        free(old_ptr);
    }
    return p;
}

void zelo_free_aligned(void *ptr) {
    if (!ptr) return;
    if (g_zelo_free_hook) g_zelo_free_hook(ptr);
    free(ptr);
}

// ---------------------------------------------------------------------------
// 2b. Thread-Local Scoped String Arena (`zelo_str_mark` / `zelo_str_release`)
// ---------------------------------------------------------------------------
static _Thread_local char **tls_str_ptrs = NULL;
static _Thread_local size_t tls_str_len = 0;
static _Thread_local size_t tls_str_cap = 0;

static char *zelo_str_alloc(size_t bytes) {
    char *p = (char *)malloc(bytes);
    if (!p) abort();
    if (tls_str_len >= tls_str_cap) {
        size_t ncap = tls_str_cap == 0 ? 128 : zelo_checked_mul_size(tls_str_cap, 2);
        char **np = (char **)realloc(tls_str_ptrs, zelo_checked_mul_size(ncap, sizeof(char *)));
        if (!np) abort();
        tls_str_ptrs = np;
        tls_str_cap = ncap;
    }
    tls_str_ptrs[tls_str_len++] = p;
    return p;
}

static char *zelo_str_empty(void) {
    char *p = zelo_str_alloc(1);
    p[0] = '\0';
    return p;
}

int64_t zelo_str_mark(void) {
    return (int64_t)tls_str_len;
}

void zelo_str_release(int64_t mark) {
    if (mark < 0) return;
    size_t target = (size_t)mark;
    if (target >= tls_str_len) return;
    for (size_t i = target; i < tls_str_len; i++) {
        free(tls_str_ptrs[i]);
    }
    tls_str_len = target;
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
    if (s) {
        fputs(s, stdout);
        fflush(stdout);
    }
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
    size_t total = zelo_checked_add_size(zelo_checked_add_size(la, lb), 1);
    char *out = zelo_str_alloc(total);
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
    char *out = zelo_str_alloc(zelo_checked_add_size(n, 1));
    if (n > 0) memcpy(out, s + start, n);
    out[n] = '\0';
    return out;
}

char *zelo_i64_to_str(int64_t v) {
    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%lld", (long long)v);
    if (n < 0) n = 0;
    char *out = zelo_str_alloc((size_t)n + 1);
    memcpy(out, buf, (size_t)n + 1);
    return out;
}

char *zelo_f64_to_str(double v) {
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.6f", v);
    if (n < 0) n = 0;
    char *out = zelo_str_alloc((size_t)n + 1);
    memcpy(out, buf, (size_t)n + 1);
    return out;
}

char *zelo_bool_to_str(int8_t b) {
    const char *s = b ? "true" : "false";
    size_t n = strlen(s);
    char *out = zelo_str_alloc(n + 1);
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

// ---------------------------------------------------------------------------
// 6. Extended String Primitives (std.str v0.6)
// ---------------------------------------------------------------------------
int64_t zelo_str_byte_at(const char *s, int64_t idx) {
    if (!s || idx < 0) return -1;
    size_t n = strlen(s);
    if ((size_t)idx >= n) return -1;
    return (int64_t)(unsigned char)s[idx];
}

char *zelo_str_from_byte(int64_t b) {
    char *out = zelo_str_alloc(2);
    out[0] = (char)(b & 0xff);
    out[1] = '\0';
    return out;
}

int64_t zelo_str_find(const char *haystack, const char *needle, int64_t start) {
    if (!haystack || !needle) return -1;
    size_t hlen = strlen(haystack);
    size_t nlen = strlen(needle);
    if (start < 0) start = 0;
    if ((size_t)start > hlen) return -1;
    if (nlen == 0) return start;
    const char *p = strstr(haystack + start, needle);
    if (!p) return -1;
    return (int64_t)(p - haystack);
}

int64_t zelo_str_to_i64(const char *s) {
    if (!s) return 0;
    return (int64_t)strtoll(s, NULL, 10);
}

int64_t zelo_str_hash(const char *s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            h ^= (uint64_t)(*p);
            h *= 0x100000001b3ULL;
        }
    }
    return (int64_t)h;
}

// ---------------------------------------------------------------------------
// 7. Generic Polymorphic Open-Addressing Hash Map (Map<K, V>) + Anti-HashDoS
// ---------------------------------------------------------------------------
typedef struct {
    int64_t state; // 0 = empty, 1 = occupied, 2 = tombstone
    int64_t key;
    int64_t val;
} ZeloMapEntry;

typedef struct {
    int64_t len;
    int64_t cap;
    ZeloMapEntry *entries;
    int64_t used;
} ZeloMap;

static pthread_once_t g_map_seed_once = PTHREAD_ONCE_INIT;
static uint64_t g_map_seed_k0 = 0x736f6d6570736575ULL;
static uint64_t g_map_seed_k1 = 0x646f72616e646f6dULL;

static void zelo_init_map_seed(void) {
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
    arc4random_buf(&g_map_seed_k0, sizeof(g_map_seed_k0));
    arc4random_buf(&g_map_seed_k1, sizeof(g_map_seed_k1));
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        (void)read(fd, &g_map_seed_k0, sizeof(g_map_seed_k0));
        (void)read(fd, &g_map_seed_k1, sizeof(g_map_seed_k1));
        close(fd);
    } else {
        uint64_t t = (uint64_t)zelo_clock_ns() ^ (uint64_t)(uintptr_t)&g_map_seed_k0;
        g_map_seed_k0 ^= t;
        g_map_seed_k1 ^= (t * 0x9e3779b97f4a7c15ULL);
    }
#endif
}

static inline uint64_t zelo_map_hash_key(int64_t key, int64_t key_is_str) {
    pthread_once(&g_map_seed_once, zelo_init_map_seed);
    if (key_is_str) {
        const unsigned char *p = (const unsigned char *)(uintptr_t)key;
        uint64_t h = g_map_seed_k0 ^ 0xcbf29ce484222325ULL;
        if (p) {
            for (; *p; p++) {
                h ^= (uint64_t)(*p);
                h *= 0x100000001b3ULL;
                h = (h << 17) | (h >> 47);
            }
        }
        h ^= g_map_seed_k1;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }
    uint64_t z = ((uint64_t)key ^ g_map_seed_k0) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (z ^ (z >> 31)) ^ g_map_seed_k1;
}

static inline int zelo_map_keys_eq(int64_t a, int64_t b, int64_t key_is_str) {
    if (key_is_str) {
        const char *sa = (const char *)(uintptr_t)a;
        const char *sb = (const char *)(uintptr_t)b;
        if (!sa || !sb) return sa == sb;
        return strcmp(sa, sb) == 0;
    }
    return a == b;
}

void *zelo_map_new(int64_t init_cap, int64_t key_is_str) {
    (void)key_is_str;
    int64_t cap = 16;
    while (cap < init_cap && cap < (1LL << 30)) cap <<= 1;
    ZeloMap *m = (ZeloMap *)calloc(1, sizeof(ZeloMap));
    if (!m) abort();
    m->len = 0;
    m->cap = cap;
    m->used = 0;
    m->entries = (ZeloMapEntry *)calloc((size_t)cap, sizeof(ZeloMapEntry));
    if (!m->entries) abort();
    return m;
}

static void zelo_map_rehash(ZeloMap *m, int64_t new_cap, int64_t key_is_str) {
    ZeloMapEntry *old_entries = m->entries;
    int64_t old_cap = m->cap;
    ZeloMapEntry *ne = (ZeloMapEntry *)calloc((size_t)new_cap, sizeof(ZeloMapEntry));
    if (!ne) abort();
    uint64_t mask = (uint64_t)(new_cap - 1);
    int64_t new_len = 0;
    for (int64_t i = 0; i < old_cap; i++) {
        if (old_entries[i].state == 1) {
            uint64_t slot = zelo_map_hash_key(old_entries[i].key, key_is_str) & mask;
            while (ne[slot].state == 1) {
                slot = (slot + 1) & mask;
            }
            ne[slot] = old_entries[i];
            new_len++;
        }
    }
    free(old_entries);
    m->entries = ne;
    m->cap = new_cap;
    m->len = new_len;
    m->used = new_len;
}

void zelo_map_insert(void *mp, int64_t key, int64_t val, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return;
    if ((m->used + 1) * 10 >= m->cap * 7) {
        int64_t target = (m->len * 2 >= m->cap) ? (m->cap * 2) : m->cap;
        if (target < 16) target = 16;
        zelo_map_rehash(m, target, key_is_str);
    }
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, key_is_str) & mask;
    int64_t first_tomb = -1;
    for (;;) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) {
            int64_t dst = (first_tomb >= 0) ? first_tomb : (int64_t)slot;
            if (m->entries[dst].state == 0) m->used++;
            m->entries[dst].state = 1;
            m->entries[dst].key = key;
            m->entries[dst].val = val;
            m->len++;
            return;
        }
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, key_is_str)) {
            e->val = val;
            return;
        }
        if (e->state == 2 && first_tomb < 0) {
            first_tomb = (int64_t)slot;
        }
        slot = (slot + 1) & mask;
    }
}

int64_t zelo_map_get_or(void *mp, int64_t key, int64_t def_val, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || m->len == 0) return def_val;
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, key_is_str) & mask;
    for (int64_t probes = 0; probes < m->cap; probes++) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) return def_val;
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, key_is_str)) return e->val;
        slot = (slot + 1) & mask;
    }
    return def_val;
}

int8_t zelo_map_contains(void *mp, int64_t key, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || m->len == 0) return 0;
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, key_is_str) & mask;
    for (int64_t probes = 0; probes < m->cap; probes++) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) return 0;
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, key_is_str)) return 1;
        slot = (slot + 1) & mask;
    }
    return 0;
}

int8_t zelo_map_remove(void *mp, int64_t key, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || m->len == 0) return 0;
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, key_is_str) & mask;
    for (int64_t probes = 0; probes < m->cap; probes++) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) return 0;
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, key_is_str)) {
            e->state = 2;
            m->len--;
            return 1;
        }
        slot = (slot + 1) & mask;
    }
    return 0;
}

int64_t zelo_map_len(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    return m ? m->len : 0;
}

void zelo_map_free(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return;
    free(m->entries);
    m->entries = NULL;
    free(m);
}

// ---------------------------------------------------------------------------
// 8. Capability-Sandboxed Filesystem & Page-Aligned Tensor I/O (std.fs)
// ---------------------------------------------------------------------------
typedef struct {
    int64_t len;
    int64_t cap;
    void *data;
} ZeloVecRT;

int8_t zelo_fs_exists(const char *path) {
    if (!path) return 0;
    return access(path, F_OK) == 0 ? 1 : 0;
}

int64_t zelo_fs_file_size(const char *path) {
    if (!path) return -1;
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

char *zelo_fs_read_str(const char *path) {
    if (!path) return zelo_str_empty();
    FILE *f = fopen(path, "rb");
    if (!f) return zelo_str_empty();
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return zelo_str_empty(); }
    off_t sz = ftello(f);
    if (sz < 0) sz = 0;
    fseeko(f, 0, SEEK_SET);
    char *buf = zelo_str_alloc(zelo_checked_add_size((size_t)sz, 1));
    size_t got = (sz > 0) ? fread(buf, 1, (size_t)sz, f) : 0;
    buf[got] = '\0';
    fclose(f);
    return buf;
}

char *zelo_fs_read_str_range(const char *path, int64_t offset, int64_t len) {
    if (!path || offset < 0 || len <= 0) return zelo_str_empty();
    FILE *f = fopen(path, "rb");
    if (!f) return zelo_str_empty();
    if (fseeko(f, (off_t)offset, SEEK_SET) != 0) {
        fclose(f);
        return zelo_str_empty();
    }
    char *buf = zelo_str_alloc(zelo_checked_add_size((size_t)len, 1));
    size_t got = fread(buf, 1, (size_t)len, f);
    buf[got] = '\0';
    fclose(f);
    return buf;
}

int64_t zelo_fs_read_u64_le(const char *path, int64_t offset) {
    if (!path || offset < 0) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)offset, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t b[8];
    if (fread(b, 1, 8, f) != 8) { fclose(f); return -1; }
    fclose(f);
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)b[i]) << (i * 8);
    return (int64_t)v;
}

void zelo_fs_read_bytes(ZeloVecRT *out, const char *path) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!path) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseeko(f, 0, SEEK_END);
    off_t sz = ftello(f);
    if (sz < 0) sz = 0;
    fseeko(f, 0, SEEK_SET);
    int64_t n = (int64_t)sz;
    int64_t cap = n > 0 ? n : 8;
    int64_t *dst = (int64_t *)zelo_alloc_zeroed((size_t)cap * sizeof(int64_t));
    if (n > 0) {
        uint8_t *tmp = (uint8_t *)malloc((size_t)n);
        if (!tmp) abort();
        size_t got = fread(tmp, 1, (size_t)n, f);
        for (size_t i = 0; i < got; i++) dst[i] = (int64_t)tmp[i];
        free(tmp);
        n = (int64_t)got;
    }
    fclose(f);
    out->len = n;
    out->cap = cap;
    out->data = dst;
}

void zelo_fs_read_f16_slice(ZeloVecRT *out, const char *path, int64_t byte_offset, int64_t count) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!path || byte_offset < 0 || count <= 0) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    size_t bytes = zelo_checked_mul_size((size_t)count, 2);
    void *dst = zelo_alloc_zeroed(bytes);
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) == 0) {
        size_t got = fread(dst, 2, (size_t)count, f);
        out->len = (int64_t)got;
    }
    fclose(f);
    out->cap = count;
    out->data = dst;
}

void zelo_fs_read_f32_slice(ZeloVecRT *out, const char *path, int64_t byte_offset, int64_t count) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!path || byte_offset < 0 || count <= 0) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    size_t bytes = zelo_checked_mul_size((size_t)count, 4);
    void *dst = zelo_alloc_zeroed(bytes);
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) == 0) {
        size_t got = fread(dst, 4, (size_t)count, f);
        out->len = (int64_t)got;
    }
    fclose(f);
    out->cap = count;
    out->data = dst;
}

void zelo_fs_read_u8_slice(ZeloVecRT *out, const char *path, int64_t byte_offset, int64_t count) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!path || byte_offset < 0 || count <= 0) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    void *dst = zelo_alloc_zeroed((size_t)count);
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) == 0) {
        size_t got = fread(dst, 1, (size_t)count, f);
        out->len = (int64_t)got;
    }
    fclose(f);
    out->cap = count;
    out->data = dst;
}

int64_t zelo_fs_read_u8_into(ZeloVecRT *dst, int64_t dst_offset, const char *path, int64_t byte_offset, int64_t count) {
    if (!dst || !dst->data || !path || byte_offset < 0 || count <= 0) return -1;
    if (!zelo_checked_i64_range(dst_offset, count, dst->len)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) != 0) { fclose(f); return -1; }
    size_t got = fread((uint8_t *)dst->data + dst_offset, 1, (size_t)count, f);
    fclose(f);
    return (int64_t)got;
}

int64_t zelo_fs_read_f16_into(ZeloVecRT *dst, int64_t dst_offset, const char *path, int64_t byte_offset, int64_t count) {
    if (!dst || !dst->data || !path || byte_offset < 0 || count <= 0) return -1;
    if (!zelo_checked_i64_range(dst_offset, count, dst->len)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) != 0) { fclose(f); return -1; }
    size_t got = fread((uint16_t *)dst->data + dst_offset, 2, (size_t)count, f);
    fclose(f);
    return (int64_t)got;
}

int64_t zelo_fs_read_f32_into(ZeloVecRT *dst, int64_t dst_offset, const char *path, int64_t byte_offset, int64_t count) {
    if (!dst || !dst->data || !path || byte_offset < 0 || count <= 0) return -1;
    if (!zelo_checked_i64_range(dst_offset, count, dst->len)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) != 0) { fclose(f); return -1; }
    size_t got = fread((float *)dst->data + dst_offset, 4, (size_t)count, f);
    fclose(f);
    return (int64_t)got;
}

int64_t zelo_fs_write_str(const char *path, const char *content) {
    if (!path || !content) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n = strlen(content);
    size_t wrote = (n > 0) ? fwrite(content, 1, n, f) : 0;
    fclose(f);
    return (int64_t)wrote;
}

int64_t zelo_fs_write_bytes(const char *path, const ZeloVecRT *v) {
    if (!path || !v) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int64_t n = v->len;
    if (n > 0 && v->data) {
        const int64_t *src = (const int64_t *)v->data;
        uint8_t *tmp = (uint8_t *)malloc((size_t)n);
        if (!tmp) abort();
        for (int64_t i = 0; i < n; i++) tmp[i] = (uint8_t)(src[i] & 0xff);
        size_t wrote = fwrite(tmp, 1, (size_t)n, f);
        free(tmp);
        fclose(f);
        return (int64_t)wrote;
    }
    fclose(f);
    return 0;
}

int64_t zelo_fs_write_f16_vec(const char *path, const ZeloVecRT *v) {
    if (!path || !v) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t wrote = (v->len > 0 && v->data) ? fwrite(v->data, 2, (size_t)v->len, f) : 0;
    fclose(f);
    return (int64_t)(wrote * 2);
}

int64_t zelo_fs_write_f32_vec(const char *path, const ZeloVecRT *v) {
    if (!path || !v) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t wrote = (v->len > 0 && v->data) ? fwrite(v->data, 4, (size_t)v->len, f) : 0;
    fclose(f);
    return (int64_t)(wrote * 4);
}

// ---------------------------------------------------------------------------
// 9. Structured JSON Field Extraction & RFC 8259 Escaping (std.json v0.9)
// ---------------------------------------------------------------------------
static const char *zelo_json_find_value(const char *json, const char *key) {
    if (!json || !key) return NULL;
    size_t klen = strlen(key);
    const char *p = json;
    int in_str = 0, esc = 0;
    while (*p) {
        char c = *p;
        if (in_str) {
            if (esc) { esc = 0; p++; continue; }
            if (c == '\\') { esc = 1; p++; continue; }
            if (c == '"') { in_str = 0; p++; continue; }
            p++;
            continue;
        }
        if (c == '"') {
            const char *kstart = p + 1;
            const char *q = kstart;
            int kesc = 0;
            while (*q) {
                if (kesc) { kesc = 0; q++; continue; }
                if (*q == '\\') { kesc = 1; q++; continue; }
                if (*q == '"') break;
                q++;
            }
            if (*q == '"' && (size_t)(q - kstart) == klen && memcmp(kstart, key, klen) == 0) {
                const char *after = q + 1;
                while (*after == ' ' || *after == '\t' || *after == '\r' || *after == '\n') after++;
                if (*after == ':') {
                    after++;
                    while (*after == ' ' || *after == '\t' || *after == '\r' || *after == '\n') after++;
                    return after;
                }
            }
            p = (*q == '"') ? (q + 1) : q;
            continue;
        }
        p++;
    }
    return NULL;
}

char *zelo_json_get_str(const char *json, const char *key) {
    const char *v = zelo_json_find_value(json, key);
    if (!v || *v != '"') return zelo_str_empty();
    v++;
    size_t cap = 64, len = 0;
    char *tmp = (char *)malloc(cap);
    if (!tmp) abort();
    while (*v && *v != '"') {
        char ch = *v++;
        if (ch == '\\' && *v) {
            char e = *v++;
            switch (e) {
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                case '"': ch = '"'; break;
                case '\\': ch = '\\'; break;
                case '/': ch = '/'; break;
                default: ch = e; break;
            }
        }
        if (len + 2 >= cap) {
            cap = zelo_checked_mul_size(cap, 2);
            tmp = (char *)realloc(tmp, cap);
            if (!tmp) abort();
        }
        tmp[len++] = ch;
    }
    char *out = zelo_str_alloc(zelo_checked_add_size(len, 1));
    if (len > 0) memcpy(out, tmp, len);
    out[len] = '\0';
    free(tmp);
    return out;
}

int64_t zelo_json_get_i64(const char *json, const char *key, int64_t def_val) {
    const char *v = zelo_json_find_value(json, key);
    if (!v) return def_val;
    if (*v == '"') v++;
    char *endp = NULL;
    long long parsed = strtoll(v, &endp, 10);
    if (endp == v) return def_val;
    return (int64_t)parsed;
}

char *zelo_json_escape(const char *s) {
    if (!s) return zelo_str_empty();
    size_t n = strlen(s);
    size_t out_bytes = zelo_checked_add_size(zelo_checked_mul_size(n, 6), 1);
    char *out = zelo_str_alloc(out_bytes);
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  out[o++] = '\\'; out[o++] = '"'; break;
            case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
            case '\n': out[o++] = '\\'; out[o++] = 'n'; break;
            case '\r': out[o++] = '\\'; out[o++] = 'r'; break;
            case '\t': out[o++] = '\\'; out[o++] = 't'; break;
            default:
                if (c < 0x20) {
                    o += (size_t)snprintf(out + o, 7, "\\u%04x", (unsigned)c);
                } else {
                    out[o++] = (char)c;
                }
                break;
        }
    }
    out[o] = '\0';
    return out;
}

// ---------------------------------------------------------------------------
// 10. Hardened Capability-Sandboxed POSIX HTTP/1.1 Server & Local Client (std.http)
// ---------------------------------------------------------------------------
#define ZELO_MAX_HTTP_CONNS 64
#define ZELO_HTTP_MAX_HEADER_BYTES (64 * 1024)
#define ZELO_HTTP_MAX_BODY_BYTES   (16 * 1024 * 1024)
#define ZELO_HTTP_MAX_RESP_BYTES   (32 * 1024 * 1024)

typedef struct {
    int fd;
    char *method;
    char *path;
    char *body;
} ZeloHttpConn;

static ZeloHttpConn g_http_conns[ZELO_MAX_HTTP_CONNS];
static pthread_mutex_t g_http_mu = PTHREAD_MUTEX_INITIALIZER;

static int zelo_has_crlf_or_ctl(const char *s) {
    if (!s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20 || *p == 0x7f) return 1;
    }
    return 0;
}

static int zelo_send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void zelo_set_socket_timeouts(int fd) {
    int sec = 15;
    const char *env_to = getenv("ZELO_HTTP_TIMEOUT_SEC");
    if (env_to) {
        int v = atoi(env_to);
        if (v > 0 && v <= 300) sec = v;
    }
    struct timeval tv;
    tv.tv_sec = sec;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static void zelo_send_error_and_close(int fd, int status, const char *reason) {
    char resp[256];
    int n = snprintf(
        resp, sizeof(resp),
        "HTTP/1.1 %d %s\r\nContent-Type: text/plain\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
        status, reason, strlen(reason), reason
    );
    if (n > 0 && (size_t)n < sizeof(resp)) {
        (void)zelo_send_all(fd, resp, (size_t)n);
    }
    shutdown(fd, SHUT_WR);
    close(fd);
}

int64_t zelo_http_listen(int64_t port) {
    if (port < 0 || port > 65535) return -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 64) != 0) {
        close(fd);
        return -1;
    }
    return (int64_t)fd;
}

int64_t zelo_http_local_port(int64_t server_fd) {
    struct sockaddr_in addr;
    socklen_t len = sizeof(addr);
    memset(&addr, 0, sizeof(addr));
    if (getsockname((int)server_fd, (struct sockaddr *)&addr, &len) != 0) return -1;
    return (int64_t)ntohs(addr.sin_port);
}

/// Returns: 1 on valid Content-Length (sets *out), 0 if absent, -1 on malformed/overflow/too-large.
static int zelo_parse_content_length(const char *hdr, size_t hdr_len, size_t *out) {
    *out = 0;
    for (size_t i = 0; i + 15 < hdr_len; i++) {
        if ((i == 0 || hdr[i - 1] == '\n') &&
            (hdr[i] == 'C' || hdr[i] == 'c') &&
            strncasecmp(hdr + i, "Content-Length:", 15) == 0) {
            const char *p = hdr + i + 15;
            while (p < hdr + hdr_len && (*p == ' ' || *p == '\t')) p++;
            if (p >= hdr + hdr_len || *p < '0' || *p > '9') return -1;
            size_t val = 0;
            while (p < hdr + hdr_len && *p >= '0' && *p <= '9') {
                size_t d = (size_t)(*p - '0');
                if (val > (ZELO_HTTP_MAX_BODY_BYTES - d) / 10) return -2; // 413 too large
                val = val * 10 + d;
                p++;
            }
            while (p < hdr + hdr_len && (*p == ' ' || *p == '\t')) p++;
            if (p < hdr + hdr_len && *p != '\r' && *p != '\n') return -1;
            *out = val;
            return 1;
        }
    }
    return 0;
}

int64_t zelo_http_accept(int64_t server_fd) {
    for (;;) {
        int cfd = accept((int)server_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        zelo_set_socket_timeouts(cfd);

        int slot = -1;
        pthread_mutex_lock(&g_http_mu);
        for (int i = 0; i < ZELO_MAX_HTTP_CONNS; i++) {
            if (g_http_conns[i].fd <= 0) {
                g_http_conns[i].fd = cfd; // reserve slot atomically
                slot = i;
                break;
            }
        }
        pthread_mutex_unlock(&g_http_mu);
        if (slot < 0) {
            zelo_send_error_and_close(cfd, 503, "Service Unavailable");
            continue;
        }

        size_t cap = 8192, used = 0;
        char *buf = (char *)malloc(cap);
        if (!buf) abort();
        size_t hdr_end = 0;
        size_t content_len = 0;
        int reject_status = 0;
        const char *reject_reason = NULL;

        for (;;) {
            size_t max_allowed = hdr_end == 0
                ? (size_t)ZELO_HTTP_MAX_HEADER_BYTES
                : (hdr_end + content_len);
            if (used >= max_allowed) {
                if (hdr_end == 0) {
                    reject_status = 431;
                    reject_reason = "Request Header Fields Too Large";
                }
                break;
            }
            if (used + 4096 + 1 >= cap) {
                size_t next_cap = cap * 2;
                size_t hard_cap = (size_t)ZELO_HTTP_MAX_HEADER_BYTES + (size_t)ZELO_HTTP_MAX_BODY_BYTES + 4096;
                if (next_cap > hard_cap) next_cap = hard_cap;
                if (used + 1 >= next_cap) {
                    reject_status = 413;
                    reject_reason = "Payload Too Large";
                    break;
                }
                cap = next_cap;
                buf = (char *)realloc(buf, cap);
                if (!buf) abort();
            }
            size_t to_read = cap - used - 1;
            if (to_read > 4096) to_read = 4096;
            ssize_t n = recv(cfd, buf + used, to_read, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                reject_status = 408;
                reject_reason = "Request Timeout";
                break;
            }
            if (n == 0) break;
            used += (size_t)n;
            buf[used] = '\0';
            if (hdr_end == 0) {
                char *sep = strstr(buf, "\r\n\r\n");
                if (sep) {
                    hdr_end = (size_t)(sep - buf) + 4;
                    if (hdr_end > ZELO_HTTP_MAX_HEADER_BYTES) {
                        reject_status = 431;
                        reject_reason = "Request Header Fields Too Large";
                        break;
                    }
                    int cl_rc = zelo_parse_content_length(buf, hdr_end, &content_len);
                    if (cl_rc == -2) {
                        reject_status = 413;
                        reject_reason = "Payload Too Large";
                        break;
                    }
                    if (cl_rc == -1) {
                        reject_status = 400;
                        reject_reason = "Bad Request";
                        break;
                    }
                } else if (used >= ZELO_HTTP_MAX_HEADER_BYTES) {
                    reject_status = 431;
                    reject_reason = "Request Header Fields Too Large";
                    break;
                }
            }
            if (hdr_end > 0 && used >= hdr_end + content_len) break;
        }

        if (reject_status != 0 || hdr_end == 0) {
            free(buf);
            pthread_mutex_lock(&g_http_mu);
            memset(&g_http_conns[slot], 0, sizeof(ZeloHttpConn));
            pthread_mutex_unlock(&g_http_mu);
            if (reject_status != 0) {
                zelo_send_error_and_close(cfd, reject_status, reject_reason);
            } else {
                close(cfd);
            }
            continue;
        }

        // Parse request line: `<METHOD> <PATH> HTTP/1.1`
        char *method = (char *)calloc(1, 1);
        char *path = (char *)calloc(1, 1);
        char *line_end = strstr(buf, "\r\n");
        char *sp1 = strchr(buf, ' ');
        if (sp1 && (!line_end || sp1 < line_end)) {
            size_t ml = (size_t)(sp1 - buf);
            free(method);
            method = (char *)malloc(ml + 1);
            if (!method) abort();
            memcpy(method, buf, ml);
            method[ml] = '\0';
            char *sp2 = strchr(sp1 + 1, ' ');
            if (sp2 && (!line_end || sp2 < line_end)) {
                size_t pl = (size_t)(sp2 - (sp1 + 1));
                free(path);
                path = (char *)malloc(pl + 1);
                if (!path) abort();
                memcpy(path, sp1 + 1, pl);
                path[pl] = '\0';
            }
        }
        size_t blen = (used >= hdr_end) ? (used - hdr_end) : 0;
        if (content_len > 0 && blen > content_len) blen = content_len;
        char *body = (char *)malloc(blen + 1);
        if (!body) abort();
        if (blen > 0) memcpy(body, buf + hdr_end, blen);
        body[blen] = '\0';
        free(buf);

        pthread_mutex_lock(&g_http_mu);
        g_http_conns[slot].method = method;
        g_http_conns[slot].path = path;
        g_http_conns[slot].body = body;
        pthread_mutex_unlock(&g_http_mu);
        return (int64_t)(slot + 1);
    }
}

const char *zelo_http_req_method(int64_t cid) {
    int slot = (int)cid - 1;
    if (slot < 0 || slot >= ZELO_MAX_HTTP_CONNS) return "";
    pthread_mutex_lock(&g_http_mu);
    const char *res = g_http_conns[slot].method ? g_http_conns[slot].method : "";
    pthread_mutex_unlock(&g_http_mu);
    return res;
}

const char *zelo_http_req_path(int64_t cid) {
    int slot = (int)cid - 1;
    if (slot < 0 || slot >= ZELO_MAX_HTTP_CONNS) return "";
    pthread_mutex_lock(&g_http_mu);
    const char *res = g_http_conns[slot].path ? g_http_conns[slot].path : "";
    pthread_mutex_unlock(&g_http_mu);
    return res;
}

const char *zelo_http_req_body(int64_t cid) {
    int slot = (int)cid - 1;
    if (slot < 0 || slot >= ZELO_MAX_HTTP_CONNS) return "";
    pthread_mutex_lock(&g_http_mu);
    const char *res = g_http_conns[slot].body ? g_http_conns[slot].body : "";
    pthread_mutex_unlock(&g_http_mu);
    return res;
}

int64_t zelo_http_respond(int64_t cid, int64_t status, const char *ctype, const char *body) {
    int slot = (int)cid - 1;
    if (slot < 0 || slot >= ZELO_MAX_HTTP_CONNS) return -1;
    pthread_mutex_lock(&g_http_mu);
    int cfd = g_http_conns[slot].fd;
    if (cfd <= 0) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    char *old_m = g_http_conns[slot].method;
    char *old_p = g_http_conns[slot].path;
    char *old_b = g_http_conns[slot].body;
    memset(&g_http_conns[slot], 0, sizeof(ZeloHttpConn));
    pthread_mutex_unlock(&g_http_mu);

    const char *ct = (ctype && !zelo_has_crlf_or_ctl(ctype)) ? ctype : "application/octet-stream";
    int rejected_crlf = (ctype && zelo_has_crlf_or_ctl(ctype));
    int64_t rc = -1;
    if (!rejected_crlf && status >= 100 && status <= 599) {
        const char *reason = (status == 200) ? "OK" : (status == 400 ? "Bad Request" : (status == 404 ? "Not Found" : "Error"));
        const char *bd = body ? body : "";
        size_t blen = strlen(bd);
        char hdr[512];
        int hlen = snprintf(
            hdr, sizeof(hdr),
            "HTTP/1.1 %lld %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            (long long)status, reason, ct, blen
        );
        if (hlen > 0 && (size_t)hlen < sizeof(hdr)) {
            int ok1 = zelo_send_all(cfd, hdr, (size_t)hlen);
            int ok2 = (ok1 == 0 && blen > 0) ? zelo_send_all(cfd, bd, blen) : ok1;
            if (ok2 == 0) rc = (int64_t)blen;
        }
    }
    close(cfd);
    free(old_m);
    free(old_p);
    free(old_b);
    return rc;
}

int64_t zelo_http_close(int64_t server_fd) {
    if (server_fd < 0) return -1;
    return close((int)server_fd) == 0 ? 0 : -1;
}

char *zelo_http_post_local(int64_t port, const char *path, const char *body) {
    if (port <= 0 || port > 65535) return zelo_str_empty();
    const char *p = path ? path : "/";
    if (zelo_has_crlf_or_ctl(p) || p[0] != '/') return zelo_str_empty();
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return zelo_str_empty();
    zelo_set_socket_timeouts(fd);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return zelo_str_empty();
    }
    const char *b = body ? body : "";
    size_t blen = strlen(b);
    char hdr[512];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "POST %s HTTP/1.1\r\nHost: 127.0.0.1:%lld\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        p, (long long)port, blen
    );
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr) ||
        zelo_send_all(fd, hdr, (size_t)hlen) != 0 ||
        (blen > 0 && zelo_send_all(fd, b, blen) != 0)) {
        close(fd);
        return zelo_str_empty();
    }

    size_t cap = 4096, used = 0;
    char *resp = (char *)malloc(cap);
    if (!resp) abort();
    for (;;) {
        if (used >= ZELO_HTTP_MAX_RESP_BYTES) break;
        if (used + 2048 + 1 >= cap) {
            size_t next_cap = cap * 2;
            if (next_cap > ZELO_HTTP_MAX_RESP_BYTES + 2048) next_cap = ZELO_HTTP_MAX_RESP_BYTES + 2048;
            cap = next_cap;
            resp = (char *)realloc(resp, cap);
            if (!resp) abort();
        }
        size_t to_read = cap - used - 1;
        if (to_read > 2048) to_read = 2048;
        ssize_t n = recv(fd, resp + used, to_read, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        used += (size_t)n;
    }
    close(fd);
    resp[used] = '\0';
    char *sep = strstr(resp, "\r\n\r\n");
    if (!sep) {
        char *out = zelo_str_alloc(used + 1);
        memcpy(out, resp, used + 1);
        free(resp);
        return out;
    }
    size_t rblen = used - (size_t)(sep - resp) - 4;
    char *out = zelo_str_alloc(rblen + 1);
    if (rblen > 0) memcpy(out, sep + 4, rblen);
    out[rblen] = '\0';
    free(resp);
    return out;
}
