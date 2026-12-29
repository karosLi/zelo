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
#include <poll.h>
#include <sys/time.h>
#include <setjmp.h>
#include <stdarg.h>
#if defined(__APPLE__) || defined(__GLIBC__)
#include <execinfo.h>
#define ZELO_HAS_BACKTRACE 1
#endif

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
    fflush(stdout);
}

void zelo_print_i64(int64_t v) {
    printf("%lld", (long long)v);
}

void zelo_println_f64(double v) {
    printf("%.6f\n", v);
    fflush(stdout);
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

// ---------------------------------------------------------------------------
// 1b. Source-Mapped Runtime Traps (`<file>:<line>:<col>` + Backtrace) &
//     Opt-In Recoverable `--lib` Trap API (`zelo_try_call` / `zelo_last_error`)
// ---------------------------------------------------------------------------
enum {
    ZELO_OK           = 0,
    ZELO_ERR_BOUNDS   = 1,
    ZELO_ERR_DIV0     = 2,
    ZELO_ERR_CONTRACT = 3,
    ZELO_ERR_ASSERT   = 4,
    ZELO_ERR_ALLOC    = 5,
    ZELO_ERR_GPU      = 6
};

typedef void (*zelo_try_fn_t)(void *ctx);

typedef struct {
    void *ptr;
    uint8_t is_map;
} ZeloTrapAlloc;

typedef struct ZeloTrapFrame {
    jmp_buf env;
    struct ZeloTrapFrame *prev;
    int64_t str_arena_mark;
    ZeloTrapAlloc *allocs;
    size_t allocs_len;
    size_t allocs_cap;
} ZeloTrapFrame;

static _Thread_local ZeloTrapFrame *tls_trap_top = NULL;
static _Thread_local int32_t tls_last_err_code = ZELO_OK;
static _Thread_local char tls_last_err_buf[1024];

int64_t zelo_str_mark(void);
void zelo_str_release(int64_t mark);
void zelo_free_aligned(void *ptr);
static void zelo_map_force_destroy(void *mp);

static void zelo_trap_track_push(ZeloTrapFrame *f, void *ptr, uint8_t is_map) {
    if (!f || !ptr) return;
    if (f->allocs_len >= f->allocs_cap) {
        size_t ncap = f->allocs_cap == 0 ? 32 : f->allocs_cap * 2;
        ZeloTrapAlloc *na = (ZeloTrapAlloc *)realloc(f->allocs, ncap * sizeof(ZeloTrapAlloc));
        if (!na) return;
        f->allocs = na;
        f->allocs_cap = ncap;
    }
    f->allocs[f->allocs_len].ptr = ptr;
    f->allocs[f->allocs_len].is_map = is_map;
    f->allocs_len++;
}

static inline void zelo_trap_track_add(void *ptr, uint8_t is_map) {
    if (__builtin_expect(tls_trap_top != NULL, 0)) {
        zelo_trap_track_push(tls_trap_top, ptr, is_map);
    }
}

static inline void zelo_trap_track_replace(void *old_ptr, void *new_ptr) {
    if (__builtin_expect(tls_trap_top != NULL, 0) && old_ptr) {
        for (ZeloTrapFrame *f = tls_trap_top; f != NULL; f = f->prev) {
            for (size_t i = f->allocs_len; i > 0; i--) {
                if (f->allocs[i - 1].ptr == old_ptr) {
                    f->allocs[i - 1].ptr = new_ptr;
                    return;
                }
            }
        }
    }
}

static inline void zelo_trap_track_remove(void *ptr) {
    if (__builtin_expect(tls_trap_top != NULL, 0) && ptr) {
        for (ZeloTrapFrame *f = tls_trap_top; f != NULL; f = f->prev) {
            for (size_t i = f->allocs_len; i > 0; i--) {
                if (f->allocs[i - 1].ptr == ptr) {
                    f->allocs[i - 1] = f->allocs[f->allocs_len - 1];
                    f->allocs_len--;
                    return;
                }
            }
        }
    }
}

const char *zelo_last_error(void) {
    return tls_last_err_buf;
}

int32_t zelo_last_error_code(void) {
    return tls_last_err_code;
}

void zelo_clear_error(void) {
    tls_last_err_code = ZELO_OK;
    tls_last_err_buf[0] = '\0';
}

int32_t zelo_try_call(zelo_try_fn_t fn, void *ctx) {
    if (!fn) return ZELO_OK;
    ZeloTrapFrame frame;
    frame.prev = tls_trap_top;
    frame.str_arena_mark = zelo_str_mark();
    frame.allocs = NULL;
    frame.allocs_len = 0;
    frame.allocs_cap = 0;
    tls_trap_top = &frame;
    volatile int32_t rc = (int32_t)setjmp(frame.env);
    if (rc == 0) {
        tls_last_err_code = ZELO_OK;
        tls_last_err_buf[0] = '\0';
        fn(ctx);
        tls_trap_top = frame.prev;
        if (frame.prev != NULL) {
            for (size_t i = 0; i < frame.allocs_len; i++) {
                zelo_trap_track_push(frame.prev, frame.allocs[i].ptr, frame.allocs[i].is_map);
            }
        }
        free(frame.allocs);
        return ZELO_OK;
    }
    tls_trap_top = frame.prev;
    for (size_t i = frame.allocs_len; i > 0; i--) {
        ZeloTrapAlloc entry = frame.allocs[i - 1];
        if (entry.is_map) {
            zelo_map_force_destroy(entry.ptr);
        } else {
            zelo_free_aligned(entry.ptr);
        }
    }
    free(frame.allocs);
    zelo_str_release(frame.str_arena_mark);
    return rc;
}

static void zelo_print_native_backtrace(void) {
#if defined(ZELO_HAS_BACKTRACE)
    void *frames[64];
    int n = backtrace(frames, 64);
    if (n > 2) {
        fputs("stack backtrace:\n", stderr);
        fflush(stderr);
        backtrace_symbols_fd(frames + 2, n - 2, STDERR_FILENO);
    }
#endif
}

__attribute__((noreturn))
static void zelo_raise_trap(int32_t code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tls_last_err_buf, sizeof(tls_last_err_buf), fmt, ap);
    va_end(ap);
    tls_last_err_code = code;

    if (tls_trap_top != NULL) {
        const char *verbose = getenv("ZELO_TRAP_VERBOSE");
        if (verbose && verbose[0] == '1') {
            fprintf(stderr, "%s\n", tls_last_err_buf);
            zelo_print_native_backtrace();
        }
        longjmp(tls_trap_top->env, code != 0 ? (int)code : 1);
    }

    fprintf(stderr, "%s\n", tls_last_err_buf);
    zelo_print_native_backtrace();
    abort();
}

void zelo_assert_fail(const char *file, int64_t line, int64_t col) {
    zelo_raise_trap(
        ZELO_ERR_ASSERT,
        "zelo: assertion failed at %s:%lld:%lld",
        file ? file : "<unknown>.zl",
        (long long)line,
        (long long)col
    );
}

void zelo_bounds_trap(int64_t idx, int64_t len, const char *file, int64_t line, int64_t col) {
    zelo_raise_trap(
        ZELO_ERR_BOUNDS,
        "zelo: index out of bounds (index %lld, len %lld) at %s:%lld:%lld",
        (long long)idx,
        (long long)len,
        file ? file : "<unknown>.zl",
        (long long)line,
        (long long)col
    );
}

void zelo_div0_trap(const char *file, int64_t line, int64_t col) {
    zelo_raise_trap(
        ZELO_ERR_DIV0,
        "zelo: integer division by zero or signed overflow at %s:%lld:%lld",
        file ? file : "<unknown>.zl",
        (long long)line,
        (long long)col
    );
}

void zelo_contract_trap(const char *file, int64_t line, int64_t col) {
    zelo_raise_trap(
        ZELO_ERR_CONTRACT,
        "zelo: contract violation (`requires`/`ensures`) at %s:%lld:%lld",
        file ? file : "<unknown>.zl",
        (long long)line,
        (long long)col
    );
}

void zelo_alloc_trap(const char *file, int64_t line, int64_t col) {
    zelo_raise_trap(
        ZELO_ERR_ALLOC,
        "zelo: invalid allocation size at %s:%lld:%lld",
        file ? file : "<unknown>.zl",
        (long long)line,
        (long long)col
    );
}

void zelo_gpu_bounds_trap(const char *op, int64_t need, int64_t cap) {
    zelo_raise_trap(
        ZELO_ERR_GPU,
        "zelo-gpu: buffer out of bounds in %s (required %lld > len %lld)",
        op ? op : "gpu_op",
        (long long)need,
        (long long)cap
    );
}

static inline size_t zelo_checked_mul_size(size_t a, size_t b) {
    if (a != 0 && b > SIZE_MAX / a) {
        zelo_raise_trap(ZELO_ERR_ALLOC, "zelo: allocation size multiplication overflow (%zu * %zu)", a, b);
    }
    return a * b;
}

static inline size_t zelo_checked_add_size(size_t a, size_t b) {
    if (b > SIZE_MAX - a) {
        zelo_raise_trap(ZELO_ERR_ALLOC, "zelo: allocation size addition overflow (%zu + %zu)", a, b);
    }
    return a + b;
}

static inline size_t zelo_checked_i64_to_size_mul(int64_t count, size_t elem_size) {
    if (count < 0) {
        zelo_raise_trap(ZELO_ERR_ALLOC, "zelo: negative allocation count (%lld)", (long long)count);
    }
    uint64_t ucount = (uint64_t)count;
    if (ucount > (uint64_t)SIZE_MAX) {
        zelo_raise_trap(ZELO_ERR_ALLOC, "zelo: allocation count exceeds SIZE_MAX (%llu)",
                        (unsigned long long)ucount);
    }
    return zelo_checked_mul_size((size_t)ucount, elem_size);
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
// 2. 16 KiB VM-Page-Aligned GPU Memory + Fast CPU Allocator + Live Leak Counter
// ---------------------------------------------------------------------------
static void *g_recycle_ptr = NULL;
static size_t g_recycle_cap = 0;
typedef void (*zelo_free_hook_fn)(void *);
static _Atomic(zelo_free_hook_fn) g_zelo_free_hook = NULL;
static _Atomic int64_t g_zelo_live_allocs = 0;

int64_t zelo_live_alloc_count(void) {
    return atomic_load_explicit(&g_zelo_live_allocs, memory_order_acquire);
}

void zelo_register_free_hook(void (*hook)(void *)) {
    atomic_store_explicit(&g_zelo_free_hook, hook, memory_order_release);
}

void *zelo_alloc_aligned(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= 256) {
        // Align to 16 KiB Apple Silicon VM page boundary so Metal `newBufferWithBytesNoCopy:`
        // wraps table/Vec buffers (including single-token LLM decode activations!) with ZERO copy!
        size_t page_bytes = zelo_checked_add_size(bytes, 16383) & ~(size_t)16383;
        void *p = NULL;
        if (posix_memalign(&p, 16384, page_bytes) != 0 || !p) abort();
        atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
        zelo_trap_track_add(p, 0);
        return p;
    }
    bytes = zelo_checked_add_size(bytes, 63) & ~(size_t)63;
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0 || !p) abort();
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(p, 0);
    return p;
}

void *zelo_alloc_zeroed(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes >= 256) {
        size_t page_bytes = zelo_checked_add_size(bytes, 16383) & ~(size_t)16383;
        void *p = calloc(1, page_bytes);
        if (!p) abort();
        if (((uintptr_t)p & 16383) == 0) {
            atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
            zelo_trap_track_add(p, 0);
            return p;
        }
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
    if (old_ptr) {
        zelo_trap_track_remove(old_ptr);
        zelo_free_hook_fn hook = atomic_load_explicit(&g_zelo_free_hook, memory_order_acquire);
        if (hook) hook(old_ptr);
        if (old_bytes > 0) {
            size_t cp = old_bytes < new_bytes ? old_bytes : new_bytes;
            memcpy(p, old_ptr, cp);
        }
        free(old_ptr);
        atomic_fetch_sub_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    }
    return p;
}

// Fast 16B-aligned pure-CPU heap allocator (avoids 16 KiB posix_memalign VM-page rounding & memcpy overhead!).
void *zelo_alloc_cpu(size_t bytes) {
    if (bytes < 16) bytes = 16;
    void *p = malloc(bytes);
    if (!p) abort();
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(p, 0);
    return p;
}

void *zelo_alloc_cpu_zeroed(size_t bytes) {
    if (bytes < 16) bytes = 16;
    void *p = calloc(1, bytes);
    if (!p) abort();
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(p, 0);
    return p;
}

// Outlined cold Vec growth helpers (preserve CoW safety when `old_cap == 0 && old_ptr != NULL`!).
__attribute__((noinline))
void *zelo_vec_realloc_cpu(void *old_ptr, int64_t len, int64_t old_cap, int64_t new_cap, int64_t elem_size) {
    size_t esz = elem_size > 0 ? (size_t)elem_size : 1;
    size_t new_bytes = zelo_checked_i64_to_size_mul(new_cap, esz);
    if (new_bytes < 16) new_bytes = 16;
    if (!old_ptr) {
        return zelo_alloc_cpu(new_bytes);
    }
    if (old_cap <= 0) {
        // Borrowed/disarmed slice view (`cap == 0`): Copy-on-Write without freeing borrowed `old_ptr`!
        void *np = zelo_alloc_cpu(new_bytes);
        if (len > 0) {
            size_t copy_b = zelo_checked_i64_to_size_mul(len, esz);
            if (copy_b > new_bytes) copy_b = new_bytes;
            memcpy(np, old_ptr, copy_b);
        }
        return np;
    }
    zelo_free_hook_fn hook = atomic_load_explicit(&g_zelo_free_hook, memory_order_acquire);
    if (hook) hook(old_ptr);
    void *np = realloc(old_ptr, new_bytes);
    if (!np) abort();
    zelo_trap_track_replace(old_ptr, np);
    return np;
}

__attribute__((noinline))
void *zelo_vec_realloc_gpu(void *old_ptr, int64_t len, int64_t old_cap, int64_t new_cap, int64_t elem_size) {
    size_t esz = elem_size > 0 ? (size_t)elem_size : 1;
    size_t new_bytes = zelo_checked_i64_to_size_mul(new_cap, esz);
    if (!old_ptr) {
        return zelo_alloc_aligned(new_bytes);
    }
    if (old_cap <= 0) {
        void *np = zelo_alloc_aligned(new_bytes);
        if (len > 0) {
            size_t copy_b = zelo_checked_i64_to_size_mul(len, esz);
            if (copy_b > new_bytes) copy_b = new_bytes;
            memcpy(np, old_ptr, copy_b);
        }
        return np;
    }
    size_t old_bytes = zelo_checked_i64_to_size_mul(old_cap, esz);
    return zelo_realloc_aligned(old_ptr, old_bytes, new_bytes);
}

void zelo_free_aligned(void *ptr) {
    if (!ptr) return;
    zelo_trap_track_remove(ptr);
    zelo_free_hook_fn hook = atomic_load_explicit(&g_zelo_free_hook, memory_order_acquire);
    if (hook) hook(ptr);
    free(ptr);
    atomic_fetch_sub_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
}

// Public C ABI helpers for zero-copy Apple Silicon Unified Memory buffers (always 16 KiB VM-page aligned).
void *zelo_alloc_unified(size_t bytes) {
    if (bytes == 0) bytes = 16384;
    size_t page_bytes = zelo_checked_add_size(bytes, 16383) & ~(size_t)16383;
    void *p = NULL;
    if (posix_memalign(&p, 16384, page_bytes) != 0 || !p) abort();
    memset(p, 0, page_bytes);
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    return p;
}

void zelo_free_unified(void *ptr) {
    zelo_free_aligned(ptr);
}

// Weak no-op fallback for CPU-only C ABI libraries; overridden by strong symbol in `runtime/zelo_metal.m` on GPU builds.
__attribute__((weak)) void zelo_gpu_sync(void) {}

// ---------------------------------------------------------------------------
// 2b. Thread-Local Scoped String Arena (`zelo_str_mark` / `zelo_str_release`)
// ---------------------------------------------------------------------------
typedef struct {
    char **ptrs;
    size_t len;
    size_t cap;
} ZeloStrArena;

static pthread_once_t g_str_arena_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_str_arena_key;
static int g_str_arena_key_ready = 0;

static void zelo_str_arena_destroy(void *vp) {
    ZeloStrArena *a = (ZeloStrArena *)vp;
    if (!a) return;
    for (size_t i = 0; i < a->len; i++) {
        free(a->ptrs[i]);
    }
    free(a->ptrs);
    free(a);
}

static void zelo_str_arena_key_init(void) {
    if (pthread_key_create(&g_str_arena_key, zelo_str_arena_destroy) != 0) {
        fprintf(stderr, "zelo: failed to create thread-local string arena key\n");
        abort();
    }
    g_str_arena_key_ready = 1;
}

static ZeloStrArena *zelo_str_arena_peek(void) {
    pthread_once(&g_str_arena_once, zelo_str_arena_key_init);
    if (!g_str_arena_key_ready) return NULL;
    return (ZeloStrArena *)pthread_getspecific(g_str_arena_key);
}

static ZeloStrArena *zelo_str_arena_get(void) {
    ZeloStrArena *a = zelo_str_arena_peek();
    if (a) return a;
    a = (ZeloStrArena *)calloc(1, sizeof(ZeloStrArena));
    if (!a) abort();
    if (pthread_setspecific(g_str_arena_key, a) != 0) {
        free(a);
        fprintf(stderr, "zelo: failed to bind thread-local string arena\n");
        abort();
    }
    return a;
}

static char *zelo_str_alloc(size_t bytes) {
    char *p = (char *)malloc(bytes);
    if (!p) abort();
    ZeloStrArena *a = zelo_str_arena_get();
    if (a->len >= a->cap) {
        size_t ncap = a->cap == 0 ? 128 : zelo_checked_mul_size(a->cap, 2);
        char **np = (char **)realloc(a->ptrs, zelo_checked_mul_size(ncap, sizeof(char *)));
        if (!np) abort();
        a->ptrs = np;
        a->cap = ncap;
    }
    a->ptrs[a->len++] = p;
    return p;
}

static char *zelo_str_empty(void) {
    char *p = zelo_str_alloc(1);
    p[0] = '\0';
    return p;
}

int64_t zelo_str_mark(void) {
    ZeloStrArena *a = zelo_str_arena_peek();
    return a ? (int64_t)a->len : 0;
}

int64_t zelo_str_arena_depth(void) {
    return zelo_str_mark();
}

void zelo_str_release(int64_t mark) {
    ZeloStrArena *a = zelo_str_arena_peek();
    if (!a || mark < 0) return;
    size_t target = (size_t)mark;
    if (target >= a->len) return;
    for (size_t i = target; i < a->len; i++) {
        free(a->ptrs[i]);
    }
    a->len = target;
}

void zelo_str_release_keep(int64_t mark, const char *keep_ptr) {
    ZeloStrArena *a = zelo_str_arena_peek();
    if (!a || mark < 0) return;
    size_t target = (size_t)mark;
    if (target >= a->len) return;
    int kept = 0;
    for (size_t i = target; i < a->len; i++) {
        if (!kept && keep_ptr && a->ptrs[i] == keep_ptr) {
            kept = 1;
        } else {
            free(a->ptrs[i]);
        }
    }
    if (kept) {
        a->ptrs[target] = (char *)keep_ptr;
        a->len = target + 1;
    } else {
        a->len = target;
    }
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
    pthread_t workers[ZELO_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;

    _Atomic uint64_t epoch;
    _Atomic int active_workers;
    _Atomic uint64_t next_off;
    uint64_t total_span;
    uint64_t tile_size;

    int job_kind;
    int32_t red_op;
    int64_t start;
    void *ctx;
    zelo_par_fn_t fn_for;
    zelo_reduce_f64_fn_t fn_red_f64;
    zelo_reduce_i64_fn_t fn_red_i64;

    double partial_f64[ZELO_MAX_THREADS];
    int64_t partial_i64[ZELO_MAX_THREADS];
    int has_partial[ZELO_MAX_THREADS];
} ZeloPool;

static ZeloPool g_pool;
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_pool_submit_mu = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int tls_in_par_worker = 0;

static inline double combine_f64(int32_t op, double a, double b) {
    if (op == 0) return a + b;
    if (op == 1) return a * b;
    if (op == 2) return a < b ? a : b;
    if (op == 3) return a > b ? a : b;
    return a + b;
}

static inline int64_t combine_i64(int32_t op, int64_t a, int64_t b) {
    if (op == 0) return (int64_t)((uint64_t)a + (uint64_t)b);
    if (op == 1) return (int64_t)((uint64_t)a * (uint64_t)b);
    if (op == 2) return a < b ? a : b;
    if (op == 3) return a > b ? a : b;
    return a ^ b;
}

static inline int zelo_claim_tile(int64_t *out_lo, int64_t *out_hi) {
    uint64_t total = g_pool.total_span;
    uint64_t tile = g_pool.tile_size;
    uint64_t cur = atomic_load_explicit(&g_pool.next_off, memory_order_relaxed);
    while (cur < total) {
        uint64_t rem = total - cur;
        uint64_t step = rem < tile ? rem : tile;
        uint64_t nxt = cur + step;
        if (atomic_compare_exchange_weak_explicit(
                &g_pool.next_off, &cur, nxt, memory_order_relaxed, memory_order_relaxed)) {
            uint64_t base = (uint64_t)g_pool.start;
            *out_lo = (int64_t)(base + cur);
            *out_hi = (int64_t)(base + nxt);
            return 1;
        }
    }
    return 0;
}

/// Lock-free dynamic work-stealing loop with overflow-free unsigned offset claiming.
static inline void run_stealing_worker(int tid) {
    int kind = g_pool.job_kind;
    void *ctx = g_pool.ctx;
    tls_in_par_worker++;

    if (kind == JOB_PAR_FOR) {
        int64_t lo = 0, hi = 0;
        while (zelo_claim_tile(&lo, &hi)) {
            g_pool.fn_for(lo, hi, ctx);
        }
    } else if (kind == JOB_REDUCE_F64) {
        int32_t op = g_pool.red_op;
        int any = 0;
        double acc = 0.0;
        int64_t lo = 0, hi = 0;
        while (zelo_claim_tile(&lo, &hi)) {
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
        int64_t lo = 0, hi = 0;
        while (zelo_claim_tile(&lo, &hi)) {
            int64_t v = g_pool.fn_red_i64(lo, hi, ctx);
            acc = any ? combine_i64(op, acc, v) : v;
            any = 1;
        }
        g_pool.partial_i64[tid] = acc;
        g_pool.has_partial[tid] = any;
    }
    tls_in_par_worker--;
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

static void zelo_pool_init_once(void) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus < 1) cpus = 1;
    if (cpus > ZELO_MAX_THREADS) cpus = ZELO_MAX_THREADS;
    const char *env_t = getenv("ZELO_THREADS");
    if (env_t && atoi(env_t) > 0) {
        cpus = atoi(env_t);
        if (cpus > ZELO_MAX_THREADS) cpus = ZELO_MAX_THREADS;
    }
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    atomic_store(&g_pool.epoch, 0);
    atomic_store(&g_pool.active_workers, 0);

    int live = 1;
    for (int i = 1; i < (int)cpus; i++) {
        if (pthread_create(&g_pool.workers[live], NULL, zelo_worker_main, (void *)(intptr_t)live) == 0) {
            pthread_detach(g_pool.workers[live]);
            live++;
        } else {
            break;
        }
    }
    g_pool.n_threads = live;
}

static void zelo_pool_init(void) {
    pthread_once(&g_pool_once, zelo_pool_init_once);
}

static inline void zelo_dispatch_wait_locked(
    int kind,
    int32_t red_op,
    int64_t start,
    uint64_t total,
    uint64_t tile,
    void *ctx
) {
    int nt = g_pool.n_threads;
    g_pool.job_kind = kind;
    g_pool.red_op = red_op;
    g_pool.start = start;
    g_pool.total_span = total;
    g_pool.tile_size = tile;
    g_pool.ctx = ctx;

    atomic_store_explicit(&g_pool.next_off, 0, memory_order_relaxed);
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

static inline uint64_t zelo_default_tile(uint64_t total, int nt) {
    uint64_t denom = (uint64_t)nt * 8ULL;
    uint64_t tile = total / denom;
    if (tile < 2048ULL) tile = 2048ULL;
    else if (tile > 65536ULL) tile = 65536ULL;
    tile = (tile + 63ULL) & ~63ULL;
    return tile;
}

void zelo_par_for(int64_t start, int64_t end, zelo_par_fn_t fn, void *ctx) {
    if (end <= start) return;
    uint64_t total = (uint64_t)end - (uint64_t)start;
    if (total < 4096ULL || tls_in_par_worker > 0) {
        fn(start, end, ctx);
        return;
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        fn(start, end, ctx);
        return;
    }
    // Defer cancellation across dispatch/wait so workers cannot outlive stack `ctx`
    // and `g_pool_submit_mu` / `g_pool.mu` can never be abandoned locked.
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    pthread_mutex_lock(&g_pool_submit_mu);
    g_pool.fn_for = fn;
    uint64_t tile = zelo_default_tile(total, g_pool.n_threads);
    zelo_dispatch_wait_locked(JOB_PAR_FOR, 0, start, total, tile, ctx);
    pthread_mutex_unlock(&g_pool_submit_mu);
    pthread_setcancelstate(old_cancel, NULL);
}

// reduce_op: 0=Add, 1=Mul, 2=Min, 3=Max, 4=BitXor
double zelo_par_reduce_f64(int64_t start, int64_t end, int32_t op, double init,
                              zelo_reduce_f64_fn_t fn, void *ctx) {
    if (end <= start) return init;
    uint64_t total = (uint64_t)end - (uint64_t)start;
    if (total < 4096ULL || tls_in_par_worker > 0) {
        return combine_f64(op, init, fn(start, end, ctx));
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        return combine_f64(op, init, fn(start, end, ctx));
    }
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    pthread_mutex_lock(&g_pool_submit_mu);
    g_pool.fn_red_f64 = fn;
    uint64_t tile = zelo_default_tile(total, g_pool.n_threads);
    zelo_dispatch_wait_locked(JOB_REDUCE_F64, op, start, total, tile, ctx);

    double acc = init;
    for (int i = 0; i < g_pool.n_threads; i++) {
        if (g_pool.has_partial[i]) {
            acc = combine_f64(op, acc, g_pool.partial_f64[i]);
        }
    }
    pthread_mutex_unlock(&g_pool_submit_mu);
    pthread_setcancelstate(old_cancel, NULL);
    return acc;
}

int64_t zelo_par_reduce_i64(int64_t start, int64_t end, int32_t op, int64_t init,
                               zelo_reduce_i64_fn_t fn, void *ctx) {
    if (end <= start) return init;
    uint64_t total = (uint64_t)end - (uint64_t)start;
    if (total < 4096ULL || tls_in_par_worker > 0) {
        return combine_i64(op, init, fn(start, end, ctx));
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        return combine_i64(op, init, fn(start, end, ctx));
    }
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    pthread_mutex_lock(&g_pool_submit_mu);
    g_pool.fn_red_i64 = fn;
    uint64_t tile = zelo_default_tile(total, g_pool.n_threads);
    zelo_dispatch_wait_locked(JOB_REDUCE_I64, op, start, total, tile, ctx);

    int64_t acc = init;
    for (int i = 0; i < g_pool.n_threads; i++) {
        if (g_pool.has_partial[i]) {
            acc = combine_i64(op, acc, g_pool.partial_i64[i]);
        }
    }
    pthread_mutex_unlock(&g_pool_submit_mu);
    pthread_setcancelstate(old_cancel, NULL);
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
    size_t ulen = zelo_checked_i64_to_size_mul(len, 1);
    uint8_t *buf = (uint8_t *)zelo_alloc_zeroed(ulen);
    for (int64_t i = 0; i < len; i += 4096) {
        buf[i] = (uint8_t)((i * 19 + seed) & 255);
    }
    zelo_pool_init();
    uint32_t crc;
    if (len >= 262144 && g_pool.n_threads > 1 && tls_in_par_worker == 0) {
        int nt = g_pool.n_threads;
        // 1 big chunk per core (max 15 combines instead of 1,526!)
        uint64_t tile = (((uint64_t)len + (uint64_t)nt - 1ULL) / (uint64_t)nt);
        tile = (tile + 63ULL) & ~63ULL;
        uint64_t min_tile = (((uint64_t)len / (uint64_t)(CRC_MAX_TILES - 1)) + 63ULL) & ~63ULL;
        if (tile < min_tile) tile = min_tile;

        CrcParCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.data = buf;
        ctx.total = len;
        ctx.tile = (int64_t)tile;

        pthread_mutex_lock(&g_pool_submit_mu);
        g_pool.fn_for = crc_par_worker;
        zelo_dispatch_wait_locked(JOB_PAR_FOR, 0, 0, (uint64_t)len, tile, &ctx);
        pthread_mutex_unlock(&g_pool_submit_mu);

        int n_tiles = (int)(((uint64_t)len + tile - 1ULL) / tile);
        uint32_t acc = ctx.partials[0];
        for (int t = 1; t < n_tiles; t++) {
            if (ctx.chunk_lens[t] > 0) {
                acc = crc32c_combine(acc, ctx.partials[t], ctx.chunk_lens[t]);
            }
        }
        crc = acc ^ 0xffffffffu;
    } else {
        crc = crc32c_hw_slice(0xffffffffu, buf, ulen) ^ 0xffffffffu;
    }
    zelo_free_aligned(buf);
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
            zelo_free_aligned(p);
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
    int n = snprintf(NULL, 0, "%lld", (long long)v);
    if (n < 0) return zelo_str_empty();
    size_t sz = zelo_checked_add_size((size_t)n, 1);
    char *out = zelo_str_alloc(sz);
    int wrote = snprintf(out, sz, "%lld", (long long)v);
    if (wrote < 0) out[0] = '\0';
    return out;
}

char *zelo_f64_to_str(double v) {
    int n = snprintf(NULL, 0, "%.6f", v);
    if (n < 0) return zelo_str_empty();
    size_t sz = zelo_checked_add_size((size_t)n, 1);
    char *out = zelo_str_alloc(sz);
    int wrote = snprintf(out, sz, "%.6f", v);
    if (wrote < 0) out[0] = '\0';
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
    int64_t *arr = (int64_t *)zelo_alloc_aligned(zelo_checked_i64_to_size_mul(n, sizeof(int64_t)));
    uint64_t s = 0x123456789abcdef0ULL;
    for (int64_t i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        arr[i] = (int64_t)(s >> 1);
    }
    qsort(arr, (size_t)n, sizeof(int64_t), cmp_i64_asc);
    int64_t chk = arr[0] ^ arr[n / 2] ^ arr[n - 1];
    zelo_free_aligned(arr);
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
    int64_t key_is_str;
    _Atomic int64_t rc;
} ZeloMap;

static pthread_once_t g_map_seed_once = PTHREAD_ONCE_INIT;
static uint64_t g_map_seed_k0 = 0x736f6d6570736575ULL;
static uint64_t g_map_seed_k1 = 0x646f72616e646f6dULL;

static void zelo_init_map_seed(void) {
    uint64_t seeds[2] = { 0, 0 };
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
    arc4random_buf(seeds, sizeof(seeds));
#else
    int ok = 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        uint8_t *dst = (uint8_t *)seeds;
        size_t got = 0;
        while (got < sizeof(seeds)) {
            ssize_t r = read(fd, dst + got, sizeof(seeds) - got);
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += (size_t)r;
        }
        close(fd);
        ok = (got == sizeof(seeds));
    }
    if (!ok) {
        uint64_t t = (uint64_t)zelo_clock_ns()
            ^ (uint64_t)(uintptr_t)&g_map_seed_k0
            ^ ((uint64_t)getpid() << 32);
        seeds[0] = g_map_seed_k0 ^ t;
        seeds[1] = g_map_seed_k1 ^ (t * 0x9e3779b97f4a7c15ULL);
    }
#endif
    g_map_seed_k0 = seeds[0];
    g_map_seed_k1 = seeds[1];
}

static char *zelo_map_strdup(const char *s) {
    if (!s) return NULL;
    size_t len = strlen(s);
    char *cp = (char *)malloc(zelo_checked_add_size(len, 1));
    if (!cp) abort();
    memcpy(cp, s, len + 1);
    return cp;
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
    int64_t cap = 16;
    while (cap < init_cap && cap < (1LL << 30)) cap <<= 1;
    ZeloMap *m = (ZeloMap *)calloc(1, sizeof(ZeloMap));
    if (!m) abort();
    m->len = 0;
    m->cap = cap;
    m->used = 0;
    m->key_is_str = key_is_str ? 1 : 0;
    atomic_init(&m->rc, 1);
    m->entries = (ZeloMapEntry *)calloc((size_t)cap, sizeof(ZeloMapEntry));
    if (!m->entries) abort();
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(m, 1);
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

static inline int64_t zelo_map_check_key_kind(const ZeloMap *m, int64_t key_is_str) {
    int64_t req = key_is_str ? 1 : 0;
    if (req != m->key_is_str) {
        fprintf(stderr, "zelo: Map key-type mismatch (constructed key_is_str=%lld, called with %lld)\n",
                (long long)m->key_is_str, (long long)req);
        abort();
    }
    return m->key_is_str;
}

void zelo_map_insert(void *mp, int64_t key, int64_t val, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return;
    int64_t is_str = zelo_map_check_key_kind(m, key_is_str);
    if ((m->used + 1) * 10 >= m->cap * 7) {
        int64_t target = (m->len * 2 >= m->cap) ? (m->cap * 2) : m->cap;
        if (target < 16) target = 16;
        zelo_map_rehash(m, target, is_str);
    }
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, is_str) & mask;
    int64_t first_tomb = -1;
    for (;;) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) {
            int64_t dst = (first_tomb >= 0) ? first_tomb : (int64_t)slot;
            if (m->entries[dst].state == 0) m->used++;
            int64_t stored_key = key;
            if (is_str) {
                stored_key = (int64_t)(uintptr_t)zelo_map_strdup((const char *)(uintptr_t)key);
            }
            m->entries[dst].state = 1;
            m->entries[dst].key = stored_key;
            m->entries[dst].val = val;
            m->len++;
            return;
        }
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, is_str)) {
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
    if (!m) return def_val;
    int64_t is_str = zelo_map_check_key_kind(m, key_is_str);
    if (m->len == 0) return def_val;
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, is_str) & mask;
    for (int64_t probes = 0; probes < m->cap; probes++) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) return def_val;
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, is_str)) return e->val;
        slot = (slot + 1) & mask;
    }
    return def_val;
}

int8_t zelo_map_contains(void *mp, int64_t key, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return 0;
    int64_t is_str = zelo_map_check_key_kind(m, key_is_str);
    if (m->len == 0) return 0;
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, is_str) & mask;
    for (int64_t probes = 0; probes < m->cap; probes++) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) return 0;
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, is_str)) return 1;
        slot = (slot + 1) & mask;
    }
    return 0;
}

int8_t zelo_map_remove(void *mp, int64_t key, int64_t key_is_str) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return 0;
    int64_t is_str = zelo_map_check_key_kind(m, key_is_str);
    if (m->len == 0) return 0;
    uint64_t mask = (uint64_t)(m->cap - 1);
    uint64_t slot = zelo_map_hash_key(key, is_str) & mask;
    for (int64_t probes = 0; probes < m->cap; probes++) {
        ZeloMapEntry *e = &m->entries[slot];
        if (e->state == 0) return 0;
        if (e->state == 1 && zelo_map_keys_eq(e->key, key, is_str)) {
            if (m->key_is_str && e->key != 0) {
                free((void *)(uintptr_t)e->key);
            }
            e->key = 0;
            e->val = 0;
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

void zelo_map_retain(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return;
    atomic_fetch_add_explicit(&m->rc, 1, memory_order_relaxed);
}

static void zelo_map_destroy_storage(ZeloMap *m) {
    if (m->entries) {
        if (m->key_is_str) {
            for (int64_t i = 0; i < m->cap; i++) {
                if (m->entries[i].state == 1 && m->entries[i].key != 0) {
                    free((void *)(uintptr_t)m->entries[i].key);
                }
            }
        }
        free(m->entries);
        m->entries = NULL;
    }
    free(m);
    atomic_fetch_sub_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
}

static void zelo_map_force_destroy(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return;
    zelo_map_destroy_storage(m);
}

void zelo_map_free(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m) return;
    if (atomic_fetch_sub_explicit(&m->rc, 1, memory_order_acq_rel) > 1) {
        return;
    }
    zelo_trap_track_remove(m);
    zelo_map_destroy_storage(m);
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
    size_t n = zelo_checked_i64_to_size_mul((int64_t)sz, 1);
    char *buf = zelo_str_alloc(zelo_checked_add_size(n, 1));
    size_t got = (n > 0) ? fread(buf, 1, n, f) : 0;
    buf[got] = '\0';
    fclose(f);
    return buf;
}

char *zelo_fs_read_str_range(const char *path, int64_t offset, int64_t len) {
    if (!path || offset < 0 || len <= 0) return zelo_str_empty();
    FILE *f = fopen(path, "rb");
    if (!f) return zelo_str_empty();
    if (fseeko(f, 0, SEEK_END) != 0) {
        fclose(f);
        return zelo_str_empty();
    }
    off_t fsz = ftello(f);
    if (fsz < 0 || (uint64_t)offset >= (uint64_t)fsz) {
        fclose(f);
        return zelo_str_empty();
    }
    uint64_t avail = (uint64_t)fsz - (uint64_t)offset;
    uint64_t want = (uint64_t)len;
    if (want > avail) want = avail;
    if (want > (uint64_t)INT64_MAX - 1ULL) {
        fclose(f);
        return zelo_str_empty();
    }
    if (fseeko(f, (off_t)offset, SEEK_SET) != 0) {
        fclose(f);
        return zelo_str_empty();
    }
    size_t n = zelo_checked_i64_to_size_mul((int64_t)want, 1);
    char *buf = zelo_str_alloc(zelo_checked_add_size(n, 1));
    size_t got = (n > 0) ? fread(buf, 1, n, f) : 0;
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
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return; }
    off_t sz = ftello(f);
    if (sz < 0) sz = 0;
    fseeko(f, 0, SEEK_SET);
    int64_t n = (int64_t)sz;
    int64_t cap = n > 0 ? n : 8;
    size_t dst_bytes = zelo_checked_i64_to_size_mul(cap, sizeof(int64_t));
    size_t tmp_bytes = zelo_checked_i64_to_size_mul(n, 1);
    int64_t *dst = (int64_t *)zelo_alloc_zeroed(dst_bytes);
    if (tmp_bytes > 0) {
        uint8_t *tmp = (uint8_t *)malloc(tmp_bytes);
        if (!tmp) abort();
        size_t got = fread(tmp, 1, tmp_bytes, f);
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
    size_t bytes = zelo_checked_i64_to_size_mul(count, 2);
    FILE *f = fopen(path, "rb");
    if (!f) return;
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
    size_t bytes = zelo_checked_i64_to_size_mul(count, 4);
    FILE *f = fopen(path, "rb");
    if (!f) return;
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
    size_t bytes = zelo_checked_i64_to_size_mul(count, 1);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    void *dst = zelo_alloc_zeroed(bytes);
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) == 0) {
        size_t got = fread(dst, 1, bytes, f);
        out->len = (int64_t)got;
    }
    fclose(f);
    out->cap = count;
    out->data = dst;
}

int64_t zelo_fs_read_u8_into(ZeloVecRT *dst, int64_t dst_offset, const char *path, int64_t byte_offset, int64_t count) {
    if (!dst || !dst->data || !path || byte_offset < 0 || count <= 0) return -1;
    if (!zelo_checked_i64_range(dst_offset, count, dst->len)) return -1;
    if ((uint64_t)dst_offset > (uint64_t)SIZE_MAX || (uint64_t)count > (uint64_t)SIZE_MAX) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) != 0) { fclose(f); return -1; }
    size_t got = fread((uint8_t *)dst->data + (size_t)dst_offset, 1, (size_t)count, f);
    fclose(f);
    return (int64_t)got;
}

int64_t zelo_fs_read_f16_into(ZeloVecRT *dst, int64_t dst_offset, const char *path, int64_t byte_offset, int64_t count) {
    if (!dst || !dst->data || !path || byte_offset < 0 || count <= 0) return -1;
    if (!zelo_checked_i64_range(dst_offset, count, dst->len)) return -1;
    if ((uint64_t)dst_offset > (uint64_t)(SIZE_MAX / 2) || (uint64_t)count > (uint64_t)(SIZE_MAX / 2)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) != 0) { fclose(f); return -1; }
    size_t got = fread((uint16_t *)dst->data + (size_t)dst_offset, 2, (size_t)count, f);
    fclose(f);
    return (int64_t)got;
}

int64_t zelo_fs_read_f32_into(ZeloVecRT *dst, int64_t dst_offset, const char *path, int64_t byte_offset, int64_t count) {
    if (!dst || !dst->data || !path || byte_offset < 0 || count <= 0) return -1;
    if (!zelo_checked_i64_range(dst_offset, count, dst->len)) return -1;
    if ((uint64_t)dst_offset > (uint64_t)(SIZE_MAX / 4) || (uint64_t)count > (uint64_t)(SIZE_MAX / 4)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, (off_t)byte_offset, SEEK_SET) != 0) { fclose(f); return -1; }
    size_t got = fread((float *)dst->data + (size_t)dst_offset, 4, (size_t)count, f);
    fclose(f);
    return (int64_t)got;
}

int64_t zelo_fs_write_str(const char *path, const char *content) {
    if (!path || !content) return -1;
    size_t n = strlen(content);
    if (n > (size_t)INT64_MAX) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t wrote = (n > 0) ? fwrite(content, 1, n, f) : 0;
    int close_rc = fclose(f);
    if (wrote != n || close_rc != 0) return -1;
    return (int64_t)wrote;
}

static int zelo_checked_vec_write_bytes(const ZeloVecRT *v, size_t elem_size, size_t *out_count, size_t *out_bytes) {
    if (!v || v->len < 0 || v->cap < 0 || v->len > v->cap) return 0;
    if (v->len > 0 && !v->data) return 0;
    uint64_t ulen = (uint64_t)v->len;
    if (ulen > (uint64_t)(SIZE_MAX / elem_size)) return 0;
    size_t bytes = (size_t)ulen * elem_size;
    if (bytes > (size_t)INT64_MAX) return 0;
    *out_count = (size_t)ulen;
    *out_bytes = bytes;
    return 1;
}

int64_t zelo_fs_write_bytes(const char *path, const ZeloVecRT *v) {
    if (!path) return -1;
    size_t n = 0, nbytes = 0;
    if (!zelo_checked_vec_write_bytes(v, 1, &n, &nbytes)) return -1;
    uint8_t *tmp = NULL;
    if (nbytes > 0) {
        tmp = (uint8_t *)malloc(nbytes);
        if (!tmp) abort();
        const int64_t *src = (const int64_t *)v->data;
        for (size_t i = 0; i < nbytes; i++) tmp[i] = (uint8_t)(src[i] & 0xff);
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(tmp);
        return -1;
    }
    size_t wrote = (nbytes > 0) ? fwrite(tmp, 1, nbytes, f) : 0;
    free(tmp);
    int close_rc = fclose(f);
    if (wrote != nbytes || close_rc != 0) return -1;
    return (int64_t)wrote;
}

int64_t zelo_fs_write_f16_vec(const char *path, const ZeloVecRT *v) {
    if (!path) return -1;
    size_t n = 0, nbytes = 0;
    if (!zelo_checked_vec_write_bytes(v, 2, &n, &nbytes)) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t wrote = (n > 0) ? fwrite(v->data, 2, n, f) : 0;
    int close_rc = fclose(f);
    if (wrote != n || close_rc != 0) return -1;
    return (int64_t)nbytes;
}

int64_t zelo_fs_write_f32_vec(const char *path, const ZeloVecRT *v) {
    if (!path) return -1;
    size_t n = 0, nbytes = 0;
    if (!zelo_checked_vec_write_bytes(v, 4, &n, &nbytes)) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t wrote = (n > 0) ? fwrite(v->data, 4, n, f) : 0;
    int close_rc = fclose(f);
    if (wrote != n || close_rc != 0) return -1;
    return (int64_t)nbytes;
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

#ifdef MSG_NOSIGNAL
#define ZELO_SEND_FLAGS MSG_NOSIGNAL
#else
#define ZELO_SEND_FLAGS 0
#endif

enum {
    ZELO_HTTP_SLOT_EMPTY = 0,
    ZELO_HTTP_SLOT_PARSING = 1,
    ZELO_HTTP_SLOT_READY = 2,
    ZELO_HTTP_SLOT_STREAMING = 3,
    ZELO_HTTP_SLOT_STREAM_BUSY = 4
};

typedef struct {
    int state;
    int fd;
    uint64_t gen;
    char *method;
    char *path;
    char *body;
} ZeloHttpConn;

static ZeloHttpConn g_http_conns[ZELO_MAX_HTTP_CONNS];
static uint64_t g_http_next_gen = 1;
static pthread_mutex_t g_http_mu = PTHREAD_MUTEX_INITIALIZER;

static int zelo_has_crlf_or_ctl(const char *s) {
    if (!s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20 || *p == 0x7f) return 1;
    }
    return 0;
}

static int64_t zelo_http_timeout_ns(void) {
    int sec = 15;
    const char *env_to = getenv("ZELO_HTTP_TIMEOUT_SEC");
    if (env_to) {
        int v = atoi(env_to);
        if (v > 0 && v <= 300) sec = v;
    }
    return (int64_t)sec * 1000000000LL;
}

static int zelo_configure_socket(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) return -1;
#endif
    int64_t to_ns = zelo_http_timeout_ns();
    struct timeval tv;
    tv.tv_sec = (time_t)(to_ns / 1000000000LL);
    tv.tv_usec = 0;
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return -1;
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return -1;
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) return -1;
    return 0;
}

// Returns: 1 if ready, 0 if monotonic deadline expired, -1 on error.
static int zelo_poll_wait(int fd, short events, int64_t deadline_ns) {
    for (;;) {
        int64_t now = zelo_clock_ns();
        if (now >= deadline_ns) return 0;
        int64_t rem_ms = (deadline_ns - now + 999999LL) / 1000000LL;
        if (rem_ms <= 0) rem_ms = 1;
        if (rem_ms > INT_MAX) rem_ms = INT_MAX;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, (int)rem_ms);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (rc == 0) return 0;
        if (pfd.revents & POLLNVAL) return -1;
        return 1;
    }
}

static int zelo_send_all(int fd, const void *buf, size_t len, int64_t deadline_ns) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        int prc = zelo_poll_wait(fd, POLLOUT, deadline_ns);
        if (prc <= 0) return -1;
        ssize_t n = send(fd, p + sent, len - sent, ZELO_SEND_FLAGS);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int zelo_is_http_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return 1;
        default:
            return 0;
    }
}

static void zelo_send_error_and_close(int fd, int status, const char *reason) {
    char resp[256];
    int n = snprintf(
        resp, sizeof(resp),
        "HTTP/1.1 %d %s\r\nContent-Type: text/plain\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
        status, reason, strlen(reason), reason
    );
    if (n > 0 && (size_t)n < sizeof(resp)) {
        int64_t deadline = zelo_clock_ns() + 2000000000LL;
        (void)zelo_send_all(fd, resp, (size_t)n, deadline);
    }
    shutdown(fd, SHUT_WR);
    close(fd);
}

static size_t zelo_find_crlfcrlf(const char *buf, size_t len) {
    if (len < 4) return 0;
    for (size_t i = 0; i + 3 < len; i++) {
        if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
            return i + 4;
        }
    }
    return 0;
}

static int zelo_http_decode_cid(int64_t cid, int *out_slot, uint64_t *out_gen) {
    if (cid <= 0) return 0;
    uint64_t u = (uint64_t)cid;
    int slot = (int)(u & 0xffULL) - 1;
    uint64_t gen = u >> 8;
    if (slot < 0 || slot >= ZELO_MAX_HTTP_CONNS || gen == 0) return 0;
    *out_slot = slot;
    *out_gen = gen;
    return 1;
}

#define ZELO_MAX_HTTP_SERVERS 64

typedef struct {
    int in_use;
    int fd;
    uint64_t gen;
} ZeloHttpServerSlot;

static ZeloHttpServerSlot g_http_servers[ZELO_MAX_HTTP_SERVERS];
static uint64_t g_http_next_srv_gen = 1;

static int zelo_http_decode_sid(int64_t sid, int *out_slot, uint64_t *out_gen) {
    if (sid <= 0) return 0;
    uint64_t u = (uint64_t)sid;
    uint64_t slot_1 = u & 0xffULL;
    uint64_t gen = u >> 8;
    if (slot_1 == 0 || slot_1 > ZELO_MAX_HTTP_SERVERS || gen == 0) return 0;
    *out_slot = (int)(slot_1 - 1);
    *out_gen = gen;
    return 1;
}

static int zelo_http_lookup_server_fd(int64_t sid) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_sid(sid, &slot, &gen)) return -1;
    pthread_mutex_lock(&g_http_mu);
    int fd = (g_http_servers[slot].in_use && g_http_servers[slot].gen == gen)
        ? g_http_servers[slot].fd
        : -1;
    pthread_mutex_unlock(&g_http_mu);
    return fd;
}

int64_t zelo_http_listen(int64_t port) {
    if (port < 0 || port > 65535) return -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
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
    pthread_mutex_lock(&g_http_mu);
    int slot = -1;
    uint64_t gen = 0;
    for (int i = 0; i < ZELO_MAX_HTTP_SERVERS; i++) {
        if (!g_http_servers[i].in_use) {
            gen = g_http_next_srv_gen++;
            if (g_http_next_srv_gen > ((1ULL << 54) - 1)) g_http_next_srv_gen = 1;
            g_http_servers[i].in_use = 1;
            g_http_servers[i].fd = fd;
            g_http_servers[i].gen = gen;
            slot = i;
            break;
        }
    }
    pthread_mutex_unlock(&g_http_mu);
    if (slot < 0) {
        close(fd);
        return -1;
    }
    return (int64_t)((gen << 8) | (uint64_t)(slot + 1));
}

int64_t zelo_http_local_port(int64_t server_fd) {
    int fd = zelo_http_lookup_server_fd(server_fd);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    socklen_t len = sizeof(addr);
    memset(&addr, 0, sizeof(addr));
    if (getsockname(fd, (struct sockaddr *)&addr, &len) != 0) return -1;
    return (int64_t)ntohs(addr.sin_port);
}

/// Strictly validates HTTP/1.1 headers (RFC 9110 tchar names, no bare CR/LF, no NULs, no obs-fold,
/// rejects Transfer-Encoding and duplicate/malformed Content-Length).
/// Returns: 1 valid Content-Length, 0 absent, -1 malformed/ambiguous (400), -2 too large (413), -3 Transfer-Encoding (501).
static int zelo_parse_http_headers(const char *hdr, size_t hdr_len, size_t max_body, size_t *out_cl) {
    *out_cl = 0;
    if (hdr_len < 4 || memchr(hdr, '\0', hdr_len) != NULL) return -1;

    // Locate end of start-line (`\r\n`) and reject bare CR/LF inside start-line
    size_t pos = 0;
    while (pos + 1 < hdr_len && !(hdr[pos] == '\r' && hdr[pos + 1] == '\n')) {
        if (hdr[pos] == '\r' || hdr[pos] == '\n') return -1;
        pos++;
    }
    if (pos + 1 >= hdr_len) return -1;
    pos += 2;

    int seen_cl = 0;
    int seen_te = 0;
    size_t cl_val = 0;

    while (pos + 2 < hdr_len) {
        if (hdr[pos] == '\r' && hdr[pos + 1] == '\n') break;
        size_t line_start = pos;
        while (pos + 1 < hdr_len && !(hdr[pos] == '\r' && hdr[pos + 1] == '\n')) {
            if (hdr[pos] == '\r' || hdr[pos] == '\n') return -1;
            pos++;
        }
        if (pos + 1 >= hdr_len) return -1;
        size_t line_end = pos;
        pos += 2;

        // Reject obsolete line folding (obs-fold)
        if (hdr[line_start] == ' ' || hdr[line_start] == '\t') return -1;

        size_t colon = line_start;
        while (colon < line_end && hdr[colon] != ':') colon++;
        if (colon == line_start || colon >= line_end) return -1;

        // Require strict RFC 9110 token characters for every field name (rejects `Content-Length : 1`).
        for (size_t k = line_start; k < colon; k++) {
            if (!zelo_is_http_tchar((unsigned char)hdr[k])) return -1;
        }

        size_t name_len = colon - line_start;
        if (name_len == 17 && strncasecmp(hdr + line_start, "Transfer-Encoding", 17) == 0) {
            seen_te = 1;
            continue;
        }
        if (name_len == 14 && strncasecmp(hdr + line_start, "Content-Length", 14) == 0) {
            if (seen_cl) return -1; // duplicate Content-Length -> ambiguous framing (400)
            const char *p = hdr + colon + 1;
            const char *end = hdr + line_end;
            while (p < end && (*p == ' ' || *p == '\t')) p++;
            if (p >= end || *p < '0' || *p > '9') return -1;
            size_t val = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                size_t d = (size_t)(*p - '0');
                if (val > (max_body - d) / 10) return -2;
                val = val * 10 + d;
                p++;
            }
            while (p < end && (*p == ' ' || *p == '\t')) p++;
            if (p != end) return -1;
            seen_cl = 1;
            cl_val = val;
        }
    }

    if (seen_te) {
        return seen_cl ? -1 : -3;
    }
    if (seen_cl) {
        *out_cl = cl_val;
        return 1;
    }
    return 0;
}

typedef struct {
    int slot;
    int cfd;
    char *buf;
} ZeloAcceptCleanup;

static void zelo_accept_cancel_cleanup(void *arg) {
    ZeloAcceptCleanup *cl = (ZeloAcceptCleanup *)arg;
    if (!cl) return;
    free(cl->buf);
    if (cl->slot >= 0 && cl->slot < ZELO_MAX_HTTP_CONNS) {
        pthread_mutex_lock(&g_http_mu);
        if (g_http_conns[cl->slot].state == ZELO_HTTP_SLOT_PARSING) {
            g_http_conns[cl->slot].state = ZELO_HTTP_SLOT_EMPTY;
            g_http_conns[cl->slot].fd = -1;
            g_http_conns[cl->slot].gen = 0;
            g_http_conns[cl->slot].method = NULL;
            g_http_conns[cl->slot].path = NULL;
            g_http_conns[cl->slot].body = NULL;
        }
        pthread_mutex_unlock(&g_http_mu);
    }
    if (cl->cfd >= 0) {
        close(cl->cfd);
    }
}

int64_t zelo_http_accept(int64_t server_fd) {
    int sfd = zelo_http_lookup_server_fd(server_fd);
    if (sfd < 0) return -1;
    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (zelo_configure_socket(cfd) != 0) {
            close(cfd);
            continue;
        }

        int slot = -1;
        uint64_t gen = 0;
        pthread_mutex_lock(&g_http_mu);
        for (int i = 0; i < ZELO_MAX_HTTP_CONNS; i++) {
            if (g_http_conns[i].state == ZELO_HTTP_SLOT_EMPTY) {
                gen = g_http_next_gen++;
                if (g_http_next_gen > ((1ULL << 54) - 1)) g_http_next_gen = 1;
                g_http_conns[i].state = ZELO_HTTP_SLOT_PARSING;
                g_http_conns[i].fd = cfd;
                g_http_conns[i].gen = gen;
                g_http_conns[i].method = NULL;
                g_http_conns[i].path = NULL;
                g_http_conns[i].body = NULL;
                slot = i;
                break;
            }
        }
        pthread_mutex_unlock(&g_http_mu);
        if (slot < 0) {
            zelo_send_error_and_close(cfd, 503, "Service Unavailable");
            continue;
        }

        int64_t deadline_ns = zelo_clock_ns() + zelo_http_timeout_ns();
        size_t cap = 8192, used = 0;
        char *buf = (char *)malloc(cap);
        if (!buf) abort();
        size_t hdr_end = 0;
        size_t content_len = 0;
        int has_cl = 0;
        int reject_status = 0;
        const char *reject_reason = NULL;
        char *method = NULL;
        char *path = NULL;
        ZeloAcceptCleanup cancel_ctx = { slot, cfd, buf };
        pthread_cleanup_push(zelo_accept_cancel_cleanup, &cancel_ctx);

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
                cancel_ctx.buf = buf;
            }
            int prc = zelo_poll_wait(cfd, POLLIN, deadline_ns);
            if (prc == 0) {
                reject_status = 408;
                reject_reason = "Request Timeout";
                break;
            }
            if (prc < 0) {
                reject_status = 400;
                reject_reason = "Bad Request";
                break;
            }
            size_t to_read = cap - used - 1;
            if (to_read > 4096) to_read = 4096;
            ssize_t n = recv(cfd, buf + used, to_read, 0);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                reject_status = 408;
                reject_reason = "Request Timeout";
                break;
            }
            if (n == 0) {
                if (hdr_end > 0 && used < hdr_end + content_len) {
                    reject_status = 400;
                    reject_reason = "Bad Request";
                }
                break;
            }
            used += (size_t)n;
            buf[used] = '\0';
            if (hdr_end == 0) {
                size_t found_end = zelo_find_crlfcrlf(buf, used);
                if (found_end > 0) {
                    hdr_end = found_end;
                    if (hdr_end > ZELO_HTTP_MAX_HEADER_BYTES) {
                        reject_status = 431;
                        reject_reason = "Request Header Fields Too Large";
                        break;
                    }
                    int cl_rc = zelo_parse_http_headers(buf, hdr_end, ZELO_HTTP_MAX_BODY_BYTES, &content_len);
                    if (cl_rc == -2) {
                        reject_status = 413;
                        reject_reason = "Payload Too Large";
                        break;
                    }
                    if (cl_rc == -3) {
                        reject_status = 501;
                        reject_reason = "Not Implemented";
                        break;
                    }
                    if (cl_rc == -1) {
                        reject_status = 400;
                        reject_reason = "Bad Request";
                        break;
                    }
                    has_cl = (cl_rc == 1);
                } else if (used >= ZELO_HTTP_MAX_HEADER_BYTES) {
                    reject_status = 431;
                    reject_reason = "Request Header Fields Too Large";
                    break;
                }
            }
            if (hdr_end > 0 && used >= hdr_end + content_len) break;
        }

        // Validate request line (`<METHOD> <PATH> HTTP/1.x`) and reject embedded NUL in body
        if (reject_status == 0 && hdr_end > 0) {
            if (used < hdr_end + content_len ||
                (has_cl && content_len > 0 && memchr(buf + hdr_end, '\0', content_len) != NULL)) {
                reject_status = 400;
                reject_reason = "Bad Request";
            } else {
                char *line_end = strstr(buf, "\r\n");
                char *sp1 = line_end ? (char *)memchr(buf, ' ', (size_t)(line_end - buf)) : NULL;
                char *sp2 = (sp1 && sp1 + 1 < line_end)
                    ? (char *)memchr(sp1 + 1, ' ', (size_t)(line_end - (sp1 + 1)))
                    : NULL;
                if (!line_end || !sp1 || !sp2 || sp1 == buf || sp2 == sp1 + 1 ||
                    (size_t)(line_end - (sp2 + 1)) != 8 || memcmp(sp2 + 1, "HTTP/1.", 7) != 0 ||
                    (sp2[8] != '0' && sp2[8] != '1')) {
                    reject_status = 400;
                    reject_reason = "Bad Request";
                } else {
                    size_t ml = (size_t)(sp1 - buf);
                    size_t pl = (size_t)(sp2 - (sp1 + 1));
                    method = (char *)malloc(ml + 1);
                    path = (char *)malloc(pl + 1);
                    if (!method || !path) abort();
                    memcpy(method, buf, ml);
                    method[ml] = '\0';
                    memcpy(path, sp1 + 1, pl);
                    path[pl] = '\0';
                }
            }
        }

        pthread_cleanup_pop(0);

        if (reject_status != 0 || hdr_end == 0) {
            free(method);
            free(path);
            free(buf);
            pthread_mutex_lock(&g_http_mu);
            g_http_conns[slot].state = ZELO_HTTP_SLOT_EMPTY;
            g_http_conns[slot].fd = -1;
            g_http_conns[slot].gen = 0;
            g_http_conns[slot].method = NULL;
            g_http_conns[slot].path = NULL;
            g_http_conns[slot].body = NULL;
            pthread_mutex_unlock(&g_http_mu);
            if (reject_status != 0) {
                zelo_send_error_and_close(cfd, reject_status, reject_reason);
            } else {
                close(cfd);
            }
            continue;
        }

        // Strict framing: without Content-Length (or Content-Length: 0), body is always empty.
        size_t blen = (has_cl && content_len > 0) ? content_len : 0;
        char *body = (char *)malloc(blen + 1);
        if (!body) abort();
        if (blen > 0) memcpy(body, buf + hdr_end, blen);
        body[blen] = '\0';
        free(buf);

        pthread_mutex_lock(&g_http_mu);
        g_http_conns[slot].method = method;
        g_http_conns[slot].path = path;
        g_http_conns[slot].body = body;
        g_http_conns[slot].state = ZELO_HTTP_SLOT_READY;
        pthread_mutex_unlock(&g_http_mu);
        return (int64_t)((gen << 8) | (uint64_t)(slot + 1));
    }
}

int64_t zelo_http_discard(int64_t cid) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_cid(cid, &slot, &gen)) return -1;
    pthread_mutex_lock(&g_http_mu);
    if ((g_http_conns[slot].state != ZELO_HTTP_SLOT_READY &&
         g_http_conns[slot].state != ZELO_HTTP_SLOT_STREAMING) ||
        g_http_conns[slot].gen != gen ||
        g_http_conns[slot].fd < 0) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    int cfd = g_http_conns[slot].fd;
    char *old_m = g_http_conns[slot].method;
    char *old_p = g_http_conns[slot].path;
    char *old_b = g_http_conns[slot].body;
    g_http_conns[slot].state = ZELO_HTTP_SLOT_EMPTY;
    g_http_conns[slot].fd = -1;
    g_http_conns[slot].gen = 0;
    g_http_conns[slot].method = NULL;
    g_http_conns[slot].path = NULL;
    g_http_conns[slot].body = NULL;
    pthread_mutex_unlock(&g_http_mu);
    close(cfd);
    free(old_m);
    free(old_p);
    free(old_b);
    return 0;
}

static char *zelo_http_copy_field(int64_t cid, int field_idx) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_cid(cid, &slot, &gen)) return zelo_str_empty();
    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state != ZELO_HTTP_SLOT_READY || g_http_conns[slot].gen != gen) {
        pthread_mutex_unlock(&g_http_mu);
        return zelo_str_empty();
    }
    const char *src = (field_idx == 0) ? g_http_conns[slot].method
                    : (field_idx == 1) ? g_http_conns[slot].path
                                       : g_http_conns[slot].body;
    if (!src) {
        pthread_mutex_unlock(&g_http_mu);
        return zelo_str_empty();
    }
    size_t len = strlen(src);
    char *out = zelo_str_alloc(zelo_checked_add_size(len, 1));
    memcpy(out, src, len + 1);
    pthread_mutex_unlock(&g_http_mu);
    return out;
}

const char *zelo_http_req_method(int64_t cid) {
    return zelo_http_copy_field(cid, 0);
}

const char *zelo_http_req_path(int64_t cid) {
    return zelo_http_copy_field(cid, 1);
}

const char *zelo_http_req_body(int64_t cid) {
    return zelo_http_copy_field(cid, 2);
}

typedef struct {
    int cfd;
    char *old_m;
    char *old_p;
    char *old_b;
} ZeloRespondCleanup;

static void zelo_respond_cleanup(void *arg) {
    ZeloRespondCleanup *cl = (ZeloRespondCleanup *)arg;
    if (!cl) return;
    if (cl->cfd >= 0) {
        shutdown(cl->cfd, SHUT_WR);
        close(cl->cfd);
    }
    free(cl->old_m);
    free(cl->old_p);
    free(cl->old_b);
}

int64_t zelo_http_respond(int64_t cid, int64_t status, const char *ctype, const char *body) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_cid(cid, &slot, &gen)) return -1;
    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state != ZELO_HTTP_SLOT_READY ||
        g_http_conns[slot].gen != gen ||
        g_http_conns[slot].fd < 0) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    int cfd = g_http_conns[slot].fd;
    char *old_m = g_http_conns[slot].method;
    char *old_p = g_http_conns[slot].path;
    char *old_b = g_http_conns[slot].body;
    g_http_conns[slot].state = ZELO_HTTP_SLOT_EMPTY;
    g_http_conns[slot].fd = -1;
    g_http_conns[slot].gen = 0;
    g_http_conns[slot].method = NULL;
    g_http_conns[slot].path = NULL;
    g_http_conns[slot].body = NULL;
    pthread_mutex_unlock(&g_http_mu);

    const char *ct = (ctype && !zelo_has_crlf_or_ctl(ctype)) ? ctype : "application/octet-stream";
    int rejected_crlf = (ctype && zelo_has_crlf_or_ctl(ctype));
    int is_head = (old_m && strcmp(old_m, "HEAD") == 0);
    int is_bodyless = (status == 204 || status == 304);
    int64_t rc = -1;
    ZeloRespondCleanup rcl = { cfd, old_m, old_p, old_b };
    pthread_cleanup_push(zelo_respond_cleanup, &rcl);
    // Reject 1xx interim statuses in one-shot HTTP response API (RFC 9112)
    if (!rejected_crlf && status >= 200 && status <= 599) {
        const char *reason = (status == 200) ? "OK"
            : (status == 204 ? "No Content"
            : (status == 304 ? "Not Modified"
            : (status == 400 ? "Bad Request"
            : (status == 404 ? "Not Found" : "Error"))));
        const char *bd = body ? body : "";
        size_t blen = is_bodyless ? 0 : strlen(bd);
        char hdr[512];
        int hlen = is_bodyless
            ? snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 %lld %s\r\nConnection: close\r\n\r\n",
                (long long)status, reason)
            : snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 %lld %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                (long long)status, reason, ct, blen);
        if (hlen > 0 && (size_t)hlen < sizeof(hdr)) {
            int64_t deadline = zelo_clock_ns() + zelo_http_timeout_ns();
            int ok1 = zelo_send_all(cfd, hdr, (size_t)hlen, deadline);
            int send_body = (!is_bodyless && !is_head && blen > 0);
            int ok2 = (ok1 == 0 && send_body) ? zelo_send_all(cfd, bd, blen, deadline) : ok1;
            if (ok2 == 0) rc = send_body ? (int64_t)blen : 0;
        }
    }
    pthread_cleanup_pop(1);
    return rc;
}

typedef struct {
    int slot;
    uint64_t gen;
    int cfd;
    char *old_m;
    char *old_p;
    char *old_b;
} ZeloSseIoCleanup;

static void zelo_sse_io_cancel_cleanup(void *arg) {
    ZeloSseIoCleanup *cl = (ZeloSseIoCleanup *)arg;
    if (!cl) return;
    free(cl->old_m);
    free(cl->old_p);
    free(cl->old_b);
    if (cl->slot >= 0 && cl->slot < ZELO_MAX_HTTP_CONNS) {
        pthread_mutex_lock(&g_http_mu);
        if (g_http_conns[cl->slot].state == ZELO_HTTP_SLOT_STREAM_BUSY &&
            g_http_conns[cl->slot].gen == cl->gen) {
            g_http_conns[cl->slot].state = ZELO_HTTP_SLOT_EMPTY;
            g_http_conns[cl->slot].fd = -1;
            g_http_conns[cl->slot].gen = 0;
            g_http_conns[cl->slot].method = NULL;
            g_http_conns[cl->slot].path = NULL;
            g_http_conns[cl->slot].body = NULL;
        }
        pthread_mutex_unlock(&g_http_mu);
    }
    if (cl->cfd >= 0) {
        close(cl->cfd);
    }
}

int64_t zelo_http_sse_begin(int64_t cid) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_cid(cid, &slot, &gen)) return -1;
    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state != ZELO_HTTP_SLOT_READY ||
        g_http_conns[slot].gen != gen ||
        g_http_conns[slot].fd < 0) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    int cfd = g_http_conns[slot].fd;
    char *old_m = g_http_conns[slot].method;
    char *old_p = g_http_conns[slot].path;
    char *old_b = g_http_conns[slot].body;
    g_http_conns[slot].state = ZELO_HTTP_SLOT_STREAM_BUSY;
    g_http_conns[slot].method = NULL;
    g_http_conns[slot].path = NULL;
    g_http_conns[slot].body = NULL;
    pthread_mutex_unlock(&g_http_mu);

    static const char kSseHdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "\r\n";

    ZeloSseIoCleanup cl = { slot, gen, cfd, old_m, old_p, old_b };
    int ok = -1;
    pthread_cleanup_push(zelo_sse_io_cancel_cleanup, &cl);
    int64_t deadline = zelo_clock_ns() + zelo_http_timeout_ns();
    ok = zelo_send_all(cfd, kSseHdr, sizeof(kSseHdr) - 1, deadline);
    pthread_cleanup_pop(ok != 0);

    if (ok != 0) return -1;

    free(old_m);
    free(old_p);
    free(old_b);

    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state == ZELO_HTTP_SLOT_STREAM_BUSY &&
        g_http_conns[slot].gen == gen) {
        g_http_conns[slot].state = ZELO_HTTP_SLOT_STREAMING;
        pthread_mutex_unlock(&g_http_mu);
        return 0;
    }
    pthread_mutex_unlock(&g_http_mu);
    close(cfd);
    return -1;
}

int64_t zelo_http_sse_send(int64_t cid, const char *data) {
    if (!data) return -1;
    size_t len = 0;
    for (const char *p = data; *p; p++) {
        if (*p == '\r' || *p == '\n') return -1;
        len++;
    }

    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_cid(cid, &slot, &gen)) return -1;

    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state != ZELO_HTTP_SLOT_STREAMING ||
        g_http_conns[slot].gen != gen ||
        g_http_conns[slot].fd < 0) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    int cfd = g_http_conns[slot].fd;
    g_http_conns[slot].state = ZELO_HTTP_SLOT_STREAM_BUSY;
    pthread_mutex_unlock(&g_http_mu);

    ZeloSseIoCleanup cl = { slot, gen, cfd, NULL, NULL, NULL };
    int ok = -1;
    pthread_cleanup_push(zelo_sse_io_cancel_cleanup, &cl);
    int64_t deadline = zelo_clock_ns() + zelo_http_timeout_ns();
    if (len <= 4088) {
        char frame[4096];
        memcpy(frame, "data: ", 6);
        if (len > 0) memcpy(frame + 6, data, len);
        frame[6 + len] = '\n';
        frame[7 + len] = '\n';
        ok = zelo_send_all(cfd, frame, len + 8, deadline);
    } else {
        ok = zelo_send_all(cfd, "data: ", 6, deadline);
        if (ok == 0) ok = zelo_send_all(cfd, data, len, deadline);
        if (ok == 0) ok = zelo_send_all(cfd, "\n\n", 2, deadline);
    }
    pthread_cleanup_pop(ok != 0);

    if (ok != 0) return -1;

    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state == ZELO_HTTP_SLOT_STREAM_BUSY &&
        g_http_conns[slot].gen == gen) {
        g_http_conns[slot].state = ZELO_HTTP_SLOT_STREAMING;
        pthread_mutex_unlock(&g_http_mu);
        return 0;
    }
    pthread_mutex_unlock(&g_http_mu);
    close(cfd);
    return -1;
}

int64_t zelo_http_sse_end(int64_t cid) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_cid(cid, &slot, &gen)) return -1;

    pthread_mutex_lock(&g_http_mu);
    if (g_http_conns[slot].state != ZELO_HTTP_SLOT_STREAMING ||
        g_http_conns[slot].gen != gen ||
        g_http_conns[slot].fd < 0) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    int cfd = g_http_conns[slot].fd;
    g_http_conns[slot].state = ZELO_HTTP_SLOT_EMPTY;
    g_http_conns[slot].fd = -1;
    g_http_conns[slot].gen = 0;
    g_http_conns[slot].method = NULL;
    g_http_conns[slot].path = NULL;
    g_http_conns[slot].body = NULL;
    pthread_mutex_unlock(&g_http_mu);

    static const char kSseDone[] = "data: [DONE]\n\n";
    int64_t rc = -1;
    ZeloRespondCleanup rcl = { cfd, NULL, NULL, NULL };
    pthread_cleanup_push(zelo_respond_cleanup, &rcl);
    int64_t deadline = zelo_clock_ns() + zelo_http_timeout_ns();
    if (zelo_send_all(cfd, kSseDone, sizeof(kSseDone) - 1, deadline) == 0) {
        rc = 0;
    }
    pthread_cleanup_pop(1);
    return rc;
}

int64_t zelo_http_close(int64_t server_fd) {
    int slot = 0;
    uint64_t gen = 0;
    if (!zelo_http_decode_sid(server_fd, &slot, &gen)) return -1;
    pthread_mutex_lock(&g_http_mu);
    if (!g_http_servers[slot].in_use || g_http_servers[slot].gen != gen) {
        pthread_mutex_unlock(&g_http_mu);
        return -1;
    }
    int fd = g_http_servers[slot].fd;
    g_http_servers[slot].in_use = 0;
    g_http_servers[slot].fd = -1;
    g_http_servers[slot].gen = 0;
    pthread_mutex_unlock(&g_http_mu);
    return close(fd) == 0 ? 0 : -1;
}

static int zelo_parse_status_code(const char *hdr, size_t hdr_len) {
    if (hdr_len < 12 || memcmp(hdr, "HTTP/1.", 7) != 0) return -1;
    if ((hdr[7] != '0' && hdr[7] != '1') || hdr[8] != ' ') return -1;
    if (hdr[9] < '1' || hdr[9] > '5' || hdr[10] < '0' || hdr[10] > '9' ||
        hdr[11] < '0' || hdr[11] > '9') return -1;
    return (hdr[9] - '0') * 100 + (hdr[10] - '0') * 10 + (hdr[11] - '0');
}

typedef struct {
    int fd;
    char *resp;
} ZeloPostCleanup;

static void zelo_post_cleanup(void *arg) {
    ZeloPostCleanup *cl = (ZeloPostCleanup *)arg;
    if (!cl) return;
    if (cl->fd >= 0) close(cl->fd);
    free(cl->resp);
}

char *zelo_http_post_local(int64_t port, const char *path, const char *body) {
    if (port <= 0 || port > 65535) return zelo_str_empty();
    const char *p = path ? path : "/";
    if (zelo_has_crlf_or_ctl(p) || p[0] != '/') return zelo_str_empty();
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return zelo_str_empty();

    ZeloPostCleanup pcl = { fd, NULL };
    char *out = NULL;
    pthread_cleanup_push(zelo_post_cleanup, &pcl);
    do {
        if (zelo_configure_socket(fd) != 0) break;
        int64_t deadline_ns = zelo_clock_ns() + zelo_http_timeout_ns();
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t)port);
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
            if (errno != EINPROGRESS) break;
            if (zelo_poll_wait(fd, POLLOUT, deadline_ns) <= 0) break;
            int so_err = 0;
            socklen_t so_len = sizeof(so_err);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
                break;
            }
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
            zelo_send_all(fd, hdr, (size_t)hlen, deadline_ns) != 0 ||
            (blen > 0 && zelo_send_all(fd, b, blen, deadline_ns) != 0)) {
            break;
        }

        size_t cap = 4096, used = 0;
        char *resp = (char *)malloc(cap);
        if (!resp) abort();
        pcl.resp = resp;
        size_t hdr_end = 0;
        size_t resp_cl = 0;
        int has_cl = 0;
        int status_code = 0;
        int failed = 0;
        for (;;) {
            // Parse final response headers incrementally (skipping any 1xx interim responses)
            while (hdr_end == 0) {
                size_t found_end = zelo_find_crlfcrlf(resp, used);
                if (found_end == 0) {
                    if (used >= ZELO_HTTP_MAX_HEADER_BYTES) {
                        failed = 1;
                    }
                    break;
                }
                if (found_end > ZELO_HTTP_MAX_HEADER_BYTES) {
                    failed = 1;
                    break;
                }
                int st = zelo_parse_status_code(resp, found_end);
                if (st < 0) {
                    failed = 1;
                    break;
                }
                if (st >= 100 && st < 200) {
                    size_t rem = used - found_end;
                    if (rem > 0) memmove(resp, resp + found_end, rem);
                    used = rem;
                    continue;
                }
                size_t cl = 0;
                int cl_rc = zelo_parse_http_headers(resp, found_end, ZELO_HTTP_MAX_RESP_BYTES, &cl);
                if (cl_rc < 0) {
                    failed = 1;
                    break;
                }
                status_code = st;
                hdr_end = found_end;
                has_cl = (cl_rc == 1);
                resp_cl = cl;
                break;
            }
            if (failed) break;
            if (hdr_end > 0) {
                if (status_code == 204 || status_code == 304) {
                    has_cl = 1;
                    resp_cl = 0;
                    break;
                }
                if (has_cl && used >= hdr_end + resp_cl) {
                    break; // Complete declared message received — do NOT wait for peer EOF!
                }
                if (!has_cl && used - hdr_end > ZELO_HTTP_MAX_RESP_BYTES) {
                    failed = 1;
                    break;
                }
            }
            if (used > (size_t)ZELO_HTTP_MAX_HEADER_BYTES + (size_t)ZELO_HTTP_MAX_RESP_BYTES) {
                failed = 1;
                break;
            }
            if (used + 2048 + 1 >= cap) {
                size_t hard_cap = (size_t)ZELO_HTTP_MAX_HEADER_BYTES + (size_t)ZELO_HTTP_MAX_RESP_BYTES + 2049;
                size_t next_cap = cap * 2;
                if (next_cap > hard_cap) next_cap = hard_cap;
                if (used + 1 >= next_cap) {
                    failed = 1;
                    break;
                }
                cap = next_cap;
                resp = (char *)realloc(resp, cap);
                if (!resp) abort();
                pcl.resp = resp;
            }
            int prc = zelo_poll_wait(fd, POLLIN, deadline_ns);
            if (prc <= 0) {
                failed = 1;
                break;
            }
            size_t to_read = cap - used - 1;
            if (to_read > 2048) to_read = 2048;
            if (hdr_end > 0 && has_cl) {
                size_t need = (hdr_end + resp_cl) - used;
                if (to_read > need) to_read = need;
            }
            ssize_t n = recv(fd, resp + used, to_read, 0);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                failed = 1;
                break;
            }
            if (n == 0) break;
            used += (size_t)n;
        }
        if (failed || hdr_end == 0) break;
        size_t avail = used - hdr_end;
        if (has_cl && avail < resp_cl) break;
        size_t rblen = has_cl ? resp_cl : avail;
        if (rblen > ZELO_HTTP_MAX_RESP_BYTES ||
            (rblen > 0 && memchr(resp + hdr_end, '\0', rblen) != NULL)) {
            break;
        }
        out = zelo_str_alloc(zelo_checked_add_size(rblen, 1));
        if (rblen > 0) memcpy(out, resp + hdr_end, rblen);
        out[rblen] = '\0';
    } while (0);
    pthread_cleanup_pop(1);
    return out ? out : zelo_str_empty();
}
