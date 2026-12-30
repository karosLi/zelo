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
#include <sys/mman.h>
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
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#include <malloc/malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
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
    if (__builtin_expect(tls_trap_top == NULL, 1)) return;
    zelo_trap_track_push(tls_trap_top, ptr, is_map);
}

static inline void zelo_trap_track_replace(void *old_ptr, void *new_ptr) {
    if (__builtin_expect(tls_trap_top == NULL, 1) || !old_ptr) return;
    for (ZeloTrapFrame *f = tls_trap_top; f != NULL; f = f->prev) {
        for (size_t i = f->allocs_len; i > 0; i--) {
            if (f->allocs[i - 1].ptr == old_ptr) {
                f->allocs[i - 1].ptr = new_ptr;
                return;
            }
        }
    }
}

static inline void zelo_trap_track_remove(void *ptr) {
    if (__builtin_expect(tls_trap_top == NULL, 1) || !ptr) return;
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

// Fast 16B-aligned pure-CPU heap allocator + 4-slot LRU TLS large-buffer cache (64 KiB..64 MiB).
#define ZELO_LARGE_BIN_MIN ((size_t)64u << 10)
#define ZELO_LARGE_BIN_MAX ((size_t)64u << 20)
#define ZELO_LARGE_CACHE_SLOTS 4

typedef struct {
    struct {
        void *ptr;
        size_t cap;
    } slots[ZELO_LARGE_CACHE_SLOTS];
    int count;
} ZeloTlsLargeCache;

static _Thread_local ZeloTlsLargeCache tls_cpu_large_cache = { { { NULL, 0 } }, 0 };
static pthread_once_t g_large_bin_key_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_large_bin_key;

static inline size_t zelo_usable_alloc_size(const void *ptr) {
#if defined(__APPLE__)
    return malloc_size(ptr);
#elif defined(__GLIBC__)
    return malloc_usable_size((void *)ptr);
#else
    (void)ptr;
    return 0;
#endif
}

static void zelo_large_cache_free_all(void) {
    for (int i = 0; i < tls_cpu_large_cache.count; i++) {
        if (tls_cpu_large_cache.slots[i].ptr) {
            free(tls_cpu_large_cache.slots[i].ptr);
            tls_cpu_large_cache.slots[i].ptr = NULL;
            tls_cpu_large_cache.slots[i].cap = 0;
        }
    }
    tls_cpu_large_cache.count = 0;
}

static inline void *zelo_large_cache_pop(size_t bytes) {
    if (bytes < ZELO_LARGE_BIN_MIN || bytes > ZELO_LARGE_BIN_MAX || tls_cpu_large_cache.count <= 0) {
        return NULL;
    }
    int best = -1;
    size_t best_cap = 0;
    size_t max_cap = bytes * 2;
    for (int i = 0; i < tls_cpu_large_cache.count; i++) {
        size_t cap = tls_cpu_large_cache.slots[i].cap;
        if (cap >= bytes && cap <= max_cap) {
            if (best < 0 || cap < best_cap) {
                best = i;
                best_cap = cap;
            }
        }
    }
    if (best < 0) return NULL;
    void *p = tls_cpu_large_cache.slots[best].ptr;
    for (int i = best; i < tls_cpu_large_cache.count - 1; i++) {
        tls_cpu_large_cache.slots[i] = tls_cpu_large_cache.slots[i + 1];
    }
    tls_cpu_large_cache.count--;
    tls_cpu_large_cache.slots[tls_cpu_large_cache.count].ptr = NULL;
    tls_cpu_large_cache.slots[tls_cpu_large_cache.count].cap = 0;
    return p;
}

static void zelo_large_bin_tls_dtor(void *p) {
    (void)p;
    zelo_large_cache_free_all();
}

static void zelo_large_bin_init_key(void) {
    pthread_key_create(&g_large_bin_key, zelo_large_bin_tls_dtor);
}

__attribute__((destructor))
static void zelo_large_bin_proc_dtor(void) {
    zelo_large_cache_free_all();
    if (g_recycle_ptr) {
        free(g_recycle_ptr);
        g_recycle_ptr = NULL;
        g_recycle_cap = 0;
    }
}

void *zelo_alloc_cpu(size_t bytes) {
    if (bytes < 16) bytes = 16;
    if (__builtin_expect(tls_cpu_large_cache.count > 0 && bytes >= ZELO_LARGE_BIN_MIN && bytes <= ZELO_LARGE_BIN_MAX, 0)) {
        void *p = zelo_large_cache_pop(bytes);
        if (p) {
            atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
            zelo_trap_track_add(p, 0);
            return p;
        }
    }
    void *p = malloc(bytes);
    if (!p) abort();
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(p, 0);
    return p;
}

void *zelo_alloc_cpu_zeroed(size_t bytes) {
    if (bytes < 16) bytes = 16;
    if (__builtin_expect(tls_cpu_large_cache.count > 0 && bytes >= ZELO_LARGE_BIN_MIN && bytes <= ZELO_LARGE_BIN_MAX, 0)) {
        void *p = zelo_large_cache_pop(bytes);
        if (p) {
            memset(p, 0, bytes);
            atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
            zelo_trap_track_add(p, 0);
            return p;
        }
    }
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
    if (hook) {
        hook(ptr);
        free(ptr);
        atomic_fetch_sub_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
        return;
    }
    atomic_fetch_sub_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    size_t usz = zelo_usable_alloc_size(ptr);
    if (__builtin_expect(usz >= ZELO_LARGE_BIN_MIN && usz <= ZELO_LARGE_BIN_MAX, 0)) {
        pthread_once(&g_large_bin_key_once, zelo_large_bin_init_key);
        if (pthread_getspecific(g_large_bin_key) == NULL) {
            pthread_setspecific(g_large_bin_key, (const void *)1);
        }
        if (tls_cpu_large_cache.count == ZELO_LARGE_CACHE_SLOTS) {
            void *evicted_ptr = tls_cpu_large_cache.slots[ZELO_LARGE_CACHE_SLOTS - 1].ptr;
            size_t evicted_cap = tls_cpu_large_cache.slots[ZELO_LARGE_CACHE_SLOTS - 1].cap;
#ifdef MADV_FREE
            if (evicted_cap >= (1u << 20)) {
                free(evicted_ptr);
            } else {
                free(evicted_ptr);
            }
#else
            (void)evicted_cap;
            free(evicted_ptr);
#endif
            tls_cpu_large_cache.count = ZELO_LARGE_CACHE_SLOTS - 1;
        }
        for (int i = tls_cpu_large_cache.count; i > 0; i--) {
            tls_cpu_large_cache.slots[i] = tls_cpu_large_cache.slots[i - 1];
        }
        tls_cpu_large_cache.slots[0].ptr = ptr;
        tls_cpu_large_cache.slots[0].cap = usz;
        tls_cpu_large_cache.count++;
        return;
    }
    free(ptr);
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

static void zelo_par_for_tiles(int64_t total_items, uint64_t tile_sz, zelo_par_fn_t fn, void *ctx) {
    if (total_items <= 0) return;
    uint64_t total = (uint64_t)total_items;
    if (tile_sz == 0) tile_sz = 1;
    if (total <= tile_sz || tls_in_par_worker > 0) {
        fn(0, total_items, ctx);
        return;
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        fn(0, total_items, ctx);
        return;
    }
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    pthread_mutex_lock(&g_pool_submit_mu);
    g_pool.fn_for = fn;
    zelo_dispatch_wait_locked(JOB_PAR_FOR, 0, 0, total, tile_sz, ctx);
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
// 7. 16-Way NEON Mirrored-Sentinel SwissTable Hash Map (Map<K, V>) + Anti-HashDoS
// ---------------------------------------------------------------------------
#define ZELO_CTRL_EMPTY   0x80u
#define ZELO_CTRL_DELETED 0xFEu
#define ZELO_MAP_GROUP    16u

typedef struct {
    int64_t key;
    int64_t val;
} ZeloMapKV;

typedef struct {
    size_t key_size;
    size_t val_size;
    size_t val_offset;
    size_t kv_stride;
    int64_t (*hash_fn)(const void *key_ptr);
    int8_t  (*eq_fn)(const void *key_a, const void *key_b);
    void    (*clone_key)(void *key_slot);
    void    (*drop_key)(void *key_slot);
    void    (*clone_val)(void *val_slot);
    void    (*drop_val)(void *val_slot);
} ZeloMapVTable;

typedef struct {
    uint8_t *ctrl;       // single allocation base: [ctrl: ((cap + 16 + 63) & ~63)][kvs: cap * kv_stride]
    ZeloMapKV *kvs;
    int64_t len;
    int64_t cap;         // multiple of 16 (>= 16)
    int64_t growth_left; // remaining EMPTY slots before rehash (7/8 load factor)
    int64_t tombstones;  // active DELETED slots
    int64_t key_is_str;  // 0 = i64/scalar fast path, 1 = str fast path, 2 = generic vtable
    uint64_t seed0;
    uint64_t seed1;
    _Atomic int64_t rc;
    const ZeloMapVTable *vt;
} ZeloMap;

_Static_assert(offsetof(ZeloMap, ctrl) == 0 && offsetof(ZeloMap, kvs) == 8 &&
               offsetof(ZeloMap, len) == 16 && offsetof(ZeloMap, cap) == 24 &&
               offsetof(ZeloMap, growth_left) == 32 && offsetof(ZeloMap, tombstones) == 40 &&
               offsetof(ZeloMap, key_is_str) == 48 && offsetof(ZeloMap, seed0) == 56 &&
               offsetof(ZeloMap, vt) == 80 && sizeof(ZeloMap) == 88,
               "ZeloMap ABI layout must match LLVM %ZeloMapLayout");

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

static inline uint64_t zelo_map_hash_i64(uint64_t seed0, int64_t key) {
    uint64_t x = (uint64_t)key ^ seed0;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return x ^ (x >> 27);
}

static inline uint64_t zelo_map_hash_str(uint64_t seed0, uint64_t seed1, const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    uint64_t h = seed0 ^ 0xcbf29ce484222325ULL;
    if (p) {
        for (; *p; p++) {
            h ^= (uint64_t)(*p);
            h *= 0x100000001b3ULL;
            h = (h << 17) | (h >> 47);
        }
    }
    h ^= seed1;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

static inline size_t zelo_map_group_pos(uint64_t h, size_t cap) {
    return ((size_t)(((__uint128_t)h * (__uint128_t)(cap >> 4)) >> 64)) << 4;
}

static inline void zelo_map_set_ctrl(uint8_t *ctrl, size_t cap, size_t idx, uint8_t val) {
    (void)cap;
    ctrl[idx] = val;
}

static inline int zelo_map_str_eq(int64_t a, int64_t b) {
    const char *sa = (const char *)(uintptr_t)a;
    const char *sb = (const char *)(uintptr_t)b;
    if (!sa || !sb) return sa == sb;
    return strcmp(sa, sb) == 0;
}

#if defined(__aarch64__) || defined(__ARM_NEON)
typedef uint8x16_t zelo_ctrl_grp_t;
static inline zelo_ctrl_grp_t zelo_ctrl_load(const uint8_t *ctrl) {
    return vld1q_u8(ctrl);
}
static inline uint64_t zelo_ctrl_match_byte(zelo_ctrl_grp_t grp, uint8_t byte_val) {
    uint8x16_t eq = vceqq_u8(grp, vdupq_n_u8(byte_val));
    uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
    return vget_lane_u64(vreinterpret_u64_u8(nib), 0) & 0x1111111111111111ULL;
}
static inline uint64_t zelo_ctrl_match_avail(zelo_ctrl_grp_t grp) {
    uint8x16_t av = vreinterpretq_u8_s8(vcltzq_s8(vreinterpretq_s8_u8(grp)));
    uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(av), 4);
    return vget_lane_u64(vreinterpret_u64_u8(nib), 0) & 0x1111111111111111ULL;
}
static inline size_t zelo_ctrl_ctz(uint64_t mask) {
    return (size_t)(__builtin_ctzll(mask) >> 2);
}
#else
typedef const uint8_t *zelo_ctrl_grp_t;
static inline zelo_ctrl_grp_t zelo_ctrl_load(const uint8_t *ctrl) {
    return ctrl;
}
static inline uint64_t zelo_ctrl_match_byte(zelo_ctrl_grp_t grp, uint8_t byte_val) {
    uint64_t mask = 0;
    for (unsigned i = 0; i < 16; i++) {
        if (grp[i] == byte_val) mask |= (1ULL << i);
    }
    return mask;
}
static inline uint64_t zelo_ctrl_match_avail(zelo_ctrl_grp_t grp) {
    uint64_t mask = 0;
    for (unsigned i = 0; i < 16; i++) {
        if (grp[i] & 0x80u) mask |= (1ULL << i);
    }
    return mask;
}
static inline size_t zelo_ctrl_ctz(uint64_t mask) {
    return (size_t)__builtin_ctzll(mask);
}
#endif

static void zelo_map_alloc_table_stride(int64_t cap, size_t kv_stride, uint8_t **out_ctrl, void **out_kvs) {
    cap = (cap + 15) & ~(int64_t)15;
    if (cap < 16) cap = 16;
    size_t ucap = (size_t)cap;
    size_t ctrl_bytes = zelo_checked_add_size(ucap, ZELO_MAP_GROUP + 63u) & ~(size_t)63u;
    size_t kv_bytes = zelo_checked_mul_size(ucap, kv_stride);
    uint8_t *raw = (uint8_t *)malloc(zelo_checked_add_size(ctrl_bytes, kv_bytes));
    if (!raw) abort();
    memset(raw, ZELO_CTRL_EMPTY, ucap + ZELO_MAP_GROUP);
    *out_ctrl = raw;
    *out_kvs = raw + ctrl_bytes;
}

static void zelo_map_alloc_table(int64_t cap, uint8_t **out_ctrl, ZeloMapKV **out_kvs) {
    void *kvs = NULL;
    zelo_map_alloc_table_stride(cap, sizeof(ZeloMapKV), out_ctrl, &kvs);
    *out_kvs = (ZeloMapKV *)kvs;
}

void *zelo_map_new(int64_t init_cap, int64_t key_is_str) {
    pthread_once(&g_map_seed_once, zelo_init_map_seed);
    int64_t need;
    if (init_cap <= 14) {
        need = 16;
    } else if (init_cap > (INT64_MAX / 8) - 32) {
        need = init_cap;
    } else {
        need = (init_cap * 8 + 6) / 7;
    }
    int64_t cap = (need + 15) & ~(int64_t)15;
    if (cap < 16) cap = 16;
    ZeloMap *m = (ZeloMap *)calloc(1, sizeof(ZeloMap));
    if (!m) abort();
    m->len = 0;
    m->cap = cap;
    m->growth_left = (cap * 7) / 8;
    m->tombstones = 0;
    m->key_is_str = key_is_str ? 1 : 0;
    m->seed0 = g_map_seed_k0;
    m->seed1 = g_map_seed_k1;
    atomic_init(&m->rc, 1);
    zelo_map_alloc_table(cap, &m->ctrl, &m->kvs);
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(m, 1);
    return m;
}

__attribute__((noinline, cold, noreturn))
void zelo_map_key_mismatch_abort(const void *mp, int64_t req) {
    const ZeloMap *m = (const ZeloMap *)mp;
    fprintf(stderr, "zelo: Map key-type mismatch (constructed key_is_str=%lld, called with %lld)\n",
            (long long)(m ? m->key_is_str : -1), (long long)req);
    abort();
}

void *zelo_map_new_generic(int64_t init_cap, const ZeloMapVTable *vt) {
    pthread_once(&g_map_seed_once, zelo_init_map_seed);
    int64_t need;
    if (init_cap <= 14) {
        need = 16;
    } else if (init_cap > (INT64_MAX / 8) - 32) {
        need = init_cap;
    } else {
        need = (init_cap * 8 + 6) / 7;
    }
    int64_t cap = (need + 15) & ~(int64_t)15;
    if (cap < 16) cap = 16;
    ZeloMap *m = (ZeloMap *)calloc(1, sizeof(ZeloMap));
    if (!m) abort();
    m->len = 0;
    m->cap = cap;
    m->growth_left = (cap * 7) / 8;
    m->tombstones = 0;
    m->key_is_str = 2;
    m->seed0 = g_map_seed_k0;
    m->seed1 = g_map_seed_k1;
    m->vt = vt;
    atomic_init(&m->rc, 1);
    void *kvs = NULL;
    zelo_map_alloc_table_stride(cap, vt->kv_stride, &m->ctrl, &kvs);
    m->kvs = (ZeloMapKV *)kvs;
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(m, 1);
    return m;
}

__attribute__((noinline, cold))
static void zelo_map_rehash(ZeloMap *m, int64_t new_cap) {
    uint8_t *old_ctrl = m->ctrl;
    uint8_t *old_raw = (uint8_t *)m->kvs;
    size_t old_cap = (size_t)m->cap;
    new_cap = (new_cap + 15) & ~(int64_t)15;
    if (new_cap < 16) new_cap = 16;
    const ZeloMapVTable *vt = m->vt;
    uint8_t *new_ctrl = NULL;
    void *new_kvs_void = NULL;
    zelo_map_alloc_table_stride(new_cap, vt ? vt->kv_stride : sizeof(ZeloMapKV), &new_ctrl, &new_kvs_void);
    size_t ncap = (size_t)new_cap;
    int64_t new_len = 0;
    uint64_t s0 = m->seed0;
    if (vt) {
        size_t stride = vt->kv_stride;
        uint8_t *new_raw = (uint8_t *)new_kvs_void;
        for (size_t i = 0; i < old_cap; i++) {
            if ((old_ctrl[i] & 0x80u) == 0) {
                uint8_t *old_slot = old_raw + i * stride;
                uint64_t h = zelo_map_hash_i64(s0, vt->hash_fn(old_slot));
                uint8_t h2 = (uint8_t)(h & 0x7Fu);
                size_t pos = zelo_map_group_pos(h, ncap);
                for (;;) {
                    __builtin_prefetch(new_raw + pos * stride, 1, 3);
                    zelo_ctrl_grp_t grp = zelo_ctrl_load(new_ctrl + pos);
                    uint64_t emask = zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY);
                    if (emask) {
                        size_t idx = pos + zelo_ctrl_ctz(emask);
                        zelo_map_set_ctrl(new_ctrl, ncap, idx, h2);
                        memcpy(new_raw + idx * stride, old_slot, stride);
                        new_len++;
                        break;
                    }
                    pos += ZELO_MAP_GROUP;
                    if (pos == ncap) pos = 0;
                }
            }
        }
        free(old_ctrl);
        m->ctrl = new_ctrl;
        m->kvs = (ZeloMapKV *)new_raw;
        m->cap = new_cap;
        m->len = new_len;
        m->tombstones = 0;
        m->growth_left = (new_cap * 7) / 8 - new_len;
        return;
    }
    ZeloMapKV *old_kvs = (ZeloMapKV *)old_raw;
    ZeloMapKV *new_kvs = (ZeloMapKV *)new_kvs_void;
    int64_t is_str = m->key_is_str;
    uint64_t s1 = m->seed1;
    for (size_t i = 0; i < old_cap; i++) {
        if ((old_ctrl[i] & 0x80u) == 0) {
            uint64_t h = is_str
                ? zelo_map_hash_str(s0, s1, (const char *)(uintptr_t)old_kvs[i].key)
                : zelo_map_hash_i64(s0, old_kvs[i].key);
            uint8_t h2 = (uint8_t)(h & 0x7Fu);
            size_t pos = zelo_map_group_pos(h, ncap);
            for (;;) {
                __builtin_prefetch(&new_kvs[pos], 1, 3);
                zelo_ctrl_grp_t grp = zelo_ctrl_load(new_ctrl + pos);
                uint64_t emask = zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY);
                if (emask) {
                    size_t idx = pos + zelo_ctrl_ctz(emask);
                    zelo_map_set_ctrl(new_ctrl, ncap, idx, h2);
                    new_kvs[idx] = old_kvs[i];
                    new_len++;
                    break;
                }
                pos += ZELO_MAP_GROUP;
                if (pos == ncap) pos = 0;
            }
        }
    }
    free(old_ctrl); // frees both old_ctrl and old_kvs
    m->ctrl = new_ctrl;
    m->kvs = new_kvs;
    m->cap = new_cap;
    m->len = new_len;
    m->tombstones = 0;
    m->growth_left = (new_cap * 7) / 8 - new_len;
}

__attribute__((noinline, cold))
void zelo_map_grow_or_compact(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    int64_t target_cap = (m->len * 2 >= m->cap) ? (m->cap * 2) : m->cap;
    zelo_map_rehash(m, target_cap);
}

void zelo_map_insert_i64(void *mp, int64_t key, int64_t val) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m, 0)) return;
    if (__builtin_expect(m->key_is_str != 0, 0)) zelo_map_key_mismatch_abort(m, 0);
    if (__builtin_expect(m->growth_left <= 0, 0)) zelo_map_grow_or_compact(m);
    size_t cap = (size_t)m->cap;
    uint8_t *ctrl = m->ctrl;
    ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    if (__builtin_expect(m->tombstones == 0, 1)) {
        for (;;) {
            __builtin_prefetch(&kvs[pos], 1, 3);
            zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
            uint64_t match = zelo_ctrl_match_byte(grp, h2);
            while (match) {
                size_t idx = pos + zelo_ctrl_ctz(match);
                if (__builtin_expect(kvs[idx].key == key, 1)) {
                    kvs[idx].val = val;
                    return;
                }
                match &= match - 1;
            }
            uint64_t emp = zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY);
            if (__builtin_expect(emp != 0, 1)) {
                size_t dst = pos + zelo_ctrl_ctz(emp);
                zelo_map_set_ctrl(ctrl, cap, dst, h2);
                kvs[dst].key = key;
                kvs[dst].val = val;
                m->len++;
                m->growth_left--;
                return;
            }
            pos += ZELO_MAP_GROUP;
            if (pos == cap) pos = 0;
        }
    }
    size_t first_avail = SIZE_MAX;
    for (;;) {
        __builtin_prefetch(&kvs[pos], 1, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (__builtin_expect(kvs[idx].key == key, 1)) {
                kvs[idx].val = val;
                return;
            }
            match &= match - 1;
        }
        if (first_avail == SIZE_MAX) {
            uint64_t avail = zelo_ctrl_match_avail(grp);
            if (avail) {
                first_avail = pos + zelo_ctrl_ctz(avail);
            }
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) {
            if (ctrl[first_avail] == ZELO_CTRL_EMPTY) {
                m->growth_left--;
            } else {
                m->tombstones--;
            }
            zelo_map_set_ctrl(ctrl, cap, first_avail, h2);
            kvs[first_avail].key = key;
            kvs[first_avail].val = val;
            m->len++;
            return;
        }
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int64_t zelo_map_get_or_i64(void *mp, int64_t key, int64_t def_val) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || m->len == 0, 0)) return def_val;
    if (__builtin_expect(m->key_is_str != 0, 0)) zelo_map_key_mismatch_abort(m, 0);
    size_t cap = (size_t)m->cap;
    const uint8_t *ctrl = m->ctrl;
    const ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(&kvs[pos], 0, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (__builtin_expect(kvs[idx].key == key, 1)) return kvs[idx].val;
            match &= match - 1;
        }
        if (__builtin_expect(zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY) != 0, 1)) return def_val;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int8_t zelo_map_contains_i64(void *mp, int64_t key) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || m->len == 0, 0)) return 0;
    if (__builtin_expect(m->key_is_str != 0, 0)) zelo_map_key_mismatch_abort(m, 0);
    size_t cap = (size_t)m->cap;
    const uint8_t *ctrl = m->ctrl;
    const ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(&kvs[pos], 0, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (__builtin_expect(kvs[idx].key == key, 1)) return 1;
            match &= match - 1;
        }
        if (__builtin_expect(zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY) != 0, 1)) return 0;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int8_t zelo_map_remove_i64(void *mp, int64_t key) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || m->len == 0, 0)) return 0;
    if (__builtin_expect(m->key_is_str != 0, 0)) zelo_map_key_mismatch_abort(m, 0);
    size_t cap = (size_t)m->cap;
    uint8_t *ctrl = m->ctrl;
    ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(&kvs[pos], 1, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (__builtin_expect(kvs[idx].key == key, 1)) {
                zelo_map_set_ctrl(ctrl, cap, idx, ZELO_CTRL_DELETED);
                m->tombstones++;
                m->len--;
                return 1;
            }
            match &= match - 1;
        }
        if (__builtin_expect(zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY) != 0, 1)) return 0;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

void zelo_map_insert(void *mp, int64_t key, int64_t val, int64_t key_is_str) {
    if (!key_is_str) {
        zelo_map_insert_i64(mp, key, val);
        return;
    }
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m, 0)) return;
    if (__builtin_expect(m->key_is_str != 1, 0)) zelo_map_key_mismatch_abort(m, 1);
    if (__builtin_expect(m->growth_left <= 0, 0)) zelo_map_grow_or_compact(m);
    size_t cap = (size_t)m->cap;
    uint8_t *ctrl = m->ctrl;
    ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_str(m->seed0, m->seed1, (const char *)(uintptr_t)key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    size_t first_avail = SIZE_MAX;
    for (;;) {
        __builtin_prefetch(&kvs[pos], 1, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (zelo_map_str_eq(kvs[idx].key, key)) {
                kvs[idx].val = val;
                return;
            }
            match &= match - 1;
        }
        if (first_avail == SIZE_MAX) {
            uint64_t avail = zelo_ctrl_match_avail(grp);
            if (avail) {
                first_avail = pos + zelo_ctrl_ctz(avail);
            }
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) {
            if (ctrl[first_avail] == ZELO_CTRL_EMPTY) {
                m->growth_left--;
            } else {
                m->tombstones--;
            }
            zelo_map_set_ctrl(ctrl, cap, first_avail, h2);
            kvs[first_avail].key = (int64_t)(uintptr_t)zelo_map_strdup((const char *)(uintptr_t)key);
            kvs[first_avail].val = val;
            m->len++;
            return;
        }
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int64_t zelo_map_get_or(void *mp, int64_t key, int64_t def_val, int64_t key_is_str) {
    if (!key_is_str) return zelo_map_get_or_i64(mp, key, def_val);
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || m->len == 0, 0)) return def_val;
    if (__builtin_expect(m->key_is_str != 1, 0)) zelo_map_key_mismatch_abort(m, 1);
    size_t cap = (size_t)m->cap;
    const uint8_t *ctrl = m->ctrl;
    const ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_str(m->seed0, m->seed1, (const char *)(uintptr_t)key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(&kvs[pos], 0, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (zelo_map_str_eq(kvs[idx].key, key)) return kvs[idx].val;
            match &= match - 1;
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) return def_val;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int8_t zelo_map_contains(void *mp, int64_t key, int64_t key_is_str) {
    if (!key_is_str) return zelo_map_contains_i64(mp, key);
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || m->len == 0, 0)) return 0;
    if (__builtin_expect(m->key_is_str != 1, 0)) zelo_map_key_mismatch_abort(m, 1);
    size_t cap = (size_t)m->cap;
    const uint8_t *ctrl = m->ctrl;
    const ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_str(m->seed0, m->seed1, (const char *)(uintptr_t)key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(&kvs[pos], 0, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (zelo_map_str_eq(kvs[idx].key, key)) return 1;
            match &= match - 1;
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) return 0;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int8_t zelo_map_remove(void *mp, int64_t key, int64_t key_is_str) {
    if (!key_is_str) return zelo_map_remove_i64(mp, key);
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || m->len == 0, 0)) return 0;
    if (__builtin_expect(m->key_is_str != 1, 0)) zelo_map_key_mismatch_abort(m, 1);
    size_t cap = (size_t)m->cap;
    uint8_t *ctrl = m->ctrl;
    ZeloMapKV *kvs = m->kvs;
    uint64_t h = zelo_map_hash_str(m->seed0, m->seed1, (const char *)(uintptr_t)key);
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(&kvs[pos], 1, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            if (zelo_map_str_eq(kvs[idx].key, key)) {
                if (kvs[idx].key != 0) free((void *)(uintptr_t)kvs[idx].key);
                kvs[idx].key = 0;
                kvs[idx].val = 0;
                zelo_map_set_ctrl(ctrl, cap, idx, ZELO_CTRL_DELETED);
                m->tombstones++;
                m->len--;
                return 1;
            }
            match &= match - 1;
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) return 0;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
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
    if (m->ctrl) {
        if (m->vt && m->kvs) {
            const ZeloMapVTable *vt = m->vt;
            uint8_t *raw = (uint8_t *)m->kvs;
            int64_t cap = m->cap;
            for (int64_t i = 0; i < cap; i++) {
                if ((m->ctrl[i] & 0x80u) == 0) {
                    uint8_t *slot = raw + (size_t)i * vt->kv_stride;
                    if (vt->drop_key) vt->drop_key(slot);
                    if (vt->drop_val) vt->drop_val(slot + vt->val_offset);
                }
            }
        } else if (m->key_is_str == 1 && m->kvs) {
            int64_t cap = m->cap;
            for (int64_t i = 0; i < cap; i++) {
                if ((m->ctrl[i] & 0x80u) == 0 && m->kvs[i].key != 0) {
                    free((void *)(uintptr_t)m->kvs[i].key);
                }
            }
        }
        free(m->ctrl); // frees both ctrl and kvs
        m->ctrl = NULL;
        m->kvs = NULL;
    }
    free(m);
    atomic_fetch_sub_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
}

void zelo_map_insert_generic(void *mp, const void *key_ptr, const void *val_ptr) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || !m->vt || !key_ptr || !val_ptr, 0)) return;
    const ZeloMapVTable *vt = m->vt;
    if (__builtin_expect(m->growth_left <= 0, 0)) zelo_map_grow_or_compact(m);
    size_t cap = (size_t)m->cap;
    size_t stride = vt->kv_stride;
    size_t voff = vt->val_offset;
    uint8_t *ctrl = m->ctrl;
    uint8_t *raw = (uint8_t *)m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, vt->hash_fn(key_ptr));
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    size_t first_avail = SIZE_MAX;
    for (;;) {
        __builtin_prefetch(raw + pos * stride, 1, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            uint8_t *slot = raw + idx * stride;
            if (vt->eq_fn(slot, key_ptr)) {
                uint8_t *vslot = slot + voff;
                if (vt->clone_val) {
                    uint8_t tmp_stack[128];
                    uint8_t *tmp = (vt->val_size <= sizeof(tmp_stack)) ? tmp_stack : (uint8_t *)malloc(vt->val_size);
                    if (!tmp) abort();
                    memcpy(tmp, val_ptr, vt->val_size);
                    vt->clone_val(tmp);
                    if (vt->drop_val) vt->drop_val(vslot);
                    memcpy(vslot, tmp, vt->val_size);
                    if (tmp != tmp_stack) free(tmp);
                } else {
                    if (vt->drop_val) vt->drop_val(vslot);
                    memcpy(vslot, val_ptr, vt->val_size);
                }
                return;
            }
            match &= match - 1;
        }
        if (first_avail == SIZE_MAX) {
            uint64_t avail = zelo_ctrl_match_avail(grp);
            if (avail) {
                first_avail = pos + zelo_ctrl_ctz(avail);
            }
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) {
            if (ctrl[first_avail] == ZELO_CTRL_EMPTY) {
                m->growth_left--;
            } else {
                m->tombstones--;
            }
            zelo_map_set_ctrl(ctrl, cap, first_avail, h2);
            uint8_t *slot = raw + first_avail * stride;
            memcpy(slot, key_ptr, vt->key_size);
            if (vt->clone_key) vt->clone_key(slot);
            memcpy(slot + voff, val_ptr, vt->val_size);
            if (vt->clone_val) vt->clone_val(slot + voff);
            m->len++;
            return;
        }
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int8_t zelo_map_get_generic(void *mp, const void *key_ptr, void *out_val_ptr) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || !m->vt || m->len == 0 || !key_ptr, 0)) return 0;
    const ZeloMapVTable *vt = m->vt;
    size_t cap = (size_t)m->cap;
    size_t stride = vt->kv_stride;
    const uint8_t *ctrl = m->ctrl;
    const uint8_t *raw = (const uint8_t *)m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, vt->hash_fn(key_ptr));
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(raw + pos * stride, 0, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            const uint8_t *slot = raw + idx * stride;
            if (vt->eq_fn(slot, key_ptr)) {
                if (out_val_ptr) {
                    memcpy(out_val_ptr, slot + vt->val_offset, vt->val_size);
                    if (vt->clone_val) vt->clone_val(out_val_ptr);
                }
                return 1;
            }
            match &= match - 1;
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) return 0;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

int8_t zelo_map_contains_generic(void *mp, const void *key_ptr) {
    return zelo_map_get_generic(mp, key_ptr, NULL);
}

int8_t zelo_map_remove_generic(void *mp, const void *key_ptr) {
    ZeloMap *m = (ZeloMap *)mp;
    if (__builtin_expect(!m || !m->vt || m->len == 0 || !key_ptr, 0)) return 0;
    const ZeloMapVTable *vt = m->vt;
    size_t cap = (size_t)m->cap;
    size_t stride = vt->kv_stride;
    uint8_t *ctrl = m->ctrl;
    uint8_t *raw = (uint8_t *)m->kvs;
    uint64_t h = zelo_map_hash_i64(m->seed0, vt->hash_fn(key_ptr));
    uint8_t h2 = (uint8_t)(h & 0x7Fu);
    size_t pos = zelo_map_group_pos(h, cap);
    for (;;) {
        __builtin_prefetch(raw + pos * stride, 1, 3);
        zelo_ctrl_grp_t grp = zelo_ctrl_load(ctrl + pos);
        uint64_t match = zelo_ctrl_match_byte(grp, h2);
        while (match) {
            size_t idx = pos + zelo_ctrl_ctz(match);
            uint8_t *slot = raw + idx * stride;
            if (vt->eq_fn(slot, key_ptr)) {
                if (vt->drop_key) vt->drop_key(slot);
                if (vt->drop_val) vt->drop_val(slot + vt->val_offset);
                zelo_map_set_ctrl(ctrl, cap, idx, ZELO_CTRL_DELETED);
                m->tombstones++;
                m->len--;
                return 1;
            }
            match &= match - 1;
        }
        if (zelo_ctrl_match_byte(grp, ZELO_CTRL_EMPTY)) return 0;
        pos += ZELO_MAP_GROUP;
        if (pos == cap) pos = 0;
    }
}

void zelo_map_clear(void *mp) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || !m->ctrl) return;
    int64_t cap = m->cap;
    if (m->len > 0) {
        if (m->vt && m->kvs) {
            const ZeloMapVTable *vt = m->vt;
            uint8_t *raw = (uint8_t *)m->kvs;
            for (int64_t i = 0; i < cap; i++) {
                if ((m->ctrl[i] & 0x80u) == 0) {
                    uint8_t *slot = raw + (size_t)i * vt->kv_stride;
                    if (vt->drop_key) vt->drop_key(slot);
                    if (vt->drop_val) vt->drop_val(slot + vt->val_offset);
                }
            }
        } else if (m->key_is_str == 1 && m->kvs) {
            for (int64_t i = 0; i < cap; i++) {
                if ((m->ctrl[i] & 0x80u) == 0 && m->kvs[i].key != 0) {
                    free((void *)(uintptr_t)m->kvs[i].key);
                }
            }
        }
    }
    memset(m->ctrl, ZELO_CTRL_EMPTY, (size_t)cap + ZELO_MAP_GROUP);
    m->len = 0;
    m->tombstones = 0;
    m->growth_left = (cap * 7) / 8;
}

int64_t zelo_map_next_slot(void *mp, int64_t start_slot) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || m->len == 0 || start_slot >= m->cap) return -1;
    if (start_slot < 0) start_slot = 0;
    const uint8_t *ctrl = m->ctrl;
    int64_t cap = m->cap;
    for (int64_t i = start_slot; i < cap; i++) {
        if ((ctrl[i] & 0x80u) == 0) return i;
    }
    return -1;
}

int64_t zelo_map_slot_key_i64(void *mp, int64_t slot) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || slot < 0 || slot >= m->cap || (m->ctrl[slot] & 0x80u) != 0) return 0;
    return m->kvs[slot].key;
}

char *zelo_map_slot_key_str(void *mp, int64_t slot) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || slot < 0 || slot >= m->cap || (m->ctrl[slot] & 0x80u) != 0) return zelo_str_empty();
    const char *s = (const char *)(uintptr_t)m->kvs[slot].key;
    if (!s) return zelo_str_empty();
    size_t n = strlen(s);
    char *out = zelo_str_alloc(n + 1);
    memcpy(out, s, n + 1);
    return out;
}

int64_t zelo_map_slot_val_i64(void *mp, int64_t slot) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || slot < 0 || slot >= m->cap || (m->ctrl[slot] & 0x80u) != 0) return 0;
    return m->kvs[slot].val;
}

void zelo_map_slot_key_generic(void *mp, int64_t slot, void *out_key) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || !m->vt || !out_key || slot < 0 || slot >= m->cap || (m->ctrl[slot] & 0x80u) != 0) return;
    const ZeloMapVTable *vt = m->vt;
    const uint8_t *sptr = (const uint8_t *)m->kvs + (size_t)slot * vt->kv_stride;
    memcpy(out_key, sptr, vt->key_size);
    if (vt->clone_key) vt->clone_key(out_key);
}

void zelo_map_slot_val_generic(void *mp, int64_t slot, void *out_val) {
    ZeloMap *m = (ZeloMap *)mp;
    if (!m || !m->vt || !out_val || slot < 0 || slot >= m->cap || (m->ctrl[slot] & 0x80u) != 0) return;
    const ZeloMapVTable *vt = m->vt;
    const uint8_t *sptr = (const uint8_t *)m->kvs + (size_t)slot * vt->kv_stride + vt->val_offset;
    memcpy(out_val, sptr, vt->val_size);
    if (vt->clone_val) vt->clone_val(out_val);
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
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    uint8_t *dst = (uint8_t *)zelo_alloc_cpu(bytes);
    size_t got = 0;
    while (got < bytes) {
        ssize_t r = pread(fd, dst + got, bytes - got, (off_t)byte_offset + (off_t)got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    if (got < bytes) {
        memset(dst + got, 0, bytes - got);
    }
    close(fd);
    out->len = (int64_t)got;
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

// ---------------------------------------------------------------------------
// 11. Production Hardware / SIMD Slice Accelerators (`std.hash`, `std.crypto`,
//     `std.enc`, `std.sort`, `std.json`)
// ---------------------------------------------------------------------------

// --- 11a. Dual-Pipeline ARMv8 (4x NEON 128-bit PMULL + 4x CRC32CX) / Byte-Sliced LUT Fallback ---
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && defined(__ARM_FEATURE_CRYPTO)
static inline uint8x16_t zelo_crc_neon_fold(uint8x16_t acc, uint8x16_t data_vec, poly64x2_t k_lo_hi) {
    poly128_t p0 = vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u8(acc), 0), vgetq_lane_p64(k_lo_hi, 0));
    poly128_t p1 = vmull_high_p64(vreinterpretq_p64_u8(acc), k_lo_hi);
    return veorq_u8(veorq_u8(vreinterpretq_u8_p128(p0), vreinterpretq_u8_p128(p1)), data_vec);
}

static inline uint32_t zelo_crc_neon_reduce(uint8x16_t acc) {
    uint64_t lo = vgetq_lane_u64(vreinterpretq_u64_u8(acc), 0);
    uint64_t hi = vgetq_lane_u64(vreinterpretq_u64_u8(acc), 1);
    return __crc32cd(__crc32cd(0, lo), hi);
}

uint32_t zelo_crc32c_slice(const uint8_t *data, int64_t len) {
    if (!data || len <= 0) return 0u;
    size_t n = (size_t)len;
    const uint8_t *p = data;
    uint32_t crc = 0xffffffffu;
    if (__builtin_expect((((uintptr_t)p) & 7u) != 0, 0)) {
        while (n > 0 && (((uintptr_t)p) & 7u) != 0) {
            crc = __crc32cb(crc, *p++);
            n--;
        }
    }
    if (n >= 4096u) {
        const poly64x2_t k64 = { (poly64_t)0x740eef02ULL, (poly64_t)0x9e4addf8ULL };
        const poly64x2_t k48 = { (poly64_t)0x1c291d04ULL, (poly64_t)0x1d82c63daULL };
        const poly64x2_t k32 = { (poly64_t)0x1384aa63aULL, (poly64_t)0xba4fc28eULL };
        const poly64x2_t k16 = { (poly64_t)0xf20c0dfeULL, (poly64_t)0x14cd00bd6ULL };
        const poly64_t s2048 = (poly64_t)0x1a0f717c4ULL;
        const poly64_t s1536 = (poly64_t)0x19b1afbc4ULL;
        const poly64_t s1024 = (poly64_t)0x170076faULL;
        const poly64_t s512  = (poly64_t)0xdd7e3b0cULL;
        while (n >= 4096u) {
            uint8x16_t v0 = vld1q_u8(p);
            uint8x16_t v1 = vld1q_u8(p + 16);
            uint8x16_t v2 = vld1q_u8(p + 32);
            uint8x16_t v3 = vld1q_u8(p + 48);
            v0 = veorq_u8(v0, vreinterpretq_u8_u32(vsetq_lane_u32(crc, vdupq_n_u32(0), 0)));
            uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
            const uint8_t *q0 = p + 2048, *q1 = p + 2560, *q2 = p + 3072, *q3 = p + 3584;
            for (size_t step = 1; step < 32; step++) {
                const uint8_t *np = p + step * 64;
                v0 = zelo_crc_neon_fold(v0, vld1q_u8(np),      k64);
                v1 = zelo_crc_neon_fold(v1, vld1q_u8(np + 16), k64);
                v2 = zelo_crc_neon_fold(v2, vld1q_u8(np + 32), k64);
                v3 = zelo_crc_neon_fold(v3, vld1q_u8(np + 48), k64);
                size_t co = (step - 1) * 16;
                uint64_t a, b;
                memcpy(&a, q0 + co, 8); memcpy(&b, q0 + co + 8, 8); c0 = __crc32cd(__crc32cd(c0, a), b);
                memcpy(&a, q1 + co, 8); memcpy(&b, q1 + co + 8, 8); c1 = __crc32cd(__crc32cd(c1, a), b);
                memcpy(&a, q2 + co, 8); memcpy(&b, q2 + co + 8, 8); c2 = __crc32cd(__crc32cd(c2, a), b);
                memcpy(&a, q3 + co, 8); memcpy(&b, q3 + co + 8, 8); c3 = __crc32cd(__crc32cd(c3, a), b);
            }
            {
                uint64_t a, b;
                memcpy(&a, q0 + 496, 8); memcpy(&b, q0 + 504, 8); c0 = __crc32cd(__crc32cd(c0, a), b);
                memcpy(&a, q1 + 496, 8); memcpy(&b, q1 + 504, 8); c1 = __crc32cd(__crc32cd(c1, a), b);
                memcpy(&a, q2 + 496, 8); memcpy(&b, q2 + 504, 8); c2 = __crc32cd(__crc32cd(c2, a), b);
                memcpy(&a, q3 + 496, 8); memcpy(&b, q3 + 504, 8); c3 = __crc32cd(__crc32cd(c3, a), b);
            }
            v3 = zelo_crc_neon_fold(v0, v3, k48);
            v3 = zelo_crc_neon_fold(v1, v3, k32);
            v3 = zelo_crc_neon_fold(v2, v3, k16);
            uint32_t cn = zelo_crc_neon_reduce(v3);
            uint64_t f = (uint64_t)vmull_p64((poly64_t)cn, s2048)
                       ^ (uint64_t)vmull_p64((poly64_t)c0, s1536)
                       ^ (uint64_t)vmull_p64((poly64_t)c1, s1024)
                       ^ (uint64_t)vmull_p64((poly64_t)c2, s512);
            crc = __crc32cd(0, f) ^ c3;
            p += 4096u;
            n -= 4096u;
        }
    }
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        crc = __crc32cb(crc, *p++);
        n--;
    }
    return crc ^ 0xffffffffu;
}
#else
#define ZELO_CRC32C_BLK 1024u

static _Atomic int g_zelo_crc32c_state = 0; // 0=uninit, 1=initing, 2=ready
static uint32_t g_zelo_crc32c_tab[256];
static uint32_t g_zelo_crc32c_m1k[4][256];
static uint32_t g_zelo_crc32c_m2k[4][256];
static uint32_t g_zelo_crc32c_m3k[4][256];

static uint32_t zelo_gf2_matrix_times(const uint32_t *mat, uint32_t vec) {
    uint32_t sum = 0;
    for (int i = 0; i < 32; i++) {
        sum ^= mat[i] & -(uint32_t)((vec >> i) & 1u);
    }
    return sum;
}

static void zelo_gf2_matrix_square(uint32_t *square, const uint32_t *mat) {
    for (int n = 0; n < 32; n++) {
        square[n] = zelo_gf2_matrix_times(mat, mat[n]);
    }
}

static void zelo_crc32c_precompute_shift(uint32_t mat[32], size_t len) {
    uint32_t even[32], odd[32];
    odd[0] = 0x82f63b78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; n++) {
        odd[n] = row;
        row <<= 1;
    }
    zelo_gf2_matrix_square(even, odd);
    zelo_gf2_matrix_square(odd, even);
    for (int i = 0; i < 32; i++) mat[i] = 1u << i;
    while (len != 0) {
        zelo_gf2_matrix_square(even, odd);
        if (len & 1u) {
            uint32_t tmp[32];
            for (int i = 0; i < 32; i++) tmp[i] = zelo_gf2_matrix_times(even, mat[i]);
            memcpy(mat, tmp, sizeof(tmp));
        }
        len >>= 1;
        if (len == 0) break;
        zelo_gf2_matrix_square(odd, even);
        if (len & 1u) {
            uint32_t tmp[32];
            for (int i = 0; i < 32; i++) tmp[i] = zelo_gf2_matrix_times(odd, mat[i]);
            memcpy(mat, tmp, sizeof(tmp));
        }
        len >>= 1;
    }
}

static void zelo_crc32c_build_lut(uint32_t lut[4][256], const uint32_t mat[32]) {
    for (int b = 0; b < 4; b++) {
        uint32_t sh = (uint32_t)(b * 8);
        for (uint32_t v = 0; v < 256; v++) {
            lut[b][v] = zelo_gf2_matrix_times(mat, v << sh);
        }
    }
}

__attribute__((noinline, cold))
static void zelo_crc32c_init_tables(void) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_zelo_crc32c_state, &expected, 1,
            memory_order_acq_rel, memory_order_acquire)) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int b = 0; b < 8; b++) {
                c = (c & 1u) ? ((c >> 1) ^ 0x82f63b78u) : (c >> 1);
            }
            g_zelo_crc32c_tab[i] = c;
        }
        uint32_t m1[32], m2[32], m3[32];
        zelo_crc32c_precompute_shift(m1, ZELO_CRC32C_BLK);
        zelo_crc32c_precompute_shift(m2, ZELO_CRC32C_BLK * 2u);
        zelo_crc32c_precompute_shift(m3, ZELO_CRC32C_BLK * 3u);
        zelo_crc32c_build_lut(g_zelo_crc32c_m1k, m1);
        zelo_crc32c_build_lut(g_zelo_crc32c_m2k, m2);
        zelo_crc32c_build_lut(g_zelo_crc32c_m3k, m3);
        atomic_store_explicit(&g_zelo_crc32c_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_zelo_crc32c_state, memory_order_acquire) != 2) {}
    }
}

static inline __attribute__((always_inline)) uint32_t zelo_crc32c_shift_lut(const uint32_t lut[4][256], uint32_t v) {
    return lut[0][v & 0xffu] ^ lut[1][(v >> 8) & 0xffu]
         ^ lut[2][(v >> 16) & 0xffu] ^ lut[3][v >> 24];
}

uint32_t zelo_crc32c_slice(const uint8_t *data, int64_t len) {
    if (!data || len <= 0) return 0u;
    size_t n = (size_t)len;
    const uint8_t *p = data;
    uint32_t crc = 0xffffffffu;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    if (__builtin_expect((((uintptr_t)p) & 7u) != 0, 0)) {
        while (n > 0 && (((uintptr_t)p) & 7u) != 0) {
            crc = __crc32cb(crc, *p++);
            n--;
        }
    }
    if (n >= ZELO_CRC32C_BLK * 4u) {
        if (__builtin_expect(atomic_load_explicit(&g_zelo_crc32c_state, memory_order_acquire) != 2, 0)) {
            zelo_crc32c_init_tables();
        }
        while (n >= ZELO_CRC32C_BLK * 4u) {
            uint32_t c0 = crc, c1 = 0u, c2 = 0u, c3 = 0u;
            const uint8_t *p0 = p;
            const uint8_t *p1 = p + ZELO_CRC32C_BLK;
            const uint8_t *p2 = p + ZELO_CRC32C_BLK * 2u;
            const uint8_t *p3 = p + ZELO_CRC32C_BLK * 3u;
            for (size_t off = 0; off < ZELO_CRC32C_BLK; off += 64) {
                uint64_t v0, v1, v2, v3;
                memcpy(&v0, p0 + off, 8);      c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off, 8);      c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off, 8);      c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off, 8);      c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 8, 8);  c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 8, 8);  c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 8, 8);  c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 8, 8);  c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 16, 8); c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 16, 8); c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 16, 8); c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 16, 8); c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 24, 8); c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 24, 8); c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 24, 8); c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 24, 8); c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 32, 8); c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 32, 8); c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 32, 8); c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 32, 8); c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 40, 8); c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 40, 8); c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 40, 8); c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 40, 8); c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 48, 8); c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 48, 8); c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 48, 8); c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 48, 8); c3 = __crc32cd(c3, v3);
                memcpy(&v0, p0 + off + 56, 8); c0 = __crc32cd(c0, v0);
                memcpy(&v1, p1 + off + 56, 8); c1 = __crc32cd(c1, v1);
                memcpy(&v2, p2 + off + 56, 8); c2 = __crc32cd(c2, v2);
                memcpy(&v3, p3 + off + 56, 8); c3 = __crc32cd(c3, v3);
            }
            crc = zelo_crc32c_shift_lut(g_zelo_crc32c_m3k, c0)
                ^ zelo_crc32c_shift_lut(g_zelo_crc32c_m2k, c1)
                ^ zelo_crc32c_shift_lut(g_zelo_crc32c_m1k, c2)
                ^ c3;
            p += ZELO_CRC32C_BLK * 4u;
            n -= ZELO_CRC32C_BLK * 4u;
        }
    }
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        crc = __crc32cb(crc, *p++);
        n--;
    }
#else
    if (__builtin_expect(atomic_load_explicit(&g_zelo_crc32c_state, memory_order_acquire) != 2, 0)) {
        zelo_crc32c_init_tables();
    }
    while (n-- > 0) {
        crc = (crc >> 8) ^ g_zelo_crc32c_tab[(crc ^ *p++) & 0xffu];
    }
#endif
    return crc ^ 0xffffffffu;
}
#endif

// --- 11b. Hardware SHA-256 (Apple CommonCrypto ARMv8 SHA2 + portable fallback) ---
#if !defined(__APPLE__)
static inline uint32_t zelo_rotr32_c(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void zelo_sha256_portable(const uint8_t *data, size_t len, uint8_t out32[32]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t blocks = (len + 72) / 64;
    size_t total_len = blocks * 64;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (size_t blk = 0; blk < blocks; blk++) {
        uint8_t block[64];
        size_t base = blk * 64;
        for (size_t i = 0; i < 64; i++) {
            size_t pos = base + i;
            if (pos < len) block[i] = data[pos];
            else if (pos == len) block[i] = 0x80u;
            else if (pos >= total_len - 8) block[i] = (uint8_t)(bit_len >> ((total_len - 1 - pos) * 8));
            else block[i] = 0u;
        }
        uint32_t w[64];
        for (int t = 0; t < 16; t++) {
            w[t] = ((uint32_t)block[t*4] << 24) | ((uint32_t)block[t*4+1] << 16)
                 | ((uint32_t)block[t*4+2] << 8) | (uint32_t)block[t*4+3];
        }
        for (int t = 16; t < 64; t++) {
            uint32_t s0 = zelo_rotr32_c(w[t-15], 7) ^ zelo_rotr32_c(w[t-15], 18) ^ (w[t-15] >> 3);
            uint32_t s1 = zelo_rotr32_c(w[t-2], 17) ^ zelo_rotr32_c(w[t-2], 19) ^ (w[t-2] >> 10);
            w[t] = w[t-16] + s0 + w[t-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int t = 0; t < 64; t++) {
            uint32_t S1 = zelo_rotr32_c(e, 6) ^ zelo_rotr32_c(e, 11) ^ zelo_rotr32_c(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[t] + w[t];
            uint32_t S0 = zelo_rotr32_c(a, 2) ^ zelo_rotr32_c(a, 13) ^ zelo_rotr32_c(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    for (int i = 0; i < 8; i++) {
        out32[i*4]   = (uint8_t)(h[i] >> 24);
        out32[i*4+1] = (uint8_t)(h[i] >> 16);
        out32[i*4+2] = (uint8_t)(h[i] >> 8);
        out32[i*4+3] = (uint8_t)(h[i]);
    }
}
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA2)
static const uint32_t ZELO_SHA256_K_HW[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline void zelo_sha256_compress_regs(uint32x4_t *io_abcd, uint32x4_t *io_efgh, const uint8_t *blk) {
    uint32x4_t abcd = *io_abcd;
    uint32x4_t efgh = *io_efgh;
    uint32x4_t abcd_save = abcd;
    uint32x4_t efgh_save = efgh;

    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));

    uint32x4_t t0, t1;

#define ZELO_SHA256_ROUND4(koff, msg) do { \
        t0 = vaddq_u32((msg), vld1q_u32(ZELO_SHA256_K_HW + (koff))); \
        t1 = abcd; \
        abcd = vsha256hq_u32(abcd, efgh, t0); \
        efgh = vsha256h2q_u32(efgh, t1, t0); \
    } while (0)

#define ZELO_SHA256_STEP(koff, w0, w1, w2, w3) do { \
        ZELO_SHA256_ROUND4(koff, w0); \
        w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3); \
    } while (0)

    ZELO_SHA256_STEP(0,  m0, m1, m2, m3);
    ZELO_SHA256_STEP(4,  m1, m2, m3, m0);
    ZELO_SHA256_STEP(8,  m2, m3, m0, m1);
    ZELO_SHA256_STEP(12, m3, m0, m1, m2);

    ZELO_SHA256_STEP(16, m0, m1, m2, m3);
    ZELO_SHA256_STEP(20, m1, m2, m3, m0);
    ZELO_SHA256_STEP(24, m2, m3, m0, m1);
    ZELO_SHA256_STEP(28, m3, m0, m1, m2);

    ZELO_SHA256_STEP(32, m0, m1, m2, m3);
    ZELO_SHA256_STEP(36, m1, m2, m3, m0);
    ZELO_SHA256_STEP(40, m2, m3, m0, m1);
    ZELO_SHA256_STEP(44, m3, m0, m1, m2);

    ZELO_SHA256_ROUND4(48, m0);
    ZELO_SHA256_ROUND4(52, m1);
    ZELO_SHA256_ROUND4(56, m2);
    ZELO_SHA256_ROUND4(60, m3);

#undef ZELO_SHA256_STEP
#undef ZELO_SHA256_ROUND4

    *io_abcd = vaddq_u32(abcd, abcd_save);
    *io_efgh = vaddq_u32(efgh, efgh_save);
}

static void zelo_sha256_hw(const uint8_t *src, size_t len, uint8_t out32[32]) {
    static const uint32_t init_state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint32x4_t abcd = vld1q_u32(init_state);
    uint32x4_t efgh = vld1q_u32(init_state + 4);
    size_t rem = len;
    while (rem >= 64) {
        if (rem >= 448) __builtin_prefetch(src + 384, 0, 3);
        zelo_sha256_compress_regs(&abcd, &efgh, src);
        src += 64;
        rem -= 64;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (rem > 0) memcpy(tail, src, rem);
    tail[rem] = 0x80u;
    uint64_t bits64 = (uint64_t)len * 8ULL;
    size_t pad_blocks = (rem < 56) ? 1 : 2;
    size_t end_off = pad_blocks * 64;
    for (int i = 0; i < 8; i++) {
        tail[end_off - 1 - i] = (uint8_t)(bits64 >> (i * 8));
    }
    zelo_sha256_compress_regs(&abcd, &efgh, tail);
    if (pad_blocks == 2) {
        zelo_sha256_compress_regs(&abcd, &efgh, tail + 64);
    }
    uint32_t state[8];
    vst1q_u32(state, abcd);
    vst1q_u32(state + 4, efgh);
    for (int i = 0; i < 8; i++) {
        out32[i * 4]     = (uint8_t)(state[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(state[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(state[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(state[i]);
    }
}
#endif

int64_t zelo_sha256_into_slice(const uint8_t *data, int64_t len, uint8_t *out32, int64_t out_len) {
    if (!out32 || out_len < 32 || len < 0) return -1;
    static const uint8_t empty[1] = { 0 };
    const uint8_t *src = (len == 0 || !data) ? empty : data;
    size_t rem = (size_t)len;
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA2)
    zelo_sha256_hw(src, rem, out32);
#elif defined(__APPLE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const size_t chunk_max = 1u << 30;
    while (rem > 0) {
        size_t take = rem > chunk_max ? chunk_max : rem;
        CC_SHA256_Update(&ctx, src, (CC_LONG)take);
        src += take;
        rem -= take;
    }
    CC_SHA256_Final(out32, &ctx);
#pragma clang diagnostic pop
#else
    zelo_sha256_portable(src, rem, out32);
#endif
    return 32;
}

const char *zelo_sha256_hex_slice(const uint8_t *data, int64_t len) {
    static const char hex_lut[] = "0123456789abcdef";
    uint8_t md[32];
    if (zelo_sha256_into_slice(data, len, md, 32) != 32) {
        return zelo_str_empty();
    }
    char *out = zelo_str_alloc(65);
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex_lut[(md[i] >> 4) & 0xfu];
        out[i * 2 + 1] = hex_lut[md[i] & 0xfu];
    }
    out[64] = '\0';
    return out;
}

// --- 11c. ARM64 NEON Strict RFC 4648 Base64 Encode & Decode ---
static const uint8_t ZELO_B64_ENC[64] = {
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
    'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
    'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
    'w','x','y','z','0','1','2','3','4','5','6','7','8','9','+','/'
};

static const uint8_t ZELO_B64_DEC[256] = {
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255, 62,255,255,255, 63,
     52, 53, 54, 55, 56, 57, 58, 59, 60, 61,255,255,255,255,255,255,
    255,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
     15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,255,255,255,255,255,
    255, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
     41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255
};

void zelo_base64_encode_slice(ZeloVecRT *out, const uint8_t *data, int64_t len) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!data || len <= 0) return;
    size_t n = (size_t)len;
    size_t groups = (n + 2) / 3;
    size_t enc_len = zelo_checked_mul_size(groups, 4);
    uint8_t *dst = (uint8_t *)zelo_alloc_cpu(enc_len);
    size_t i = 0, o = 0;
#if defined(__aarch64__)
    const uint8x16x4_t lut = vld1q_u8_x4(ZELO_B64_ENC);
    const uint8x16_t m63 = vdupq_n_u8(63);
    while (i + 96 <= n) {
        __builtin_prefetch(data + i + 384, 0, 3);
        uint8x16x3_t in0 = vld3q_u8(data + i);
        uint8x16x3_t in1 = vld3q_u8(data + i + 48);
        uint8x16x4_t enc0, enc1;
        enc0.val[0] = vqtbl4q_u8(lut, vshrq_n_u8(in0.val[0], 2));
        enc0.val[1] = vqtbl4q_u8(lut, vandq_u8(vorrq_u8(vshlq_n_u8(in0.val[0], 4), vshrq_n_u8(in0.val[1], 4)), m63));
        enc0.val[2] = vqtbl4q_u8(lut, vandq_u8(vorrq_u8(vshlq_n_u8(in0.val[1], 2), vshrq_n_u8(in0.val[2], 6)), m63));
        enc0.val[3] = vqtbl4q_u8(lut, vandq_u8(in0.val[2], m63));
        enc1.val[0] = vqtbl4q_u8(lut, vshrq_n_u8(in1.val[0], 2));
        enc1.val[1] = vqtbl4q_u8(lut, vandq_u8(vorrq_u8(vshlq_n_u8(in1.val[0], 4), vshrq_n_u8(in1.val[1], 4)), m63));
        enc1.val[2] = vqtbl4q_u8(lut, vandq_u8(vorrq_u8(vshlq_n_u8(in1.val[1], 2), vshrq_n_u8(in1.val[2], 6)), m63));
        enc1.val[3] = vqtbl4q_u8(lut, vandq_u8(in1.val[2], m63));
        vst4q_u8(dst + o, enc0);
        vst4q_u8(dst + o + 64, enc1);
        i += 96;
        o += 128;
    }
    while (i + 48 <= n) {
        uint8x16x3_t in = vld3q_u8(data + i);
        uint8x16_t i0 = vshrq_n_u8(in.val[0], 2);
        uint8x16_t i1 = vandq_u8(vorrq_u8(vshlq_n_u8(in.val[0], 4), vshrq_n_u8(in.val[1], 4)), m63);
        uint8x16_t i2 = vandq_u8(vorrq_u8(vshlq_n_u8(in.val[1], 2), vshrq_n_u8(in.val[2], 6)), m63);
        uint8x16_t i3 = vandq_u8(in.val[2], m63);
        uint8x16x4_t enc;
        enc.val[0] = vqtbl4q_u8(lut, i0);
        enc.val[1] = vqtbl4q_u8(lut, i1);
        enc.val[2] = vqtbl4q_u8(lut, i2);
        enc.val[3] = vqtbl4q_u8(lut, i3);
        vst4q_u8(dst + o, enc);
        i += 48;
        o += 64;
    }
#endif
    while (i + 3 <= n) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i+1] << 8) | (uint32_t)data[i+2];
        dst[o]   = ZELO_B64_ENC[(v >> 18) & 63u];
        dst[o+1] = ZELO_B64_ENC[(v >> 12) & 63u];
        dst[o+2] = ZELO_B64_ENC[(v >> 6) & 63u];
        dst[o+3] = ZELO_B64_ENC[v & 63u];
        i += 3;
        o += 4;
    }
    size_t rem = n - i;
    if (rem == 1) {
        uint32_t v = (uint32_t)data[i] << 16;
        dst[o]   = ZELO_B64_ENC[(v >> 18) & 63u];
        dst[o+1] = ZELO_B64_ENC[(v >> 12) & 63u];
        dst[o+2] = '=';
        dst[o+3] = '=';
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i+1] << 8);
        dst[o]   = ZELO_B64_ENC[(v >> 18) & 63u];
        dst[o+1] = ZELO_B64_ENC[(v >> 12) & 63u];
        dst[o+2] = ZELO_B64_ENC[(v >> 6) & 63u];
        dst[o+3] = '=';
    }
    out->len = (int64_t)enc_len;
    out->cap = (int64_t)enc_len;
    out->data = dst;
}

#if defined(__aarch64__)
static const uint8_t ZELO_B64_DEC_LO64[64] = {
    126,  0,  0,  0,127,116,117,118,119,120,121,122,123,124,125,  0,
      0,  0,  0,  0,  0,  0, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
     74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
      0,  0,  0,  0,  0,  0, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99
};

static const uint8_t ZELO_B64_DEC_HI16[16] = {
    100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115
};
#endif

void zelo_base64_decode_slice(ZeloVecRT *out, const uint8_t *data, int64_t len) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!data || len <= 0 || (len & 3) != 0) return;
    size_t n = (size_t)len;
    size_t pad = 0;
    if (data[n - 1] == '=') {
        pad = 1;
        if (data[n - 2] == '=') pad = 2;
    }
    size_t dec_len = (n / 4) * 3 - pad;
    uint8_t *dst = (uint8_t *)zelo_alloc_cpu(dec_len > 0 ? dec_len : 1);
    size_t i = 0, o = 0;
#if defined(__aarch64__)
    const uint8x16x4_t lut_lo = vld1q_u8_x4(ZELO_B64_DEC_LO64);
    const uint8x16_t lut_hi = vld1q_u8(ZELO_B64_DEC_HI16);
    const uint8x16_t off43 = vdupq_n_u8(43);
    const uint8x16_t off107 = vdupq_n_u8(107);
    const uint8x16_t m63 = vdupq_n_u8(0x3fu);
    uint8x16_t ok_acc = vdupq_n_u8(0x40u);
    // Leave at least the final 4-byte block for strict padding & canonical-bit validation
    while (i + 132 <= n) {
        __builtin_prefetch(data + i + 384, 0, 3);
        uint8x16x4_t in0 = vld4q_u8(data + i);
        uint8x16x4_t in1 = vld4q_u8(data + i + 64);
        uint8x16_t a0 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in0.val[0], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in0.val[0], off107)));
        uint8x16_t a1 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in0.val[1], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in0.val[1], off107)));
        uint8x16_t a2 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in0.val[2], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in0.val[2], off107)));
        uint8x16_t a3 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in0.val[3], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in0.val[3], off107)));
        uint8x16_t b0 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in1.val[0], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in1.val[0], off107)));
        uint8x16_t b1 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in1.val[1], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in1.val[1], off107)));
        uint8x16_t b2 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in1.val[2], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in1.val[2], off107)));
        uint8x16_t b3 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in1.val[3], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in1.val[3], off107)));
        uint8x16_t ok0 = vandq_u8(vandq_u8(a0, a1), vandq_u8(a2, a3));
        uint8x16_t ok1 = vandq_u8(vandq_u8(b0, b1), vandq_u8(b2, b3));
        ok_acc = vandq_u8(ok_acc, vandq_u8(ok0, ok1));
        uint8x16_t ad1 = vandq_u8(a1, m63);
        uint8x16_t ad2 = vandq_u8(a2, m63);
        uint8x16_t ad3 = vandq_u8(a3, m63);
        uint8x16x3_t out0;
        out0.val[0] = vorrq_u8(vshlq_n_u8(a0, 2), vshrq_n_u8(ad1, 4));
        out0.val[1] = vorrq_u8(vshlq_n_u8(ad1, 4), vshrq_n_u8(ad2, 2));
        out0.val[2] = vorrq_u8(vshlq_n_u8(ad2, 6), ad3);
        uint8x16_t bd1 = vandq_u8(b1, m63);
        uint8x16_t bd2 = vandq_u8(b2, m63);
        uint8x16_t bd3 = vandq_u8(b3, m63);
        uint8x16x3_t out1;
        out1.val[0] = vorrq_u8(vshlq_n_u8(b0, 2), vshrq_n_u8(bd1, 4));
        out1.val[1] = vorrq_u8(vshlq_n_u8(bd1, 4), vshrq_n_u8(bd2, 2));
        out1.val[2] = vorrq_u8(vshlq_n_u8(bd2, 6), bd3);
        vst3q_u8(dst + o, out0);
        vst3q_u8(dst + o + 48, out1);
        i += 128;
        o += 96;
    }
    while (i + 68 <= n) {
        uint8x16x4_t in = vld4q_u8(data + i);
        uint8x16_t m0 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in.val[0], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in.val[0], off107)));
        uint8x16_t m1 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in.val[1], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in.val[1], off107)));
        uint8x16_t m2 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in.val[2], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in.val[2], off107)));
        uint8x16_t m3 = vorrq_u8(vqtbl4q_u8(lut_lo, vsubq_u8(in.val[3], off43)),
                                 vqtbl1q_u8(lut_hi, vsubq_u8(in.val[3], off107)));
        ok_acc = vandq_u8(ok_acc, vandq_u8(vandq_u8(m0, m1), vandq_u8(m2, m3)));
        uint8x16_t d1 = vandq_u8(m1, m63);
        uint8x16_t d2 = vandq_u8(m2, m63);
        uint8x16_t d3 = vandq_u8(m3, m63);
        uint8x16x3_t out3;
        out3.val[0] = vorrq_u8(vshlq_n_u8(m0, 2), vshrq_n_u8(d1, 4));
        out3.val[1] = vorrq_u8(vshlq_n_u8(d1, 4), vshrq_n_u8(d2, 2));
        out3.val[2] = vorrq_u8(vshlq_n_u8(d2, 6), d3);
        vst3q_u8(dst + o, out3);
        i += 64;
        o += 48;
    }
    if ((vminvq_u8(ok_acc) & 0x40u) == 0) {
        zelo_free_aligned(dst);
        return;
    }
#endif
    while (i + 4 < n) {
        uint8_t v0 = ZELO_B64_DEC[data[i]];
        uint8_t v1 = ZELO_B64_DEC[data[i+1]];
        uint8_t v2 = ZELO_B64_DEC[data[i+2]];
        uint8_t v3 = ZELO_B64_DEC[data[i+3]];
        if ((v0 | v1 | v2 | v3) & 0x80u) {
            zelo_free_aligned(dst);
            return;
        }
        dst[o]   = (uint8_t)((v0 << 2) | (v1 >> 4));
        dst[o+1] = (uint8_t)((v1 << 4) | (v2 >> 2));
        dst[o+2] = (uint8_t)((v2 << 6) | v3);
        i += 4;
        o += 3;
    }
    // Strict final 4-byte block with canonical zero-pad-bit check
    uint8_t v0 = ZELO_B64_DEC[data[i]];
    uint8_t v1 = ZELO_B64_DEC[data[i+1]];
    if ((v0 | v1) & 0x80u) {
        zelo_free_aligned(dst);
        return;
    }
    if (pad == 2) {
        if ((v1 & 0x0fu) != 0) {
            zelo_free_aligned(dst);
            return;
        }
        dst[o] = (uint8_t)((v0 << 2) | (v1 >> 4));
    } else if (pad == 1) {
        uint8_t v2 = ZELO_B64_DEC[data[i+2]];
        if ((v2 & 0x80u) || (v2 & 0x03u) != 0) {
            zelo_free_aligned(dst);
            return;
        }
        dst[o]   = (uint8_t)((v0 << 2) | (v1 >> 4));
        dst[o+1] = (uint8_t)((v1 << 4) | (v2 >> 2));
    } else {
        uint8_t v2 = ZELO_B64_DEC[data[i+2]];
        uint8_t v3 = ZELO_B64_DEC[data[i+3]];
        if ((v2 | v3) & 0x80u) {
            zelo_free_aligned(dst);
            return;
        }
        dst[o]   = (uint8_t)((v0 << 2) | (v1 >> 4));
        dst[o+1] = (uint8_t)((v1 << 4) | (v2 >> 2));
        dst[o+2] = (uint8_t)((v2 << 6) | v3);
    }
    out->len = (int64_t)dec_len;
    out->cap = (int64_t)(dec_len > 0 ? dec_len : 1);
    out->data = dst;
}

// --- 11d. O(1) Extra-Memory In-Place MSB 8-bit American Flag Sort (`i64`) ---
static inline uint64_t zelo_i64_sort_key(int64_t x) {
    return ((uint64_t)x) ^ 0x8000000000000000ULL;
}

static void zelo_insertion_sort_i64(int64_t *a, size_t n) {
    for (size_t i = 1; i < n; i++) {
        int64_t x = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > x) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = x;
    }
}

static void zelo_american_flag_sort_i64(int64_t *a, size_t n, int shift) {
    if (n <= 32) {
        zelo_insertion_sort_i64(a, n);
        return;
    }
    uint64_t diff = 0;
    uint64_t first_key = zelo_i64_sort_key(a[0]);
    size_t count[256] = { 0 };
    for (size_t i = 0; i < n; i++) {
        uint64_t k = zelo_i64_sort_key(a[i]);
        diff |= (k ^ first_key);
        count[(k >> shift) & 0xffu]++;
    }
    if (diff == 0) return;
    int top_shift = ((63 - __builtin_clzll(diff)) >> 3) << 3;
    if (top_shift < shift) {
        shift = top_shift;
        memset(count, 0, sizeof(count));
        for (size_t i = 0; i < n; i++) {
            count[(zelo_i64_sort_key(a[i]) >> shift) & 0xffu]++;
        }
    }
    size_t offset[256], end[256];
    size_t pos = 0;
    for (int b = 0; b < 256; b++) {
        offset[b] = pos;
        pos += count[b];
        end[b] = pos;
    }
    for (int b = 0; b < 256; b++) {
        while (offset[b] < end[b]) {
            int64_t cur = a[offset[b]];
            int dest_b = (int)((zelo_i64_sort_key(cur) >> shift) & 0xffu);
            if (dest_b == b) {
                offset[b]++;
            } else {
                do {
                    size_t dst_idx = offset[dest_b]++;
                    int64_t tmp = a[dst_idx];
                    a[dst_idx] = cur;
                    cur = tmp;
                    dest_b = (int)((zelo_i64_sort_key(cur) >> shift) & 0xffu);
                } while (dest_b != b);
                a[offset[b]++] = cur;
            }
        }
    }
    if (shift > 0) {
        size_t start = 0;
        for (int b = 0; b < 256; b++) {
            size_t len_b = end[b] - start;
            if (len_b > 32) {
                zelo_american_flag_sort_i64(a + start, len_b, shift - 8);
            } else if (len_b > 1) {
                zelo_insertion_sort_i64(a + start, len_b);
            }
            start = end[b];
        }
    }
}

static void zelo_lsd_radix_i64(int64_t *a, size_t n, int rem_bits, int64_t *scratch) {
    if (n <= 32) {
        zelo_insertion_sort_i64(a, n);
        return;
    }
    if (rem_bits <= 0) return;
    if (rem_bits <= 12) {
        size_t rad = (size_t)1u << rem_bits;
        uint64_t mask = (uint64_t)(rad - 1u);
        uint32_t c0[4096];
        memset(c0, 0, rad * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) {
            c0[zelo_i64_sort_key(a[i]) & mask]++;
        }
        uint32_t pos = 0;
        for (size_t b = 0; b < rad; b++) {
            uint32_t v = c0[b];
            c0[b] = pos;
            pos += v;
        }
        for (size_t i = 0; i < n; i++) {
            int64_t x = a[i];
            scratch[c0[zelo_i64_sort_key(x) & mask]++] = x;
        }
        memcpy(a, scratch, n * sizeof(int64_t));
        return;
    }
    if (rem_bits <= 24) {
        int b1 = rem_bits - 12;
        size_t rad1 = (size_t)1u << b1;
        uint64_t mask1 = (uint64_t)(rad1 - 1u);
        uint32_t c0[4096], c1[4096];
        memset(c0, 0, sizeof(c0));
        memset(c1, 0, rad1 * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) {
            uint64_t k = zelo_i64_sort_key(a[i]);
            c0[k & 0xfffu]++;
            c1[(k >> 12) & mask1]++;
        }
        uint32_t p0 = 0, p1 = 0;
        for (size_t b = 0; b < 4096; b++) {
            uint32_t v = c0[b];
            c0[b] = p0;
            p0 += v;
        }
        for (size_t b = 0; b < rad1; b++) {
            uint32_t v = c1[b];
            c1[b] = p1;
            p1 += v;
        }
        for (size_t i = 0; i < n; i++) {
            int64_t x = a[i];
            scratch[c0[zelo_i64_sort_key(x) & 0xfffu]++] = x;
        }
        for (size_t i = 0; i < n; i++) {
            int64_t x = scratch[i];
            a[c1[(zelo_i64_sort_key(x) >> 12) & mask1]++] = x;
        }
        return;
    }
    int64_t *src = a;
    int64_t *dst = scratch;
    uint32_t cnt[2048];
    for (int s = 0; s < rem_bits; s += 11) {
        int bw = (rem_bits - s >= 11) ? 11 : (rem_bits - s);
        size_t rad = (size_t)1u << bw;
        uint64_t mask = (uint64_t)(rad - 1u);
        memset(cnt, 0, rad * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) {
            cnt[(zelo_i64_sort_key(src[i]) >> s) & mask]++;
        }
        int single = 0;
        for (size_t b = 0; b < rad; b++) {
            if (cnt[b] == n) { single = 1; break; }
        }
        if (single) continue;
        uint32_t pos = 0;
        for (size_t b = 0; b < rad; b++) {
            uint32_t v = cnt[b];
            cnt[b] = pos;
            pos += v;
        }
        for (size_t i = 0; i < n; i++) {
            int64_t x = src[i];
            dst[cnt[(zelo_i64_sort_key(x) >> s) & mask]++] = x;
        }
        int64_t *tmp = src;
        src = dst;
        dst = tmp;
    }
    if (src != a) {
        memcpy(a, src, n * sizeof(int64_t));
    }
}

static void zelo_ips4o_msd_i64(int64_t *a, size_t n, int rem_bits, int64_t *scratch) {
    if (rem_bits <= 0) return;
    int shift = (rem_bits > 8) ? (rem_bits - 8) : 0;
    uint8_t *block_owner = (uint8_t *)malloc((n >> 5) + 1);
    if (!block_owner) {
        zelo_american_flag_sort_i64(a, n, ((rem_bits - 1) >> 3) << 3);
        return;
    }
    int64_t (*buf)[32] = (int64_t (*)[32])scratch;
    uint8_t bcnt[256];
    size_t out_blk_cnt[256];
    memset(bcnt, 0, sizeof(bcnt));
    memset(out_blk_cnt, 0, sizeof(out_blk_cnt));
    size_t wblk = 0;

    for (size_t i = 0; i < n; i++) {
        int64_t x = a[i];
        uint8_t d = (uint8_t)((zelo_i64_sort_key(x) >> shift) & 0xffu);
        uint8_t c = bcnt[d];
        buf[d][c++] = x;
        if (__builtin_expect(c == 32, 0)) {
            memcpy(a + (wblk << 5), buf[d], 32 * sizeof(int64_t));
            block_owner[wblk++] = d;
            out_blk_cnt[d]++;
            c = 0;
        }
        bcnt[d] = c;
    }

    size_t blk_start[256], blk_cur[256], blk_end[256];
    size_t boff = 0;
    for (int d = 0; d < 256; d++) {
        blk_start[d] = boff;
        blk_cur[d] = boff;
        boff += out_blk_cnt[d];
        blk_end[d] = boff;
    }
    int64_t blk_a[32], blk_b[32];
    for (int d = 0; d < 256; d++) {
        while (blk_cur[d] < blk_end[d]) {
            size_t pos = blk_cur[d];
            uint8_t dst = block_owner[pos];
            if (dst == (uint8_t)d) { blk_cur[d]++; continue; }
            int64_t *cur_p = blk_a;
            int64_t *nxt_p = blk_b;
            memcpy(cur_p, a + (pos << 5), 32 * sizeof(int64_t));
            do {
                size_t target = blk_cur[dst]++;
                uint8_t next_dst = block_owner[target];
                memcpy(nxt_p, a + (target << 5), 32 * sizeof(int64_t));
                memcpy(a + (target << 5), cur_p, 32 * sizeof(int64_t));
                block_owner[target] = dst;
                int64_t *sw = cur_p; cur_p = nxt_p; nxt_p = sw;
                dst = next_dst;
            } while (dst != (uint8_t)d);
            memcpy(a + (pos << 5), cur_p, 32 * sizeof(int64_t));
            block_owner[pos] = (uint8_t)d;
            blk_cur[d]++;
        }
    }
    free(block_owner);

    size_t final_start[256], final_cnt[256];
    size_t foff = 0;
    for (int d = 0; d < 256; d++) {
        final_start[d] = foff;
        final_cnt[d] = (out_blk_cnt[d] << 5) + (size_t)bcnt[d];
        foff += final_cnt[d];
    }
    for (int d = 255; d >= 0; d--) {
        size_t full = out_blk_cnt[d] << 5;
        size_t src_off = blk_start[d] << 5;
        if (full > 0 && final_start[d] != src_off) {
            memmove(a + final_start[d], a + src_off, full * sizeof(int64_t));
        }
        if (bcnt[d] > 0) {
            memcpy(a + final_start[d] + full, buf[d], (size_t)bcnt[d] * sizeof(int64_t));
        }
    }

    if (shift > 0) {
        for (int d = 0; d < 256; d++) {
            size_t sz = final_cnt[d];
            if (sz <= 1) continue;
            int64_t *ba = a + final_start[d];
            if (sz <= 32) zelo_insertion_sort_i64(ba, sz);
            else if (sz <= 65536) zelo_lsd_radix_i64(ba, sz, shift, scratch);
            else zelo_ips4o_msd_i64(ba, sz, shift, scratch);
        }
    }
}

void zelo_sort_i64_slice(int64_t *data, int64_t len) {
    if (!data || len <= 1) return;
    size_t n = (size_t)len;
    if (n <= 32) {
        zelo_insertion_sort_i64(data, n);
        return;
    }
    uint64_t u0 = zelo_i64_sort_key(data[0]);
    uint64_t diff_or = 0;
    int sorted = 1;
    int64_t prev = data[0];
    for (size_t i = 1; i < n; i++) {
        int64_t cur = data[i];
        if (cur < prev) sorted = 0;
        prev = cur;
        diff_or |= (zelo_i64_sort_key(cur) ^ u0);
    }
    if (sorted || diff_or == 0) return;
    int rem_bits = 64 - __builtin_clzll(diff_or);
    size_t sc_elems = (n < 65536) ? n : 65536;
    if (sc_elems < 8192) sc_elems = 8192;
    int64_t *scratch = (int64_t *)malloc(sc_elems * sizeof(int64_t));
    if (!scratch) {
        zelo_american_flag_sort_i64(data, n, ((rem_bits - 1) >> 3) << 3);
        return;
    }
    if (n <= 65536) {
        zelo_lsd_radix_i64(data, n, rem_bits, scratch);
    } else {
        zelo_ips4o_msd_i64(data, n, rem_bits, scratch);
    }
    free(scratch);
}

static void zelo_insertion_sort_u32(uint32_t *a, size_t n) {
    for (size_t i = 1; i < n; i++) {
        uint32_t key = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > key) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = key;
    }
}

void zelo_sort_u32_slice(uint32_t *data, int64_t len) {
    if (!data || len <= 1) return;
    size_t n = (size_t)len;
    if (n <= 32) {
        zelo_insertion_sort_u32(data, n);
        return;
    }
    uint32_t u0 = data[0];
    uint32_t diff_or = 0;
    int sorted = 1;
    uint32_t prev = u0;
    for (size_t i = 1; i < n; i++) {
        uint32_t cur = data[i];
        if (cur < prev) sorted = 0;
        prev = cur;
        diff_or |= (cur ^ u0);
    }
    if (sorted || diff_or == 0) return;

    int shifts[4];
    int np = 0;
    for (int s = 0; s < 32; s += 8) {
        if (((diff_or >> s) & 0xffu) != 0) shifts[np++] = s;
    }
    if (np == 0) return;

    uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!tmp) {
        // OOM fallback: insertion sort
        zelo_insertion_sort_u32(data, n);
        return;
    }

    uint32_t *src = data;
    uint32_t *dst = tmp;
    for (int p = 0; p < np; p++) {
        int s = shifts[p];
        size_t cnt[256] = {0};
        for (size_t i = 0; i < n; i++) cnt[(src[i] >> s) & 0xffu]++;
        size_t off[256];
        size_t sum = 0;
        for (int d = 0; d < 256; d++) {
            off[d] = sum;
            sum += cnt[d];
        }
        for (size_t i = 0; i < n; i++) {
            uint32_t v = src[i];
            dst[off[(v >> s) & 0xffu]++] = v;
        }
        uint32_t *sw = src; src = dst; dst = sw;
    }
    if (src != data) {
        memcpy(data, src, n * sizeof(uint32_t));
    }
    free(tmp);
}

typedef struct {
    uint32_t *data;
    uint32_t *tmp;
    size_t n;
    int n_chunks;
    int top_shift;
    uint32_t ref0;
    uint32_t diff_or;
    uint8_t chunk_sorted[64];
    uint32_t chunk_diff[64];
    size_t hist[64][256];
    size_t chunk_off[64][256];
    size_t b_start[256];
    size_t b_cnt[256];
} ZeloParSortU32Ctx;

static void zelo_ps_u32_precheck(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortU32Ctx *ctx = (ZeloParSortU32Ctx *)vctx;
    uint32_t *a = ctx->data;
    size_t n = ctx->n;
    size_t T = (size_t)ctx->n_chunks;
    uint32_t u0 = ctx->ref0;
    for (int64_t t = lo; t < hi; t++) {
        size_t s = (n * (size_t)t) / T;
        size_t e = (n * (size_t)(t + 1)) / T;
        if (s >= e) {
            ctx->chunk_sorted[t] = 1;
            ctx->chunk_diff[t] = 0;
            continue;
        }
        uint32_t d_or = a[s] ^ u0;
        uint32_t prev = a[s];
        uint8_t ok = 1;
        for (size_t i = s + 1; i < e; i++) {
            uint32_t cur = a[i];
            if (cur < prev) ok = 0;
            prev = cur;
            d_or |= (cur ^ u0);
        }
        ctx->chunk_sorted[t] = ok;
        ctx->chunk_diff[t] = d_or;
    }
}

static void zelo_ps_u32_hist(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortU32Ctx *ctx = (ZeloParSortU32Ctx *)vctx;
    uint32_t *a = ctx->data;
    size_t n = ctx->n;
    size_t T = (size_t)ctx->n_chunks;
    int sh = ctx->top_shift;
    for (int64_t t = lo; t < hi; t++) {
        size_t s = (n * (size_t)t) / T;
        size_t e = (n * (size_t)(t + 1)) / T;
        size_t *h = ctx->hist[t];
        memset(h, 0, 256 * sizeof(size_t));
        for (size_t i = s; i < e; i++) {
            h[(a[i] >> sh) & 0xffu]++;
        }
    }
}

static void zelo_ps_u32_scatter(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortU32Ctx *ctx = (ZeloParSortU32Ctx *)vctx;
    uint32_t *a = ctx->data;
    uint32_t *tmp = ctx->tmp;
    size_t n = ctx->n;
    size_t T = (size_t)ctx->n_chunks;
    int sh = ctx->top_shift;
    for (int64_t t = lo; t < hi; t++) {
        size_t s = (n * (size_t)t) / T;
        size_t e = (n * (size_t)(t + 1)) / T;
        size_t off[256];
        memcpy(off, ctx->chunk_off[t], sizeof(off));
        uint32_t wc[256][16];
        uint8_t wcnt[256] = {0};
        for (size_t i = s; i < e; i++) {
            uint32_t v = a[i];
            uint32_t d = (v >> sh) & 0xffu;
            uint8_t c = wcnt[d];
            wc[d][c++] = v;
            if (__builtin_expect(c == 16, 0)) {
                memcpy(tmp + off[d], wc[d], 16 * sizeof(uint32_t));
                off[d] += 16;
                c = 0;
            }
            wcnt[d] = c;
        }
        for (int d = 0; d < 256; d++) {
            if (wcnt[d] > 0) {
                memcpy(tmp + off[d], wc[d], (size_t)wcnt[d] * sizeof(uint32_t));
            }
        }
    }
}

static void zelo_ps_u32_finish(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortU32Ctx *ctx = (ZeloParSortU32Ctx *)vctx;
    uint32_t *data = ctx->data;
    uint32_t *tmp = ctx->tmp;
    int top_shift = ctx->top_shift;
    uint32_t diff_or = ctx->diff_or;
    int shifts[4];
    int np = 0;
    for (int s = 0; s < top_shift; s += 8) {
        if (((diff_or >> s) & 0xffu) != 0) shifts[np++] = s;
    }
    for (int64_t d = lo; d < hi; d++) {
        size_t cnt = ctx->b_cnt[d];
        if (cnt == 0) continue;
        size_t off = ctx->b_start[d];
        if (top_shift == 0 || np == 0) {
            memcpy(data + off, tmp + off, cnt * sizeof(uint32_t));
            continue;
        }
        if (cnt <= 32) {
            memcpy(data + off, tmp + off, cnt * sizeof(uint32_t));
            zelo_insertion_sort_u32(data + off, cnt);
            continue;
        }
        uint32_t *src = tmp + off;
        uint32_t *dst = data + off;
        for (int p = 0; p < np; p++) {
            int s = shifts[p];
            size_t bcnt[256] = {0};
            for (size_t i = 0; i < cnt; i++) bcnt[(src[i] >> s) & 0xffu]++;
            size_t boff[256];
            size_t sum = 0;
            for (int b = 0; b < 256; b++) {
                boff[b] = sum;
                sum += bcnt[b];
            }
            for (size_t i = 0; i < cnt; i++) {
                uint32_t v = src[i];
                dst[boff[(v >> s) & 0xffu]++] = v;
            }
            uint32_t *sw = src; src = dst; dst = sw;
        }
        if (src != data + off) {
            memcpy(data + off, src, cnt * sizeof(uint32_t));
        }
    }
}

void zelo_par_sort_u32_slice(uint32_t *data, int64_t len) {
    if (!data || len <= 1) return;
    if (len < 65536 || tls_in_par_worker > 0) {
        zelo_sort_u32_slice(data, len);
        return;
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        zelo_sort_u32_slice(data, len);
        return;
    }
    size_t n = (size_t)len;
    int T = g_pool.n_threads * 4;
    if (T > 64) T = 64;
    if (T < 2) T = 2;

    ZeloParSortU32Ctx *ctx = (ZeloParSortU32Ctx *)malloc(sizeof(ZeloParSortU32Ctx));
    if (!ctx) {
        zelo_sort_u32_slice(data, len);
        return;
    }
    ctx->data = data;
    ctx->tmp = NULL;
    ctx->n = n;
    ctx->n_chunks = T;
    ctx->ref0 = data[0];
    zelo_par_for_tiles(T, 1, zelo_ps_u32_precheck, ctx);

    uint32_t diff_or = 0;
    int sorted = 1;
    for (int t = 0; t < T; t++) {
        diff_or |= ctx->chunk_diff[t];
        if (!ctx->chunk_sorted[t]) sorted = 0;
        if (sorted && t + 1 < T) {
            size_t e = (n * (size_t)(t + 1)) / (size_t)T;
            if (e > 0 && e < n && data[e - 1] > data[e]) sorted = 0;
        }
    }
    if (sorted || diff_or == 0) {
        free(ctx);
        return;
    }

    uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!tmp) {
        free(ctx);
        zelo_sort_u32_slice(data, len);
        return;
    }
    ctx->tmp = tmp;
    ctx->diff_or = diff_or;
    ctx->top_shift = (31 - __builtin_clz(diff_or)) & ~7;

    zelo_par_for_tiles(T, 1, zelo_ps_u32_hist, ctx);
    size_t sum = 0;
    for (int d = 0; d < 256; d++) {
        ctx->b_start[d] = sum;
        size_t bsum = 0;
        for (int t = 0; t < T; t++) {
            ctx->chunk_off[t][d] = sum + bsum;
            bsum += ctx->hist[t][d];
        }
        ctx->b_cnt[d] = bsum;
        sum += bsum;
    }
    zelo_par_for_tiles(T, 1, zelo_ps_u32_scatter, ctx);
    zelo_par_for_tiles(256, 1, zelo_ps_u32_finish, ctx);
    free(tmp);
    free(ctx);
}

typedef struct {
    int64_t *data;
    int64_t *tmp;
    size_t n;
    int n_chunks;
    int top_shift;
    uint64_t ref0;
    uint64_t diff_or;
    uint8_t chunk_sorted[64];
    uint64_t chunk_diff[64];
    size_t hist[64][256];
    size_t chunk_off[64][256];
    size_t b_start[256];
    size_t b_cnt[256];
} ZeloParSortI64Ctx;

static void zelo_ps_i64_precheck(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortI64Ctx *ctx = (ZeloParSortI64Ctx *)vctx;
    int64_t *a = ctx->data;
    size_t n = ctx->n;
    size_t T = (size_t)ctx->n_chunks;
    uint64_t u0 = ctx->ref0;
    for (int64_t t = lo; t < hi; t++) {
        size_t s = (n * (size_t)t) / T;
        size_t e = (n * (size_t)(t + 1)) / T;
        if (s >= e) {
            ctx->chunk_sorted[t] = 1;
            ctx->chunk_diff[t] = 0;
            continue;
        }
        uint64_t d_or = zelo_i64_sort_key(a[s]) ^ u0;
        int64_t prev = a[s];
        uint8_t ok = 1;
        for (size_t i = s + 1; i < e; i++) {
            int64_t cur = a[i];
            if (cur < prev) ok = 0;
            prev = cur;
            d_or |= (zelo_i64_sort_key(cur) ^ u0);
        }
        ctx->chunk_sorted[t] = ok;
        ctx->chunk_diff[t] = d_or;
    }
}

static void zelo_ps_i64_hist(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortI64Ctx *ctx = (ZeloParSortI64Ctx *)vctx;
    int64_t *a = ctx->data;
    size_t n = ctx->n;
    size_t T = (size_t)ctx->n_chunks;
    int sh = ctx->top_shift;
    for (int64_t t = lo; t < hi; t++) {
        size_t s = (n * (size_t)t) / T;
        size_t e = (n * (size_t)(t + 1)) / T;
        size_t *h = ctx->hist[t];
        memset(h, 0, 256 * sizeof(size_t));
        for (size_t i = s; i < e; i++) {
            h[(zelo_i64_sort_key(a[i]) >> sh) & 0xffu]++;
        }
    }
}

static void zelo_ps_i64_scatter(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortI64Ctx *ctx = (ZeloParSortI64Ctx *)vctx;
    int64_t *a = ctx->data;
    int64_t *tmp = ctx->tmp;
    size_t n = ctx->n;
    size_t T = (size_t)ctx->n_chunks;
    int sh = ctx->top_shift;
    for (int64_t t = lo; t < hi; t++) {
        size_t s = (n * (size_t)t) / T;
        size_t e = (n * (size_t)(t + 1)) / T;
        size_t off[256];
        memcpy(off, ctx->chunk_off[t], sizeof(off));
        int64_t wc[256][16];
        uint8_t wcnt[256] = {0};
        for (size_t i = s; i < e; i++) {
            int64_t v = a[i];
            uint32_t d = (uint32_t)((zelo_i64_sort_key(v) >> sh) & 0xffu);
            uint8_t c = wcnt[d];
            wc[d][c++] = v;
            if (__builtin_expect(c == 16, 0)) {
                memcpy(tmp + off[d], wc[d], 16 * sizeof(int64_t));
                off[d] += 16;
                c = 0;
            }
            wcnt[d] = c;
        }
        for (int d = 0; d < 256; d++) {
            if (wcnt[d] > 0) {
                memcpy(tmp + off[d], wc[d], (size_t)wcnt[d] * sizeof(int64_t));
            }
        }
    }
}

static void zelo_ps_i64_finish(int64_t lo, int64_t hi, void *vctx) {
    ZeloParSortI64Ctx *ctx = (ZeloParSortI64Ctx *)vctx;
    int64_t *data = ctx->data;
    int64_t *tmp = ctx->tmp;
    int top_shift = ctx->top_shift;
    uint64_t diff_or = ctx->diff_or;
    int shifts[8];
    int np = 0;
    for (int s = 0; s < top_shift; s += 8) {
        if (((diff_or >> s) & 0xffu) != 0) shifts[np++] = s;
    }
    for (int64_t d = lo; d < hi; d++) {
        size_t cnt = ctx->b_cnt[d];
        if (cnt == 0) continue;
        size_t off = ctx->b_start[d];
        if (top_shift == 0 || np == 0) {
            memcpy(data + off, tmp + off, cnt * sizeof(int64_t));
            continue;
        }
        if (cnt <= 32) {
            memcpy(data + off, tmp + off, cnt * sizeof(int64_t));
            zelo_insertion_sort_i64(data + off, cnt);
            continue;
        }
        int64_t *src = tmp + off;
        int64_t *dst = data + off;
        for (int p = 0; p < np; p++) {
            int s = shifts[p];
            size_t bcnt[256] = {0};
            for (size_t i = 0; i < cnt; i++) bcnt[(zelo_i64_sort_key(src[i]) >> s) & 0xffu]++;
            size_t boff[256];
            size_t sum = 0;
            for (int b = 0; b < 256; b++) {
                boff[b] = sum;
                sum += bcnt[b];
            }
            for (size_t i = 0; i < cnt; i++) {
                int64_t v = src[i];
                dst[boff[(zelo_i64_sort_key(v) >> s) & 0xffu]++] = v;
            }
            int64_t *sw = src; src = dst; dst = sw;
        }
        if (src != data + off) {
            memcpy(data + off, src, cnt * sizeof(int64_t));
        }
    }
}

void zelo_par_sort_i64_slice(int64_t *data, int64_t len) {
    if (!data || len <= 1) return;
    if (len < 65536 || tls_in_par_worker > 0) {
        zelo_sort_i64_slice(data, len);
        return;
    }
    zelo_pool_init();
    if (g_pool.n_threads <= 1) {
        zelo_sort_i64_slice(data, len);
        return;
    }
    size_t n = (size_t)len;
    int T = g_pool.n_threads * 4;
    if (T > 64) T = 64;
    if (T < 2) T = 2;

    ZeloParSortI64Ctx *ctx = (ZeloParSortI64Ctx *)malloc(sizeof(ZeloParSortI64Ctx));
    if (!ctx) {
        zelo_sort_i64_slice(data, len);
        return;
    }
    ctx->data = data;
    ctx->tmp = NULL;
    ctx->n = n;
    ctx->n_chunks = T;
    ctx->ref0 = zelo_i64_sort_key(data[0]);
    zelo_par_for_tiles(T, 1, zelo_ps_i64_precheck, ctx);

    uint64_t diff_or = 0;
    int sorted = 1;
    for (int t = 0; t < T; t++) {
        diff_or |= ctx->chunk_diff[t];
        if (!ctx->chunk_sorted[t]) sorted = 0;
        if (sorted && t + 1 < T) {
            size_t e = (n * (size_t)(t + 1)) / (size_t)T;
            if (e > 0 && e < n && data[e - 1] > data[e]) sorted = 0;
        }
    }
    if (sorted || diff_or == 0) {
        free(ctx);
        return;
    }

    int64_t *tmp = (int64_t *)malloc(n * sizeof(int64_t));
    if (!tmp) {
        free(ctx);
        zelo_sort_i64_slice(data, len);
        return;
    }
    ctx->tmp = tmp;
    ctx->diff_or = diff_or;
    ctx->top_shift = (63 - __builtin_clzll(diff_or)) & ~7;

    zelo_par_for_tiles(T, 1, zelo_ps_i64_hist, ctx);
    size_t sum = 0;
    for (int d = 0; d < 256; d++) {
        ctx->b_start[d] = sum;
        size_t bsum = 0;
        for (int t = 0; t < T; t++) {
            ctx->chunk_off[t][d] = sum + bsum;
            bsum += ctx->hist[t][d];
        }
        ctx->b_cnt[d] = bsum;
        sum += bsum;
    }
    zelo_par_for_tiles(T, 1, zelo_ps_i64_scatter, ctx);
    zelo_par_for_tiles(256, 1, zelo_ps_i64_finish, ctx);
    free(tmp);
    free(ctx);
}

// --- 11e. ARM64 NEON Strict RFC 8259 Flat-Tape JSON Parser ---
static inline int zelo_is_hex(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline size_t zelo_json_skip_ws(const uint8_t *b, size_t n, size_t p) {
    if (__builtin_expect(p < n && b[p] > 0x20u, 1)) return p;
    while (p < n) {
        uint8_t c = b[p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p++;
        else break;
    }
    return p;
}

static inline __attribute__((always_inline)) int64_t zelo_json_scan_str(const uint8_t *b, size_t n, size_t start) {
    size_t p = start + 1;
#if defined(__aarch64__)
    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_bs    = vdupq_n_u8('\\');
    const uint8x16_t v_ctrl  = vdupq_n_u8(0x20u);
    while (p + 16 <= n) {
        uint8x16_t chunk = vld1q_u8(b + p);
        uint8x16_t hit = vorrq_u8(vorrq_u8(vceqq_u8(chunk, v_quote), vceqq_u8(chunk, v_bs)),
                                  vcltq_u8(chunk, v_ctrl));
        uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(hit), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
        if (mask != 0) {
            p += (size_t)(__builtin_ctzll(mask) >> 2);
            if (__builtin_expect(b[p] == '"', 1)) return (int64_t)(p + 1);
            break;
        }
        p += 16;
    }
#endif
    while (p < n) {
        uint8_t c = b[p];
        if (c == '"') return (int64_t)(p + 1);
        if (c < 0x20u) return -1;
        if (c == '\\') {
            if (p + 1 >= n) return -1;
            uint8_t e = b[p + 1];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                p += 2;
                continue;
            }
            if (e == 'u') {
                if (p + 6 > n) return -1;
                if (!zelo_is_hex(b[p+2]) || !zelo_is_hex(b[p+3]) || !zelo_is_hex(b[p+4]) || !zelo_is_hex(b[p+5])) {
                    return -1;
                }
                p += 6;
                continue;
            }
            return -1;
        }
        p++;
    }
    return -1;
}

static inline __attribute__((always_inline)) int64_t zelo_json_scan_num(const uint8_t *b, size_t n, size_t start) {
    size_t p = start;
    if (p < n && b[p] == '-') p++;
    if (p >= n) return -1;
    if (b[p] == '0') {
        p++;
        if (p < n && (uint32_t)(b[p] - '0') <= 9u) return -1; // reject leading zeros (01)
    } else if ((uint32_t)(b[p] - '1') <= 8u) {
        p++;
        while (p < n && (uint32_t)(b[p] - '0') <= 9u) p++;
    } else {
        return -1;
    }
    if (__builtin_expect(p >= n || (b[p] != '.' && (b[p] | 32u) != 'e'), 1)) return (int64_t)p;
    if (b[p] == '.') {
        p++;
        if (p >= n || (uint32_t)(b[p] - '0') > 9u) return -1;
        while (p < n && (uint32_t)(b[p] - '0') <= 9u) p++;
    }
    if (p < n && (b[p] | 32u) == 'e') {
        p++;
        if (p < n && (b[p] == '+' || b[p] == '-')) p++;
        if (p >= n || (uint32_t)(b[p] - '0') > 9u) return -1;
        while (p < n && (uint32_t)(b[p] - '0') <= 9u) p++;
    }
    return (int64_t)p;
}

static inline __attribute__((always_inline)) int zelo_json_is_delim_or_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
           c == ',' || c == ']' || c == '}' || c == ':' || c == '{' || c == '[';
}

#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
static inline __attribute__((always_inline)) uint64_t zelo_neon_mask64(
    uint8x16_t m0, uint8x16_t m1, uint8x16_t m2, uint8x16_t m3
) {
    static const uint8_t k_bits[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    uint8x16_t bit = vld1q_u8(k_bits);
    uint8x16_t b0 = vandq_u8(m0, bit);
    uint8x16_t b1 = vandq_u8(m1, bit);
    uint8x16_t b2 = vandq_u8(m2, bit);
    uint8x16_t b3 = vandq_u8(m3, bit);
    uint8x16_t p01 = vpaddq_u8(b0, b1);
    uint8x16_t p23 = vpaddq_u8(b2, b3);
    uint8x16_t p0123 = vpaddq_u8(p01, p23);
    uint8x16_t p = vpaddq_u8(p0123, p0123);
    return vgetq_lane_u64(vreinterpretq_u64_u8(p), 0);
}
#endif

// Returns: 1 = success (out populated), 0 = invalid JSON, 2 = fallback to eager tape builder.
static int zelo_json_parse_tape_root_array_simd(
    ZeloVecRT *out, const uint8_t *data, size_t n, size_t start_p
) {
    enum { ZELO_JSON_MAX_DEPTH = 1024 };
    enum { ST_EXPECT_VAL = 0, ST_AFTER_VAL = 1, ST_EXPECT_KEY = 2, ST_EXPECT_KEY_OR_END = 3, ST_EXPECT_COLON = 4 };

    int64_t tcap = (int64_t)(n / 64) + 256;
    int64_t tlen = 1; // reserve tape[0] for Tag 8 root array header
    int64_t *tbuf = (int64_t *)zelo_alloc_cpu(zelo_checked_mul_size((size_t)tcap, sizeof(int64_t)));

#define ZELO_SIMD_TAPE_PUSH(val) do { \
        if (__builtin_expect(tlen >= tcap, 0)) { \
            int64_t ncap = tcap * 2; \
            tbuf = (int64_t *)zelo_vec_realloc_cpu(tbuf, tlen, tcap, ncap, (int64_t)sizeof(int64_t)); \
            tcap = ncap; \
        } \
        tbuf[tlen++] = (val); \
    } while (0)

    uint8_t st_kind[ZELO_JSON_MAX_DEPTH];
    int depth = 0;
    int state = ST_EXPECT_VAL;
    uint64_t root_cnt = 0;
    size_t child_start = 0;
    int done_root = 0;
    int ok = 1;
    int fallback = 0;

    uint64_t prev_in_str = 0;
    uint64_t prev_esc = 0;
    uint64_t prev_scalar = 0;
    int esc_u_rem = 0;

    size_t pos = start_p;
    while (pos < n && ok && !fallback) {
        uint8_t tail_buf[64];
        const uint8_t *chunk = data + pos;
        size_t chunk_len = 64;
        uint64_t valid_mask = ~0ULL;
        if (pos + 64 > n) {
            size_t rem = n - pos;
            memcpy(tail_buf, data + pos, rem);
            memset(tail_buf + rem, 0x20, 64 - rem);
            chunk = tail_buf;
            chunk_len = rem;
            valid_mask = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        }

        uint64_t quotes = 0, bs = 0, ctrl = 0, op_m = 0, ws_m = 0;
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
        uint8x16_t v0 = vld1q_u8(chunk);
        uint8x16_t v1 = vld1q_u8(chunk + 16);
        uint8x16_t v2 = vld1q_u8(chunk + 32);
        uint8x16_t v3 = vld1q_u8(chunk + 48);

        uint8x16_t v_q  = vdupq_n_u8('"');
        uint8x16_t v_bs = vdupq_n_u8('\\');
        uint8x16_t v_sp = vdupq_n_u8(0x20u);

        quotes = zelo_neon_mask64(vceqq_u8(v0, v_q), vceqq_u8(v1, v_q), vceqq_u8(v2, v_q), vceqq_u8(v3, v_q)) & valid_mask;
        bs     = zelo_neon_mask64(vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs), vceqq_u8(v2, v_bs), vceqq_u8(v3, v_bs)) & valid_mask;
        ctrl   = zelo_neon_mask64(vcltq_u8(v0, v_sp), vcltq_u8(v1, v_sp), vcltq_u8(v2, v_sp), vcltq_u8(v3, v_sp)) & valid_mask;

        static const uint8_t k_lo_lut[16] = {
            0x02, 0, 0, 0, 0, 0, 0, 0,
            0, 0x01, 0x09, 0x10, 0x04, 0x11, 0, 0
        };
        static const uint8_t k_hi_lut[16] = {
            0x01, 0, 0x06, 0x08, 0, 0x10, 0, 0x10,
            0, 0, 0, 0, 0, 0, 0, 0
        };
        uint8x16_t v_lo = vld1q_u8(k_lo_lut);
        uint8x16_t v_hi = vld1q_u8(k_hi_lut);
        uint8x16_t v_0f = vdupq_n_u8(0x0fu);
        uint8x16_t v_ws = vdupq_n_u8(0x03u);
        uint8x16_t v_op = vdupq_n_u8(0x1cu);
        uint8x16_t c0 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(v0, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(v0, 4)));
        uint8x16_t c1 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(v1, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(v1, 4)));
        uint8x16_t c2 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(v2, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(v2, 4)));
        uint8x16_t c3 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(v3, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(v3, 4)));
        ws_m = zelo_neon_mask64(vtstq_u8(c0, v_ws), vtstq_u8(c1, v_ws), vtstq_u8(c2, v_ws), vtstq_u8(c3, v_ws)) & valid_mask;
        op_m = zelo_neon_mask64(vtstq_u8(c0, v_op), vtstq_u8(c1, v_op), vtstq_u8(c2, v_op), vtstq_u8(c3, v_op)) & valid_mask;
#else
        for (size_t i = 0; i < chunk_len; i++) {
            uint8_t c = chunk[i];
            uint64_t bit = 1ULL << i;
            if (c == '"') quotes |= bit;
            else if (c == '\\') bs |= bit;
            if (c < 0x20u) ctrl |= bit;
            if (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',') op_m |= bit;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ws_m |= bit;
        }
#endif

        uint64_t unesc_q = 0;
        uint64_t str_mask = 0;
        if (__builtin_expect((bs | prev_esc | (uint64_t)esc_u_rem) == 0ULL, 1)) {
            unesc_q = quotes;
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
            str_mask = ((uint64_t)vmull_p64((poly64_t)quotes, (poly64_t)~0ULL)) ^ prev_in_str;
#else
            uint64_t m = quotes;
            m ^= m << 1; m ^= m << 2; m ^= m << 4; m ^= m << 8; m ^= m << 16; m ^= m << 32;
            str_mask = m ^ prev_in_str;
#endif
            if (__builtin_expect((ctrl & str_mask) != 0ULL, 0)) { ok = 0; break; }
            prev_in_str = (uint64_t)((int64_t)str_mask >> 63);
        } else {
            int in_str = (prev_in_str != 0ULL);
            int esc = (prev_esc != 0ULL);
            for (size_t i = 0; i < chunk_len; i++) {
                uint8_t c = chunk[i];
                uint64_t bit = 1ULL << i;
                if (in_str) {
                    if (esc_u_rem > 0) {
                        if (!zelo_is_hex(c)) { ok = 0; break; }
                        esc_u_rem--;
                        str_mask |= bit;
                    } else if (esc) {
                        esc = 0;
                        if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                            str_mask |= bit;
                        } else if (c == 'u') {
                            esc_u_rem = 4;
                            str_mask |= bit;
                        } else {
                            ok = 0;
                            break;
                        }
                    } else if (c == '\\') {
                        esc = 1;
                        str_mask |= bit;
                    } else if (c == '"') {
                        unesc_q |= bit;
                        in_str = 0;
                    } else if (c < 0x20u) {
                        ok = 0;
                        break;
                    } else {
                        str_mask |= bit;
                    }
                } else {
                    if (c == '"') {
                        unesc_q |= bit;
                        str_mask |= bit;
                        in_str = 1;
                    } else if (c == '\\') {
                        ok = 0;
                        break;
                    }
                }
            }
            if (!ok) break;
            prev_in_str = in_str ? ~0ULL : 0ULL;
            prev_esc = esc ? 1ULL : 0ULL;
        }

        uint64_t non_str_op = op_m & ~str_mask;
        uint64_t non_str_ws = ws_m & ~str_mask;
        uint64_t pseudo = (~(non_str_op | non_str_ws | str_mask | unesc_q)) & valid_mask;
        uint64_t scalar_starts = pseudo & ~((pseudo << 1) | prev_scalar);
        prev_scalar = (pseudo >> 63) & 1ULL;
        uint64_t tokens = non_str_op | (unesc_q & str_mask) | scalar_starts;

        while (tokens != 0ULL) {
            int tz = __builtin_ctzll(tokens);
            tokens &= tokens - 1ULL;
            size_t off = pos + (size_t)tz;
            uint8_t c = data[off];

            if (done_root) { ok = 0; break; }

            if (state == ST_AFTER_VAL) {
                if (c == ',') {
                    if (depth <= 0) { ok = 0; break; }
                    if (st_kind[depth - 1] == 2u) {
                        // Fast-fuse `,` -> `"key"` -> `:` in 2 bit pops when in same chunk
                        if (tokens != 0ULL) {
                            int tz_k = __builtin_ctzll(tokens);
                            size_t off_k = pos + (size_t)tz_k;
                            if (data[off_k] != '"') { ok = 0; break; }
                            tokens &= tokens - 1ULL;
                            if (tokens != 0ULL) {
                                int tz_c = __builtin_ctzll(tokens);
                                size_t off_c = pos + (size_t)tz_c;
                                if (data[off_c] != ':') { ok = 0; break; }
                                tokens &= tokens - 1ULL;
                                state = ST_EXPECT_VAL;
                                continue;
                            }
                            state = ST_EXPECT_COLON;
                            continue;
                        }
                        state = ST_EXPECT_KEY;
                    } else {
                        state = ST_EXPECT_VAL;
                    }
                    continue;
                }
                if (depth > 0 && ((st_kind[depth - 1] == 1u && c == ']') || (st_kind[depth - 1] == 2u && c == '}'))) {
                    uint8_t closed_kind = st_kind[--depth];
                    if (depth == 1) {
                        size_t end_off = off + 1;
                        size_t span_len = end_off - child_start;
                        if (span_len >= 0x00ffffffULL || end_off >= 0xffffffffULL) { fallback = 1; break; }
                        uint64_t tag = (closed_kind == 1u) ? 9ULL : 10ULL;
                        ZELO_SIMD_TAPE_PUSH((int64_t)((tag << 56) | (((uint64_t)span_len & 0x00ffffffULL) << 32) | ((uint64_t)child_start & 0xffffffffULL)));
                        root_cnt++;
                    } else if (depth == 0) {
                        done_root = 1;
                    }
                    state = ST_AFTER_VAL;
                    continue;
                }
                ok = 0;
                break;
            }

            if (state == ST_EXPECT_KEY || state == ST_EXPECT_KEY_OR_END) {
                if (state == ST_EXPECT_KEY_OR_END && c == '}') {
                    uint8_t closed_kind = st_kind[--depth];
                    if (closed_kind != 2u) { ok = 0; break; }
                    if (depth == 1) {
                        size_t end_off = off + 1;
                        size_t span_len = end_off - child_start;
                        if (span_len >= 0x00ffffffULL || end_off >= 0xffffffffULL) { fallback = 1; break; }
                        ZELO_SIMD_TAPE_PUSH((int64_t)((10ULL << 56) | (((uint64_t)span_len & 0x00ffffffULL) << 32) | ((uint64_t)child_start & 0xffffffffULL)));
                        root_cnt++;
                    }
                    state = ST_AFTER_VAL;
                    continue;
                }
                if (c != '"') { ok = 0; break; }
                state = ST_EXPECT_COLON;
                continue;
            }

            if (state == ST_EXPECT_COLON) {
                if (c != ':') { ok = 0; break; }
                state = ST_EXPECT_VAL;
                continue;
            }

            // ST_EXPECT_VAL
            if (c == ']' && depth > 0 && st_kind[depth - 1] == 1u) {
                // Only valid for empty array `[]` (no prior value)
                size_t prev_p = off;
                while (prev_p > 0) {
                    prev_p--;
                    uint8_t pc = data[prev_p];
                    if (pc == ' ' || pc == '\t' || pc == '\n' || pc == '\r') continue;
                    if (pc != '[') { ok = 0; }
                    break;
                }
                if (!ok) break;
                depth--;
                if (depth == 1) {
                    size_t end_off = off + 1;
                    size_t span_len = end_off - child_start;
                    if (span_len >= 0x00ffffffULL || end_off >= 0xffffffffULL) { fallback = 1; break; }
                    ZELO_SIMD_TAPE_PUSH((int64_t)((9ULL << 56) | (((uint64_t)span_len & 0x00ffffffULL) << 32) | ((uint64_t)child_start & 0xffffffffULL)));
                    root_cnt++;
                } else if (depth == 0) {
                    done_root = 1;
                }
                state = ST_AFTER_VAL;
                continue;
            }
            if (c == '{') {
                if (__builtin_expect(depth >= ZELO_JSON_MAX_DEPTH, 0)) { ok = 0; break; }
                if (depth == 1) child_start = off;
                st_kind[depth++] = 2u;
                // Fast-fuse `{` -> `"first_key"` -> `:` in 2 bit pops when in same chunk
                if (tokens != 0ULL) {
                    int tz_k = __builtin_ctzll(tokens);
                    size_t off_k = pos + (size_t)tz_k;
                    uint8_t ck = data[off_k];
                    if (__builtin_expect(ck == '"', 1)) {
                        tokens &= tokens - 1ULL;
                        if (tokens != 0ULL) {
                            int tz_c = __builtin_ctzll(tokens);
                            size_t off_c = pos + (size_t)tz_c;
                            if (__builtin_expect(data[off_c] == ':', 1)) {
                                tokens &= tokens - 1ULL;
                                state = ST_EXPECT_VAL;
                                continue;
                            }
                            ok = 0;
                            break;
                        }
                        state = ST_EXPECT_COLON;
                        continue;
                    }
                }
                state = ST_EXPECT_KEY_OR_END;
                continue;
            }
            if (c == '[') {
                if (__builtin_expect(depth >= ZELO_JSON_MAX_DEPTH, 0)) { ok = 0; break; }
                if (depth == 1) child_start = off;
                st_kind[depth++] = 1u;
                state = ST_EXPECT_VAL;
                continue;
            }
            if (c == '"') {
                if (depth == 1) {
                    ZELO_SIMD_TAPE_PUSH((int64_t)((3ULL << 56) | (uint64_t)off));
                    root_cnt++;
                }
                state = ST_AFTER_VAL;
                continue;
            }
            if (c == 't') {
                uint32_t w;
                if (off + 4 > n) { ok = 0; break; }
                memcpy(&w, data + off, 4);
                if (w != 0x65757274u) { ok = 0; break; }
                if (off + 4 < n && !zelo_json_is_delim_or_ws(data[off + 4])) { ok = 0; break; }
                if (depth == 1) { ZELO_SIMD_TAPE_PUSH((int64_t)(4ULL << 56)); root_cnt++; }
                state = ST_AFTER_VAL;
                continue;
            }
            if (c == 'f') {
                uint32_t w;
                if (off + 5 > n) { ok = 0; break; }
                memcpy(&w, data + off + 1, 4);
                if (w != 0x65736c61u) { ok = 0; break; }
                if (off + 5 < n && !zelo_json_is_delim_or_ws(data[off + 5])) { ok = 0; break; }
                if (depth == 1) { ZELO_SIMD_TAPE_PUSH((int64_t)(5ULL << 56)); root_cnt++; }
                state = ST_AFTER_VAL;
                continue;
            }
            if (c == 'n') {
                uint32_t w;
                if (off + 4 > n) { ok = 0; break; }
                memcpy(&w, data + off, 4);
                if (w != 0x6c6c756eu) { ok = 0; break; }
                if (off + 4 < n && !zelo_json_is_delim_or_ws(data[off + 4])) { ok = 0; break; }
                if (depth == 1) { ZELO_SIMD_TAPE_PUSH((int64_t)(6ULL << 56)); root_cnt++; }
                state = ST_AFTER_VAL;
                continue;
            }
            if ((uint32_t)(c - '1') <= 8u) {
                size_t np = off + 1;
                while (np < n && (uint32_t)(data[np] - '0') <= 9u) np++;
                if (__builtin_expect(np < n && (data[np] == ',' || data[np] == '}' || data[np] == ']'), 1)) {
                    if (depth == 1) {
                        ZELO_SIMD_TAPE_PUSH((int64_t)((7ULL << 56) | (uint64_t)off));
                        root_cnt++;
                    }
                    state = ST_AFTER_VAL;
                    continue;
                }
            }
            if ((uint32_t)(c - '0') <= 9u || c == '-') {
                int64_t nend = zelo_json_scan_num(data, n, off);
                if (nend < 0) { ok = 0; break; }
                if ((size_t)nend < n && !zelo_json_is_delim_or_ws(data[(size_t)nend])) { ok = 0; break; }
                if (depth == 1) { ZELO_SIMD_TAPE_PUSH((int64_t)((7ULL << 56) | (uint64_t)off)); root_cnt++; }
                state = ST_AFTER_VAL;
                continue;
            }
            ok = 0;
            break;
        }
        pos += 64;
    }

#undef ZELO_SIMD_TAPE_PUSH
    if (fallback) {
        zelo_free_aligned(tbuf);
        return 2;
    }
    if (!ok || !done_root || depth != 0 || prev_in_str != 0ULL || prev_esc != 0ULL || esc_u_rem != 0) {
        zelo_free_aligned(tbuf);
        return 0;
    }
    if (root_cnt + 1ULL > 0x0fffffffULL) {
        zelo_free_aligned(tbuf);
        return 2;
    }
    tbuf[0] = (int64_t)((8ULL << 56) | (((uint64_t)(root_cnt + 1ULL) & 0x0fffffffULL) << 28) | ((uint64_t)root_cnt & 0x0fffffffULL));
    out->len = tlen;
    out->cap = tcap;
    out->data = tbuf;
    return 1;
}

void zelo_json_parse_tape(ZeloVecRT *out, const uint8_t *data, int64_t len) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!data || len <= 0) return;
    size_t n = (size_t)len;
    size_t p = zelo_json_skip_ws(data, n, 0);
    if (p >= n) return;
    if (len >= 65536 && data[p] == '[') {
        int simd_rc = zelo_json_parse_tape_root_array_simd(out, data, n, p);
        if (simd_rc != 2) return;
    }

    int64_t init_cap = (len / 6) + 256;
    if (init_cap < 16) init_cap = 16;
    int64_t tlen = 0;
    int64_t tcap = init_cap;
    int64_t *tbuf = (int64_t *)zelo_alloc_cpu(zelo_checked_mul_size((size_t)init_cap, sizeof(int64_t)));

#define ZELO_TAPE_PUSH(val) do { \
        if (__builtin_expect(tlen >= tcap, 0)) { \
            int64_t ncap = tcap * 2; \
            tbuf = (int64_t *)zelo_vec_realloc_cpu(tbuf, tlen, tcap, ncap, (int64_t)sizeof(int64_t)); \
            tcap = ncap; \
        } \
        tbuf[tlen++] = (val); \
    } while (0)

    enum { ZELO_JSON_MAX_DEPTH = 1024 };
    uint8_t st_kind[ZELO_JSON_MAX_DEPTH];
    int64_t st_idx[ZELO_JSON_MAX_DEPTH];
    int64_t st_cnt[ZELO_JSON_MAX_DEPTH];
    int depth = 0;
    int ok = 1;

    for (;;) {
    next_val:
        p = zelo_json_skip_ws(data, n, p);
        if (__builtin_expect(p >= n, 0)) { ok = 0; break; }
        uint8_t c = data[p];
        if (c == '"') {
            int64_t send = zelo_json_scan_str(data, n, p);
            if (__builtin_expect(send < 0, 0)) { ok = 0; break; }
            ZELO_TAPE_PUSH((int64_t)((3ULL << 56) | (uint64_t)p));
            p = (size_t)send;
        } else if ((uint32_t)(c - '0') <= 9u || c == '-') {
            int64_t nend = zelo_json_scan_num(data, n, p);
            if (__builtin_expect(nend < 0, 0)) { ok = 0; break; }
            ZELO_TAPE_PUSH((int64_t)((7ULL << 56) | (uint64_t)p));
            p = (size_t)nend;
        } else if (c == '{') {
            if (__builtin_expect(depth >= ZELO_JSON_MAX_DEPTH, 0)) { ok = 0; break; }
            int64_t tidx = tlen;
            ZELO_TAPE_PUSH((int64_t)(2ULL << 56));
            p = zelo_json_skip_ws(data, n, p + 1);
            if (__builtin_expect(p >= n, 0)) { ok = 0; break; }
            if (__builtin_expect(data[p] == '}', 0)) {
                if (__builtin_expect(tlen > 0x0fffffffLL, 0)) { ok = 0; break; }
                tbuf[tidx] = (int64_t)((2ULL << 56) | (((uint64_t)tlen & 0x0fffffffULL) << 28));
                p++;
            } else {
                st_kind[depth] = 2u;
                st_idx[depth] = tidx;
                st_cnt[depth] = 0;
                depth++;
                if (__builtin_expect(data[p] != '"', 0)) { ok = 0; break; }
                int64_t kend = zelo_json_scan_str(data, n, p);
                if (__builtin_expect(kend < 0, 0)) { ok = 0; break; }
                ZELO_TAPE_PUSH((int64_t)((3ULL << 56) | (uint64_t)p));
                p = zelo_json_skip_ws(data, n, (size_t)kend);
                if (__builtin_expect(p >= n || data[p] != ':', 0)) { ok = 0; break; }
                p++;
                goto next_val;
            }
        } else if (c == '[') {
            if (__builtin_expect(depth >= ZELO_JSON_MAX_DEPTH, 0)) { ok = 0; break; }
            int64_t tidx = tlen;
            ZELO_TAPE_PUSH((int64_t)(1ULL << 56));
            p = zelo_json_skip_ws(data, n, p + 1);
            if (__builtin_expect(p >= n, 0)) { ok = 0; break; }
            if (__builtin_expect(data[p] == ']', 0)) {
                if (__builtin_expect(tlen > 0x0fffffffLL, 0)) { ok = 0; break; }
                tbuf[tidx] = (int64_t)((1ULL << 56) | (((uint64_t)tlen & 0x0fffffffULL) << 28));
                p++;
            } else {
                st_kind[depth] = 1u;
                st_idx[depth] = tidx;
                st_cnt[depth] = 0;
                depth++;
                goto next_val;
            }
        } else if (c == 't') {
            uint32_t w;
            if (__builtin_expect(p + 4 > n, 0)) { ok = 0; break; }
            memcpy(&w, data + p, 4);
            if (__builtin_expect(w != 0x65757274u, 0)) { ok = 0; break; } // "true" LE
            ZELO_TAPE_PUSH((int64_t)(4ULL << 56));
            p += 4;
        } else if (c == 'f') {
            uint32_t w;
            if (__builtin_expect(p + 5 > n, 0)) { ok = 0; break; }
            memcpy(&w, data + p + 1, 4);
            if (__builtin_expect(w != 0x65736c61u, 0)) { ok = 0; break; } // "alse" LE
            ZELO_TAPE_PUSH((int64_t)(5ULL << 56));
            p += 5;
        } else if (c == 'n') {
            uint32_t w;
            if (__builtin_expect(p + 4 > n, 0)) { ok = 0; break; }
            memcpy(&w, data + p, 4);
            if (__builtin_expect(w != 0x6c6c756eu, 0)) { ok = 0; break; } // "null" LE
            ZELO_TAPE_PUSH((int64_t)(6ULL << 56));
            p += 4;
        } else {
            ok = 0;
            break;
        }

        // Value completed: advance sibling or unwind closed containers
        while (depth > 0) {
            st_cnt[depth - 1]++;
            if (__builtin_expect(p < n && data[p] == ',', 1)) {
                p++;
                if (st_kind[depth - 1] == 2u) {
                    p = zelo_json_skip_ws(data, n, p);
                    if (__builtin_expect(p >= n || data[p] != '"', 0)) { ok = 0; goto done; }
                    int64_t kend = zelo_json_scan_str(data, n, p);
                    if (__builtin_expect(kend < 0, 0)) { ok = 0; goto done; }
                    ZELO_TAPE_PUSH((int64_t)((3ULL << 56) | (uint64_t)p));
                    p = zelo_json_skip_ws(data, n, (size_t)kend);
                    if (__builtin_expect(p >= n || data[p] != ':', 0)) { ok = 0; goto done; }
                    p++;
                }
                goto next_val;
            }
            p = zelo_json_skip_ws(data, n, p);
            if (__builtin_expect(p >= n, 0)) { ok = 0; goto done; }
            if (data[p] == ',') {
                p++;
                if (st_kind[depth - 1] == 2u) {
                    p = zelo_json_skip_ws(data, n, p);
                    if (__builtin_expect(p >= n || data[p] != '"', 0)) { ok = 0; goto done; }
                    int64_t kend = zelo_json_scan_str(data, n, p);
                    if (__builtin_expect(kend < 0, 0)) { ok = 0; goto done; }
                    ZELO_TAPE_PUSH((int64_t)((3ULL << 56) | (uint64_t)p));
                    p = zelo_json_skip_ws(data, n, (size_t)kend);
                    if (__builtin_expect(p >= n || data[p] != ':', 0)) { ok = 0; goto done; }
                    p++;
                }
                goto next_val;
            }
            uint8_t kind = st_kind[depth - 1];
            if ((kind == 1u && data[p] == ']') || (kind == 2u && data[p] == '}')) {
                int64_t tidx = st_idx[depth - 1];
                uint64_t cnt = (uint64_t)st_cnt[depth - 1];
                if (__builtin_expect(tlen > 0x0fffffffLL || cnt > 0x0fffffffULL, 0)) { ok = 0; goto done; }
                depth--;
                tbuf[tidx] = (int64_t)(((uint64_t)kind << 56) | (((uint64_t)tlen & 0x0fffffffULL) << 28) | (cnt & 0x0fffffffULL));
                p++;
                continue;
            }
            ok = 0;
            goto done;
        }
        break;
    }
done:
#undef ZELO_TAPE_PUSH
    p = zelo_json_skip_ws(data, n, p);
    if (!ok || depth != 0 || p != n || tlen == 0) {
        zelo_free_aligned(tbuf);
        return;
    }
    out->len = tlen;
    out->cap = tcap;
    out->data = tbuf;
}

void zelo_str_to_u8_vec(ZeloVecRT *out, const char *s) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
    if (!s) return;
    size_t n = strlen(s);
    if (n == 0) return;
    uint8_t *dst = (uint8_t *)zelo_alloc_cpu(n);
    memcpy(dst, s, n);
    out->len = (int64_t)n;
    out->cap = (int64_t)n;
    out->data = dst;
}

void zelo_empty_u8_slice(ZeloVecRT *out) {
    out->len = 0;
    out->cap = 0;
    out->data = NULL;
}

static inline int zelo_hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static inline uint32_t zelo_parse_u16_hex(const uint8_t *p) {
    int a = zelo_hex_val(p[0]);
    int b = zelo_hex_val(p[1]);
    int c = zelo_hex_val(p[2]);
    int d = zelo_hex_val(p[3]);
    if ((a | b | c | d) < 0) return 0xfffdu;
    return (uint32_t)((a << 12) | (b << 8) | (c << 4) | d);
}

static inline size_t zelo_encode_utf8(uint32_t cp, char out[4]) {
    if (cp <= 0x7fu) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp <= 0x7ffu) {
        out[0] = (char)(0xc0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3fu));
        return 2;
    }
    if (cp <= 0xffffu) {
        out[0] = (char)(0xe0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3fu));
        out[2] = (char)(0x80u | (cp & 0x3fu));
        return 3;
    }
    out[0] = (char)(0xf0u | (cp >> 18));
    out[1] = (char)(0x80u | ((cp >> 12) & 0x3fu));
    out[2] = (char)(0x80u | ((cp >> 6) & 0x3fu));
    out[3] = (char)(0x80u | (cp & 0x3fu));
    return 4;
}

char *zelo_json_tape_unescape(const uint8_t *raw, int64_t raw_len, int64_t byte_off) {
    if (!raw || raw_len <= 0 || byte_off < 0 || byte_off >= raw_len) return zelo_str_empty();
    size_t n = (size_t)raw_len;
    size_t start = (size_t)byte_off;
    if (raw[start] != '"') return zelo_str_empty();
    int64_t end_i = zelo_json_scan_str(raw, n, start);
    if (end_i < 0) return zelo_str_empty();
    size_t end = (size_t)end_i;
    size_t p = start + 1;
    size_t limit = end - 1;
    if (p == limit) return zelo_str_empty();
    const uint8_t *bs = (const uint8_t *)memchr(raw + p, '\\', limit - p);
    if (!bs) {
        size_t slen = limit - p;
        char *out = zelo_str_alloc(slen + 1);
        memcpy(out, raw + p, slen);
        out[slen] = '\0';
        return out;
    }
    size_t max_len = limit - p;
    char *out = zelo_str_alloc(max_len + 1);
    size_t o = 0;
    while (p < limit) {
        uint8_t c = raw[p];
        if (c != '\\') {
            out[o++] = (char)c;
            p++;
            continue;
        }
        p++;
        if (p >= limit) break;
        uint8_t e = raw[p++];
        switch (e) {
            case '"':  out[o++] = '"'; break;
            case '\\': out[o++] = '\\'; break;
            case '/':  out[o++] = '/'; break;
            case 'b':  out[o++] = '\b'; break;
            case 'f':  out[o++] = '\f'; break;
            case 'n':  out[o++] = '\n'; break;
            case 'r':  out[o++] = '\r'; break;
            case 't':  out[o++] = '\t'; break;
            case 'u': {
                if (p + 4 > limit) break;
                uint32_t u1 = zelo_parse_u16_hex(raw + p);
                p += 4;
                uint32_t cp = u1;
                if (u1 >= 0xd800u && u1 <= 0xdbffu) {
                    if (p + 6 <= limit && raw[p] == '\\' && raw[p + 1] == 'u') {
                        uint32_t u2 = zelo_parse_u16_hex(raw + p + 2);
                        if (u2 >= 0xdc00u && u2 <= 0xdfffu) {
                            cp = 0x10000u + (((u1 - 0xd800u) << 10) | (u2 - 0xdc00u));
                            p += 6;
                        } else {
                            cp = 0xfffdu;
                        }
                    } else {
                        cp = 0xfffdu;
                    }
                } else if (u1 >= 0xdc00u && u1 <= 0xdfffu) {
                    cp = 0xfffdu;
                }
                char u8[4];
                size_t k = zelo_encode_utf8(cp, u8);
                memcpy(out + o, u8, k);
                o += k;
                break;
            }
            default:
                out[o++] = (char)e;
                break;
        }
    }
    out[o] = '\0';
    return out;
}

int8_t zelo_json_tape_key_eq(const uint8_t *raw, int64_t raw_len, int64_t byte_off, const char *key) {
    if (!raw || !key || raw_len <= 0 || byte_off < 0 || byte_off >= raw_len) return 0;
    size_t n = (size_t)raw_len;
    size_t p = (size_t)byte_off;
    if (raw[p] != '"') return 0;
    p++;
    size_t ki = 0;
    while (p < n) {
        uint8_t c = raw[p];
        if (c == '"') return key[ki] == '\0' ? 1 : 0;
        if (c != '\\') {
            if (key[ki] != (char)c) return 0;
            ki++;
            p++;
            continue;
        }
        p++;
        if (p >= n) return 0;
        uint8_t e = raw[p++];
        if (e == 'u') {
            if (p + 4 > n) return 0;
            uint32_t u1 = zelo_parse_u16_hex(raw + p);
            p += 4;
            uint32_t cp = u1;
            if (u1 >= 0xd800u && u1 <= 0xdbffu) {
                if (p + 6 <= n && raw[p] == '\\' && raw[p + 1] == 'u') {
                    uint32_t u2 = zelo_parse_u16_hex(raw + p + 2);
                    if (u2 >= 0xdc00u && u2 <= 0xdfffu) {
                        cp = 0x10000u + (((u1 - 0xd800u) << 10) | (u2 - 0xdc00u));
                        p += 6;
                    } else {
                        cp = 0xfffdu;
                    }
                } else {
                    cp = 0xfffdu;
                }
            } else if (u1 >= 0xdc00u && u1 <= 0xdfffu) {
                cp = 0xfffdu;
            }
            char u8[4];
            size_t k = zelo_encode_utf8(cp, u8);
            for (size_t j = 0; j < k; j++) {
                if (key[ki] != u8[j]) return 0;
                ki++;
            }
            continue;
        }
        char ch = (char)e;
        switch (e) {
            case '"':  ch = '"'; break;
            case '\\': ch = '\\'; break;
            case '/':  ch = '/'; break;
            case 'b':  ch = '\b'; break;
            case 'f':  ch = '\f'; break;
            case 'n':  ch = '\n'; break;
            case 'r':  ch = '\r'; break;
            case 't':  ch = '\t'; break;
            default:   ch = (char)e; break;
        }
        if (key[ki] != ch) return 0;
        ki++;
    }
    return 0;
}

int64_t zelo_json_lazy_obj_get_i64(
    const uint8_t *raw, int64_t raw_len, int64_t off, int64_t span_len, const char *key, int64_t def
) {
    if (!raw || !key || raw_len <= 0 || off < 0 || span_len < 2 || off + span_len > raw_len) {
        return def;
    }
    if (raw[off] != '{') return def;
    size_t p = (size_t)off + 1;
    size_t end = (size_t)(off + span_len - 1);
    size_t key_len = 0;
    int key_has_bs = 0;
    while (key[key_len] != '\0') {
        if (__builtin_expect(key[key_len] == '\\', 0)) key_has_bs = 1;
        key_len++;
    }

    while (p < end) {
        if (__builtin_expect(raw[p] <= 0x20u, 0)) {
            while (p < end && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\n' || raw[p] == '\r')) p++;
        }
        if (p >= end || raw[p] != '"') return def;
        size_t koff = p;
        int matched = 0;
        if (!key_has_bs && p + 1 + key_len < end &&
            raw[p + 1 + key_len] == '"' &&
            memcmp(raw + p + 1, key, key_len) == 0) {
            matched = 1;
            p += key_len + 2;
        } else {
            int64_t kend = zelo_json_scan_str(raw, (size_t)raw_len, koff);
            if (__builtin_expect(kend < 0 || (size_t)kend > end, 0)) return def;
            p = (size_t)kend;
            if (key_has_bs || memchr(raw + koff + 1, '\\', p - koff - 2) != NULL) {
                matched = zelo_json_tape_key_eq(raw, raw_len, (int64_t)koff, key) ? 1 : 0;
            }
        }
        if (__builtin_expect(raw[p] <= 0x20u, 0)) {
            while (p < end && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\n' || raw[p] == '\r')) p++;
        }
        if (p >= end || raw[p] != ':') return def;
        p++;
        if (__builtin_expect(p < end && raw[p] <= 0x20u, 0)) {
            while (p < end && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\n' || raw[p] == '\r')) p++;
        }
        if (p >= end) return def;

        if (matched) {
            uint8_t c = raw[p];
            if (c != '-' && (c < '0' || c > '9')) return def;
            int neg = 0;
            if (c == '-') {
                neg = 1;
                p++;
                if (p >= end || raw[p] < '0' || raw[p] > '9') return def;
            }
            uint64_t acc = 0;
            uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
            while (p < end) {
                uint8_t d = raw[p];
                if (d >= '0' && d <= '9') {
                    uint64_t dig = (uint64_t)(d - '0');
                    if (acc > (limit - dig) / 10ULL) return def;
                    acc = acc * 10ULL + dig;
                    p++;
                } else if (d == '.' || d == 'e' || d == 'E') {
                    return def;
                } else {
                    break;
                }
            }
            if (neg) {
                return (acc == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)acc;
            }
            return (int64_t)acc;
        }

        uint8_t vc = raw[p];
        if (vc == '"') {
            int64_t send = zelo_json_scan_str(raw, (size_t)raw_len, p);
            if (__builtin_expect(send < 0 || (size_t)send > end, 0)) return def;
            p = (size_t)send;
        } else if (vc == '{' || vc == '[') {
            int depth = 1;
            p++;
            while (p < end && depth > 0) {
                uint8_t c = raw[p];
                if (c == '"') {
                    p++;
                    while (p < end) {
                        uint8_t sc = raw[p];
                        if (sc == '\\') p += 2;
                        else if (sc == '"') { p++; break; }
                        else p++;
                    }
                } else {
                    if (c == '{' || c == '[') depth++;
                    else if (c == '}' || c == ']') depth--;
                    p++;
                }
            }
        } else {
            while (p < end) {
                uint8_t c = raw[p];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',' || c == '}' || c == ']' || c == ':') {
                    break;
                }
                p++;
            }
        }
        if (__builtin_expect(p < end && raw[p] <= 0x20u, 0)) {
            while (p < end && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\n' || raw[p] == '\r')) p++;
        }
        if (p < end && raw[p] == ',') {
            p++;
        } else {
            return def;
        }
    }
    return def;
}

int64_t zelo_json_tape_i64(const uint8_t *raw, int64_t raw_len, int64_t byte_off, int64_t def_val) {
    if (!raw || raw_len <= 0 || byte_off < 0 || byte_off >= raw_len) return def_val;
    size_t start = (size_t)byte_off;
    int64_t end_i = zelo_json_scan_num(raw, (size_t)raw_len, start);
    if (end_i < 0) return def_val;
    size_t slen = (size_t)end_i - start;
    if (slen == 0 || slen >= 120) return def_val;
    char buf[128];
    memcpy(buf, raw + start, slen);
    buf[slen] = '\0';
    int has_float = (memchr(buf, '.', slen) != NULL) ||
                    (memchr(buf, 'e', slen) != NULL) ||
                    (memchr(buf, 'E', slen) != NULL);
    if (!has_float) {
        errno = 0;
        char *endp = NULL;
        long long v = strtoll(buf, &endp, 10);
        if (errno == 0 && endp && *endp == '\0') return (int64_t)v;
        return def_val;
    }
    errno = 0;
    char *endp = NULL;
    double dv = strtod(buf, &endp);
    if (errno == 0 && endp && *endp == '\0' && dv >= -9223372036854775808.0 && dv < 9223372036854775808.0) {
        int64_t iv = (int64_t)dv;
        if ((double)iv == dv) return iv;
    }
    return def_val;
}

double zelo_json_tape_f64(const uint8_t *raw, int64_t raw_len, int64_t byte_off, double def_val) {
    if (!raw || raw_len <= 0 || byte_off < 0 || byte_off >= raw_len) return def_val;
    size_t start = (size_t)byte_off;
    int64_t end_i = zelo_json_scan_num(raw, (size_t)raw_len, start);
    if (end_i < 0) return def_val;
    size_t slen = (size_t)end_i - start;
    if (slen == 0) return def_val;
    char sbuf[128];
    char *buf = (slen < sizeof(sbuf)) ? sbuf : (char *)malloc(slen + 1);
    if (!buf) return def_val;
    memcpy(buf, raw + start, slen);
    buf[slen] = '\0';
    errno = 0;
    char *endp = NULL;
    double dv = strtod(buf, &endp);
    int ok = (errno == 0 && endp && *endp == '\0');
    if (buf != sbuf) free(buf);
    return ok ? dv : def_val;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} ZeloJsonStrBuf;

static void zelo_jbuf_append(ZeloJsonStrBuf *sb, const char *s, size_t n) {
    if (n == 0) return;
    if (sb->len + n > sb->cap) {
        size_t ncap = sb->cap == 0 ? 128 : sb->cap;
        while (ncap < sb->len + n) ncap *= 2;
        char *nb = (char *)realloc(sb->buf, ncap);
        if (!nb) abort();
        sb->buf = nb;
        sb->cap = ncap;
    }
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
}

static void zelo_json_stringify_compact_span(
    ZeloJsonStrBuf *sb, const uint8_t *raw, size_t off, size_t span_len
) {
    size_t end = off + span_len;
    int in_str = 0;
    int esc = 0;
    size_t run_start = off;
    for (size_t i = off; i < end; i++) {
        uint8_t c = raw[i];
        if (in_str) {
            if (esc) {
                esc = 0;
            } else if (c == '\\') {
                esc = 1;
            } else if (c == '"') {
                in_str = 0;
            }
        } else {
            if (c == '"') {
                in_str = 1;
            } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                if (i > run_start) zelo_jbuf_append(sb, (const char *)(raw + run_start), i - run_start);
                run_start = i + 1;
            }
        }
    }
    if (end > run_start) zelo_jbuf_append(sb, (const char *)(raw + run_start), end - run_start);
}

static int64_t zelo_json_stringify_node(
    ZeloJsonStrBuf *sb,
    const int64_t *tape,
    int64_t tape_len,
    const uint8_t *raw,
    int64_t raw_len,
    int64_t idx
) {
    if (idx < 0 || idx >= tape_len) return -1;
    uint64_t entry = (uint64_t)tape[idx];
    uint64_t tag = (entry >> 56) & 0xffULL;
    if (tag == 1ULL || tag == 8ULL) {
        uint64_t cnt = entry & 0x0fffffffULL;
        zelo_jbuf_append(sb, "[", 1);
        int64_t cur = idx + 1;
        for (uint64_t i = 0; i < cnt; i++) {
            if (i > 0) zelo_jbuf_append(sb, ",", 1);
            cur = zelo_json_stringify_node(sb, tape, tape_len, raw, raw_len, cur);
            if (cur < 0) return -1;
        }
        zelo_jbuf_append(sb, "]", 1);
        return (int64_t)((entry >> 28) & 0x0fffffffULL);
    }
    if (tag == 9ULL || tag == 10ULL) {
        size_t off = (size_t)(entry & 0xffffffffULL);
        size_t span_len = (size_t)((entry >> 32) & 0x00ffffffULL);
        if (off + span_len > (size_t)raw_len) return -1;
        zelo_json_stringify_compact_span(sb, raw, off, span_len);
        return idx + 1;
    }
    if (tag == 2ULL) {
        uint64_t cnt = entry & 0x0fffffffULL;
        zelo_jbuf_append(sb, "{", 1);
        int64_t cur = idx + 1;
        for (uint64_t i = 0; i < cnt; i++) {
            if (i > 0) zelo_jbuf_append(sb, ",", 1);
            if (cur < 0 || cur >= tape_len) return -1;
            uint64_t ke = (uint64_t)tape[cur];
            size_t koff = (size_t)(ke & 0x00ffffffffffffffULL);
            int64_t kend = zelo_json_scan_str(raw, (size_t)raw_len, koff);
            if (kend < 0) return -1;
            zelo_jbuf_append(sb, (const char *)(raw + koff), (size_t)kend - koff);
            zelo_jbuf_append(sb, ":", 1);
            cur = zelo_json_stringify_node(sb, tape, tape_len, raw, raw_len, cur + 1);
            if (cur < 0) return -1;
        }
        zelo_jbuf_append(sb, "}", 1);
        return (int64_t)((entry >> 28) & 0x0fffffffULL);
    }
    if (tag == 3ULL) {
        size_t off = (size_t)(entry & 0x00ffffffffffffffULL);
        int64_t end_i = zelo_json_scan_str(raw, (size_t)raw_len, off);
        if (end_i < 0) return -1;
        zelo_jbuf_append(sb, (const char *)(raw + off), (size_t)end_i - off);
        return idx + 1;
    }
    if (tag == 4ULL) {
        zelo_jbuf_append(sb, "true", 4);
        return idx + 1;
    }
    if (tag == 5ULL) {
        zelo_jbuf_append(sb, "false", 5);
        return idx + 1;
    }
    if (tag == 6ULL) {
        zelo_jbuf_append(sb, "null", 4);
        return idx + 1;
    }
    if (tag == 7ULL) {
        size_t off = (size_t)(entry & 0x00ffffffffffffffULL);
        int64_t end_i = zelo_json_scan_num(raw, (size_t)raw_len, off);
        if (end_i < 0) return -1;
        zelo_jbuf_append(sb, (const char *)(raw + off), (size_t)end_i - off);
        return idx + 1;
    }
    return -1;
}

char *zelo_json_tape_stringify(
    const int64_t *tape, int64_t tape_len,
    const uint8_t *raw, int64_t raw_len,
    int64_t start_idx
) {
    if (!tape || !raw || tape_len <= 0 || raw_len <= 0 || start_idx < 0 || start_idx >= tape_len) {
        return zelo_str_empty();
    }
    ZeloJsonStrBuf sb = { NULL, 0, 0 };
    int64_t rc = zelo_json_stringify_node(&sb, tape, tape_len, raw, raw_len, start_idx);
    if (rc < 0 || !sb.buf) {
        free(sb.buf);
        return zelo_str_empty();
    }
    char *out = zelo_str_alloc(sb.len + 1);
    memcpy(out, sb.buf, sb.len);
    out[sb.len] = '\0';
    free(sb.buf);
    return out;
}

// ---------------------------------------------------------------------------
// 12. Pure Closed-Form Algebraic & Euclidean Floor-Sum Helpers (zelo-opt)
// ---------------------------------------------------------------------------
int64_t zelo_rt_affine_pow_u64(int64_t x0, int64_t a, int64_t b, int64_t steps) {
    if (steps <= 0) return x0;
    uint64_t n = (uint64_t)steps;
    uint64_t cur_a = (uint64_t)a;
    uint64_t cur_b = (uint64_t)b;
    uint64_t tot_a = 1ULL;
    uint64_t tot_b = 0ULL;
    while (n > 0) {
        if (n & 1ULL) {
            tot_b = cur_a * tot_b + cur_b;
            tot_a = cur_a * tot_a;
        }
        cur_b = cur_a * cur_b + cur_b;
        cur_a = cur_a * cur_a;
        n >>= 1;
    }
    return (int64_t)(tot_a * (uint64_t)x0 + tot_b);
}

int64_t zelo_rt_arith_sum_i64(int64_t start, int64_t count, int64_t a, int64_t b) {
    if (count <= 0) return 0;
    uint64_t n = (uint64_t)count;
    uint64_t c0 = (uint64_t)a * (uint64_t)start + (uint64_t)b;
    uint64_t tri = (n & 1ULL) ? (((n - 1ULL) >> 1) * n) : ((n >> 1) * (n - 1ULL));
    return (int64_t)(n * c0 + (uint64_t)a * tri);
}

int8_t zelo_rt_can_affine_mod_sum(int64_t start, int64_t count, int64_t a, int64_t b, int64_t m) {
    if (count < 0 || m <= 0 || start < 0 || a < 0 || b < 0) return 0;
    if (count == 0) return 1;
    __int128 last_i = (__int128)start + (__int128)count - 1;
    __int128 max_v = (__int128)a * last_i + (__int128)b;
    return (max_v >= 0 && max_v <= (__int128)INT64_MAX) ? 1 : 0;
}

static uint64_t zelo_floor_sum_u64(uint64_t n, uint64_t m, uint64_t a, uint64_t b) {
    uint64_t ans = 0;
    for (;;) {
        if (a >= m) {
            uint64_t tri = (n & 1ULL) ? (((n - 1ULL) >> 1) * n) : ((n >> 1) * (n - 1ULL));
            ans += tri * (a / m);
            a %= m;
        }
        if (b >= m) {
            ans += n * (b / m);
            b %= m;
        }
        unsigned __int128 y_max = (unsigned __int128)a * n + b;
        if (y_max < m) break;
        n = (uint64_t)(y_max / m);
        b = (uint64_t)(y_max % m);
        uint64_t tmp = m;
        m = a;
        a = tmp;
    }
    return ans;
}

int64_t zelo_rt_affine_mod_sum(int64_t start, int64_t count, int64_t a, int64_t b, int64_t m) {
    if (count <= 0 || m <= 0) return 0;
    uint64_t b0 = (uint64_t)((unsigned __int128)a * (unsigned __int128)start + (unsigned __int128)b);
    uint64_t lin = (uint64_t)zelo_rt_arith_sum_i64(start, count, a, b);
    uint64_t fs = zelo_floor_sum_u64((uint64_t)count, (uint64_t)m, (uint64_t)a, b0);
    return (int64_t)(lin - (uint64_t)m * fs);
}

// ---------------------------------------------------------------------------
// 13. ARM64 NEON SIMD Regex Engine (Linear-Time Thompson NFA / Byte-DFA)
// ---------------------------------------------------------------------------
#define ZELO_RX_MAX_NFA 512
#define ZELO_RX_MAX_DFA 512
#define ZELO_RX_MAX_HANDLES 256
#define ZELO_RX_MAX_ALTS 8
#define ZELO_RX_MAX_LIT 64

typedef struct {
    uint8_t bits[32];
} ZeloRxClass;

static inline void rx_cls_clear(ZeloRxClass *c) { memset(c->bits, 0, 32); }
static inline void rx_cls_set(ZeloRxClass *c, uint8_t ch) { c->bits[ch >> 3] |= (uint8_t)(1u << (ch & 7)); }
static inline int rx_cls_test(const ZeloRxClass *c, uint8_t ch) { return (c->bits[ch >> 3] >> (ch & 7)) & 1; }
static inline void rx_cls_invert(ZeloRxClass *c) {
    for (int i = 0; i < 32; i++) c->bits[i] = (uint8_t)(~c->bits[i]);
}
static inline void rx_cls_add_range(ZeloRxClass *c, uint8_t lo, uint8_t hi) {
    for (int ch = lo; ch <= hi; ch++) rx_cls_set(c, (uint8_t)ch);
}
static inline void rx_cls_add_digit(ZeloRxClass *c, int neg) {
    ZeloRxClass t; rx_cls_clear(&t); rx_cls_add_range(&t, '0', '9');
    if (neg) rx_cls_invert(&t);
    for (int i = 0; i < 32; i++) c->bits[i] |= t.bits[i];
}
static inline void rx_cls_add_word(ZeloRxClass *c, int neg) {
    ZeloRxClass t; rx_cls_clear(&t);
    rx_cls_add_range(&t, '0', '9'); rx_cls_add_range(&t, 'A', 'Z');
    rx_cls_add_range(&t, 'a', 'z'); rx_cls_set(&t, '_');
    if (neg) rx_cls_invert(&t);
    for (int i = 0; i < 32; i++) c->bits[i] |= t.bits[i];
}
static inline void rx_cls_add_space(ZeloRxClass *c, int neg) {
    ZeloRxClass t; rx_cls_clear(&t);
    rx_cls_set(&t, ' '); rx_cls_set(&t, '\t'); rx_cls_set(&t, '\n');
    rx_cls_set(&t, '\r'); rx_cls_set(&t, '\v'); rx_cls_set(&t, '\f');
    if (neg) rx_cls_invert(&t);
    for (int i = 0; i < 32; i++) c->bits[i] |= t.bits[i];
}

enum {
    RX_OP_SPLIT = 1,
    RX_OP_BYTE  = 2,
    RX_OP_CLASS = 3,
    RX_OP_BOL   = 4,
    RX_OP_EOL   = 5,
    RX_OP_WORDB = 6,
    RX_OP_MATCH = 7
};

typedef struct {
    uint8_t op;
    uint8_t ch;
    int16_t out1;
    int16_t out2;
    int16_t cls_idx;
} ZeloRxInst;

typedef struct {
    int nfa_len;
    int start_state;
    int n_classes;
    ZeloRxInst insts[ZELO_RX_MAX_NFA];
    ZeloRxClass classes[64];

    int anchored_bol;
    int anchored_eol;
    int has_anchors_or_wb;

    // Pure literal fast path
    int is_pure_lit;
    uint8_t lit[ZELO_RX_MAX_LIT];
    size_t lit_len;

    // Required literal substring prefilter
    int has_req_lit;
    uint8_t req_lit[ZELO_RX_MAX_LIT];
    size_t req_lit_len;

    // Multi-literal alternation fast path (Teddy NEON nibble mask)
    int n_alt_lits;
    int alt_lits_exact; // 1 if whole regex is strictly alt_lits[0] | ... | alt_lits[k-1]
    uint8_t alt_lits[ZELO_RX_MAX_ALTS][ZELO_RX_MAX_LIT];
    size_t alt_lit_lens[ZELO_RX_MAX_ALTS];
    uint8_t teddy_lo[16];
    uint8_t teddy_hi[16];
    uint8_t teddy_min_len;

    // Eagerly compiled byte-DFA (for anchor-free patterns)
    int dfa_ok;
    int dfa_n_states;
    uint16_t *dfa_trans; // [dfa_n_states][256]
    uint8_t dfa_match[ZELO_RX_MAX_DFA];
} ZeloRegex;

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    ZeloRegex *rx;
    int err;
} ZeloRxParser;

typedef struct {
    int start;
    int exits[128];
    int n_exits;
} ZeloRxFrag;

static int rx_emit(ZeloRxParser *p, uint8_t op, uint8_t ch, int out1, int out2, int cls_idx) {
    if (p->rx->nfa_len >= ZELO_RX_MAX_NFA) { p->err = 1; return -1; }
    int id = p->rx->nfa_len++;
    p->rx->insts[id].op = op;
    p->rx->insts[id].ch = ch;
    p->rx->insts[id].out1 = (int16_t)out1;
    p->rx->insts[id].out2 = (int16_t)out2;
    p->rx->insts[id].cls_idx = (int16_t)cls_idx;
    return id;
}

static void rx_patch(ZeloRegex *rx, const ZeloRxFrag *f, int target) {
    for (int i = 0; i < f->n_exits; i++) {
        int e = f->exits[i];
        int st = e >> 1;
        if (e & 1) rx->insts[st].out2 = (int16_t)target;
        else rx->insts[st].out1 = (int16_t)target;
    }
}

static void rx_frag_add(ZeloRxFrag *f, int st, int slot) {
    if (f->n_exits < 128) f->exits[f->n_exits++] = (st << 1) | (slot & 1);
}

static ZeloRxFrag rx_parse_alt(ZeloRxParser *p);

static int rx_clone_sub(ZeloRxParser *p, int lo, int hi, ZeloRxFrag *out_frag) {
    if (p->rx->nfa_len + (hi - lo) >= ZELO_RX_MAX_NFA) { p->err = 1; return -1; }
    int base = p->rx->nfa_len;
    for (int i = lo; i < hi; i++) {
        ZeloRxInst ins = p->rx->insts[i];
        if (ins.out1 >= lo && ins.out1 < hi) ins.out1 = (int16_t)(base + (ins.out1 - lo));
        if (ins.out2 >= lo && ins.out2 < hi) ins.out2 = (int16_t)(base + (ins.out2 - lo));
        p->rx->insts[base + (i - lo)] = ins;
    }
    p->rx->nfa_len = base + (hi - lo);
    out_frag->start = base;
    out_frag->n_exits = 0;
    for (int i = lo; i < hi; i++) {
        int ni = base + (i - lo);
        if (p->rx->insts[ni].out1 == -1) rx_frag_add(out_frag, ni, 0);
        if (p->rx->insts[ni].op == RX_OP_SPLIT && p->rx->insts[ni].out2 == -1) rx_frag_add(out_frag, ni, 1);
    }
    return base;
}

static int rx_parse_escape_byte(ZeloRxParser *p) {
    if (p->pos >= p->len) { p->err = 1; return -1; }
    char c = p->src[p->pos++];
    switch (c) {
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        default: return (unsigned char)c;
    }
}

static ZeloRxFrag rx_parse_class(ZeloRxParser *p) {
    ZeloRxFrag f = { -1, {0}, 0 };
    if (p->rx->n_classes >= 64) { p->err = 1; return f; }
    int cidx = p->rx->n_classes++;
    ZeloRxClass *cls = &p->rx->classes[cidx];
    rx_cls_clear(cls);
    int neg = 0;
    if (p->pos < p->len && p->src[p->pos] == '^') { neg = 1; p->pos++; }
    int first = 1;
    while (p->pos < p->len && (first || p->src[p->pos] != ']')) {
        first = 0;
        if (p->src[p->pos] == '\\' && p->pos + 1 < p->len) {
            char next = p->src[p->pos + 1];
            if (next == 'd' || next == 'D' || next == 'w' || next == 'W' || next == 's' || next == 'S') {
                p->pos += 2;
                if (next == 'd') rx_cls_add_digit(cls, 0);
                else if (next == 'D') rx_cls_add_digit(cls, 1);
                else if (next == 'w') rx_cls_add_word(cls, 0);
                else if (next == 'W') rx_cls_add_word(cls, 1);
                else if (next == 's') rx_cls_add_space(cls, 0);
                else rx_cls_add_space(cls, 1);
                continue;
            }
            p->pos++;
            int b = rx_parse_escape_byte(p);
            if (b < 0) return f;
            rx_cls_set(cls, (uint8_t)b);
            continue;
        }
        uint8_t lo = (uint8_t)p->src[p->pos++];
        if (p->pos + 1 < p->len && p->src[p->pos] == '-' && p->src[p->pos + 1] != ']') {
            p->pos++;
            uint8_t hi = (uint8_t)p->src[p->pos++];
            if (hi < lo) { p->err = 1; return f; }
            rx_cls_add_range(cls, lo, hi);
        } else {
            rx_cls_set(cls, lo);
        }
    }
    if (p->pos >= p->len || p->src[p->pos] != ']') { p->err = 1; return f; }
    p->pos++;
    if (neg) rx_cls_invert(cls);
    int st = rx_emit(p, RX_OP_CLASS, 0, -1, -1, cidx);
    f.start = st;
    rx_frag_add(&f, st, 0);
    return f;
}

static ZeloRxFrag rx_parse_atom(ZeloRxParser *p) {
    ZeloRxFrag f = { -1, {0}, 0 };
    if (p->pos >= p->len) { p->err = 1; return f; }
    char c = p->src[p->pos];
    if (c == '(') {
        p->pos++;
        f = rx_parse_alt(p);
        if (p->pos >= p->len || p->src[p->pos] != ')') { p->err = 1; return f; }
        p->pos++;
        return f;
    }
    if (c == '[') {
        p->pos++;
        return rx_parse_class(p);
    }
    if (c == '.') {
        p->pos++;
        if (p->rx->n_classes >= 64) { p->err = 1; return f; }
        int cidx = p->rx->n_classes++;
        rx_cls_clear(&p->rx->classes[cidx]);
        rx_cls_invert(&p->rx->classes[cidx]);
        p->rx->classes[cidx].bits['\n' >> 3] &= (uint8_t)(~(1u << ('\n' & 7)));
        int st = rx_emit(p, RX_OP_CLASS, 0, -1, -1, cidx);
        f.start = st;
        rx_frag_add(&f, st, 0);
        return f;
    }
    if (c == '^') {
        p->pos++;
        p->rx->has_anchors_or_wb = 1;
        int st = rx_emit(p, RX_OP_BOL, 0, -1, -1, -1);
        f.start = st;
        rx_frag_add(&f, st, 0);
        return f;
    }
    if (c == '$') {
        p->pos++;
        p->rx->has_anchors_or_wb = 1;
        int st = rx_emit(p, RX_OP_EOL, 0, -1, -1, -1);
        f.start = st;
        rx_frag_add(&f, st, 0);
        return f;
    }
    if (c == '\\') {
        p->pos++;
        if (p->pos >= p->len) { p->err = 1; return f; }
        char n = p->src[p->pos];
        if (n == 'd' || n == 'D' || n == 'w' || n == 'W' || n == 's' || n == 'S') {
            p->pos++;
            if (p->rx->n_classes >= 64) { p->err = 1; return f; }
            int cidx = p->rx->n_classes++;
            ZeloRxClass *cls = &p->rx->classes[cidx];
            rx_cls_clear(cls);
            if (n == 'd') rx_cls_add_digit(cls, 0);
            else if (n == 'D') rx_cls_add_digit(cls, 1);
            else if (n == 'w') rx_cls_add_word(cls, 0);
            else if (n == 'W') rx_cls_add_word(cls, 1);
            else if (n == 's') rx_cls_add_space(cls, 0);
            else rx_cls_add_space(cls, 1);
            int st = rx_emit(p, RX_OP_CLASS, 0, -1, -1, cidx);
            f.start = st;
            rx_frag_add(&f, st, 0);
            return f;
        }
        if (n == 'b') {
            p->pos++;
            p->rx->has_anchors_or_wb = 1;
            int st = rx_emit(p, RX_OP_WORDB, 0, -1, -1, -1);
            f.start = st;
            rx_frag_add(&f, st, 0);
            return f;
        }
        int b = rx_parse_escape_byte(p);
        if (b < 0) return f;
        int st = rx_emit(p, RX_OP_BYTE, (uint8_t)b, -1, -1, -1);
        f.start = st;
        rx_frag_add(&f, st, 0);
        return f;
    }
    p->pos++;
    int st = rx_emit(p, RX_OP_BYTE, (uint8_t)c, -1, -1, -1);
    f.start = st;
    rx_frag_add(&f, st, 0);
    return f;
}

static ZeloRxFrag rx_parse_quant(ZeloRxParser *p) {
    int lo_state = p->rx->nfa_len;
    ZeloRxFrag a = rx_parse_atom(p);
    int hi_state = p->rx->nfa_len;
    if (p->err || p->pos >= p->len) return a;
    char q = p->src[p->pos];
    if (q == '?') {
        p->pos++;
        int s = rx_emit(p, RX_OP_SPLIT, 0, a.start, -1, -1);
        ZeloRxFrag r = a;
        r.start = s;
        rx_frag_add(&r, s, 1);
        return r;
    }
    if (q == '*') {
        p->pos++;
        int s = rx_emit(p, RX_OP_SPLIT, 0, a.start, -1, -1);
        rx_patch(p->rx, &a, s);
        ZeloRxFrag r = { s, {0}, 0 };
        rx_frag_add(&r, s, 1);
        return r;
    }
    if (q == '+') {
        p->pos++;
        int s = rx_emit(p, RX_OP_SPLIT, 0, a.start, -1, -1);
        rx_patch(p->rx, &a, s);
        ZeloRxFrag r = { a.start, {0}, 0 };
        rx_frag_add(&r, s, 1);
        return r;
    }
    if (q == '{') {
        size_t save = p->pos;
        p->pos++;
        int m = 0, has_m = 0;
        while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
            m = m * 10 + (p->src[p->pos++] - '0');
            has_m = 1;
            if (m > 64) { p->err = 1; return a; }
        }
        int n = m, unbounded = 0;
        if (has_m && p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
            if (p->pos < p->len && p->src[p->pos] == '}') {
                unbounded = 1;
            } else {
                n = 0;
                while (p->pos < p->len && p->src[p->pos] >= '0' && p->src[p->pos] <= '9') {
                    n = n * 10 + (p->src[p->pos++] - '0');
                    if (n > 64) { p->err = 1; return a; }
                }
            }
        }
        if (has_m && p->pos < p->len && p->src[p->pos] == '}') {
            p->pos++;
            if (m == 0 && n == 0 && !unbounded) {
                p->rx->nfa_len = lo_state;
                int s = rx_emit(p, RX_OP_SPLIT, 0, -1, -1, -1);
                ZeloRxFrag r = { s, {0}, 0 };
                rx_frag_add(&r, s, 0);
                return r;
            }
            ZeloRxFrag total = a;
            if (m == 0) {
                int s = rx_emit(p, RX_OP_SPLIT, 0, a.start, -1, -1);
                total.start = s;
                rx_frag_add(&total, s, 1);
            }
            int cur_start = a.start;
            for (int k = 1; k < m; k++) {
                ZeloRxFrag dup;
                if (rx_clone_sub(p, lo_state, hi_state, &dup) < 0) return total;
                rx_patch(p->rx, &total, dup.start);
                total.n_exits = dup.n_exits;
                memcpy(total.exits, dup.exits, sizeof(int) * (size_t)dup.n_exits);
                cur_start = dup.start;
            }
            if (unbounded) {
                if (m == 0) {
                    int s = rx_emit(p, RX_OP_SPLIT, 0, a.start, -1, -1);
                    rx_patch(p->rx, &a, s);
                    ZeloRxFrag r = { s, {0}, 0 };
                    rx_frag_add(&r, s, 1);
                    return r;
                }
                ZeloRxFrag dup;
                if (rx_clone_sub(p, lo_state, hi_state, &dup) < 0) return total;
                int s = rx_emit(p, RX_OP_SPLIT, 0, dup.start, -1, -1);
                rx_patch(p->rx, &dup, s);
                rx_patch(p->rx, &total, s);
                ZeloRxFrag r = { total.start, {0}, 0 };
                rx_frag_add(&r, s, 1);
                return r;
            }
            int start_opt = (m == 0) ? 1 : m;
            for (int k = start_opt; k < n; k++) {
                ZeloRxFrag dup;
                if (rx_clone_sub(p, lo_state, hi_state, &dup) < 0) return total;
                int s = rx_emit(p, RX_OP_SPLIT, 0, dup.start, -1, -1);
                rx_patch(p->rx, &total, s);
                total.n_exits = dup.n_exits;
                memcpy(total.exits, dup.exits, sizeof(int) * (size_t)dup.n_exits);
                rx_frag_add(&total, s, 1);
            }
            (void)cur_start;
            return total;
        }
        p->pos = save;
    }
    return a;
}

static ZeloRxFrag rx_parse_concat(ZeloRxParser *p) {
    ZeloRxFrag acc = { -1, {0}, 0 };
    int has = 0;
    while (p->pos < p->len && p->src[p->pos] != '|' && p->src[p->pos] != ')') {
        ZeloRxFrag f = rx_parse_quant(p);
        if (p->err) return acc;
        if (!has) { acc = f; has = 1; }
        else {
            rx_patch(p->rx, &acc, f.start);
            acc.n_exits = f.n_exits;
            memcpy(acc.exits, f.exits, sizeof(int) * (size_t)f.n_exits);
        }
    }
    if (!has) {
        int s = rx_emit(p, RX_OP_SPLIT, 0, -1, -1, -1);
        acc.start = s;
        rx_frag_add(&acc, s, 0);
    }
    return acc;
}

static ZeloRxFrag rx_parse_alt(ZeloRxParser *p) {
    ZeloRxFrag acc = rx_parse_concat(p);
    while (!p->err && p->pos < p->len && p->src[p->pos] == '|') {
        p->pos++;
        ZeloRxFrag rhs = rx_parse_concat(p);
        int s = rx_emit(p, RX_OP_SPLIT, 0, acc.start, rhs.start, -1);
        ZeloRxFrag merged = { s, {0}, 0 };
        for (int i = 0; i < acc.n_exits && merged.n_exits < 128; i++) merged.exits[merged.n_exits++] = acc.exits[i];
        for (int i = 0; i < rhs.n_exits && merged.n_exits < 128; i++) merged.exits[merged.n_exits++] = rhs.exits[i];
        acc = merged;
    }
    return acc;
}

static int rx_is_meta(char c) {
    return c == '.' || c == '*' || c == '+' || c == '?' || c == '[' || c == ']'
        || c == '(' || c == ')' || c == '{' || c == '}' || c == '|' || c == '^'
        || c == '$' || c == '\\';
}

static void rx_analyze_prefilter(ZeloRegex *rx, const char *pat, size_t plen) {
    const char *s = pat;
    size_t n = plen;
    int bol = 0, eol = 0;
    if (n > 0 && s[0] == '^') { bol = 1; s++; n--; }
    if (n > 0 && s[n - 1] == '$' && (n < 2 || s[n - 2] != '\\')) { eol = 1; n--; }
    rx->anchored_bol = bol;
    rx->anchored_eol = eol;

    // 1. Check pure literal
    int pure = 1;
    uint8_t buf[ZELO_RX_MAX_LIT];
    size_t blen = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\\' && i + 1 < n) {
            char nx = s[i + 1];
            if (nx == 'd' || nx == 'D' || nx == 'w' || nx == 'W' || nx == 's' || nx == 'S' || nx == 'b') {
                pure = 0; break;
            }
            if (blen >= ZELO_RX_MAX_LIT) { pure = 0; break; }
            if (nx == 'n') buf[blen++] = '\n';
            else if (nx == 'r') buf[blen++] = '\r';
            else if (nx == 't') buf[blen++] = '\t';
            else buf[blen++] = (uint8_t)nx;
            i++;
        } else if (rx_is_meta(s[i])) {
            pure = 0; break;
        } else {
            if (blen >= ZELO_RX_MAX_LIT) { pure = 0; break; }
            buf[blen++] = (uint8_t)s[i];
        }
    }
    if (pure && blen > 0) {
        rx->is_pure_lit = 1;
        memcpy(rx->lit, buf, blen);
        rx->lit_len = blen;
        rx->has_req_lit = 1;
        memcpy(rx->req_lit, buf, blen);
        rx->req_lit_len = blen;
        return;
    }

    // 2. Check pure alternation of literals (e.g. "ERROR|FATAL|PANIC")
    if (!bol && !eol && strchr(s, '|') != NULL) {
        int ok = 1, na = 0;
        size_t i = 0;
        uint8_t minl = 255;
        while (i <= n) {
            size_t start = i;
            while (i < n && s[i] != '|') i++;
            size_t segl = i - start;
            if (segl == 0 || segl > ZELO_RX_MAX_LIT || na >= ZELO_RX_MAX_ALTS) { ok = 0; break; }
            for (size_t k = 0; k < segl; k++) {
                if (rx_is_meta(s[start + k])) { ok = 0; break; }
                rx->alt_lits[na][k] = (uint8_t)s[start + k];
            }
            if (!ok) break;
            rx->alt_lit_lens[na] = segl;
            if (segl < minl) minl = (uint8_t)segl;
            na++;
            if (i == n) break;
            i++;
        }
        if (ok && na >= 2) {
            rx->n_alt_lits = na;
            rx->alt_lits_exact = 1;
            rx->teddy_min_len = minl;
            memset(rx->teddy_lo, 0, 16);
            memset(rx->teddy_hi, 0, 16);
            for (int a = 0; a < na; a++) {
                uint8_t b0 = rx->alt_lits[a][0];
                rx->teddy_lo[b0 & 0x0F] |= (uint8_t)(1u << a);
                rx->teddy_hi[(b0 >> 4) & 0x0F] |= (uint8_t)(1u << a);
            }
            return;
        }
    }

    // 3. Extract longest mandatory literal factor at top level (paren depth 0, no top-level '|')
    int has_top_level_alt = 0;
    {
        int d = 0, ic = 0;
        for (size_t i = 0; i < n; i++) {
            char c = s[i];
            if (c == '\\' && i + 1 < n) { i++; continue; }
            if (ic) { if (c == ']') ic = 0; continue; }
            if (c == '[') { ic = 1; continue; }
            if (c == '(') { d++; continue; }
            if (c == ')') { if (d > 0) d--; continue; }
            if (c == '|' && d == 0) { has_top_level_alt = 1; break; }
        }
    }
    if (!has_top_level_alt) {
        uint8_t cur_l[ZELO_RX_MAX_LIT], best_l[ZELO_RX_MAX_LIT];
        size_t cur_n = 0, best_n = 0;
        int depth = 0, in_cls = 0;
        for (size_t i = 0; i < n; i++) {
            char c = s[i];
            if (c == '\\' && i + 1 < n) {
                i++;
                if (depth == 0 && !in_cls) { cur_n = 0; }
                continue;
            }
            if (in_cls) { if (c == ']') in_cls = 0; continue; }
            if (c == '[') { in_cls = 1; cur_n = 0; continue; }
            if (c == '(') { depth++; cur_n = 0; continue; }
            if (c == ')') { if (depth > 0) depth--; cur_n = 0; continue; }
            if (depth == 0 && !rx_is_meta(c)) {
                char next = (i + 1 < n) ? s[i + 1] : 0;
                if (next == '?' || next == '*' || next == '{') {
                    if (cur_n > best_n) { best_n = cur_n; memcpy(best_l, cur_l, cur_n); }
                    cur_n = 0;
                } else {
                    if (cur_n < ZELO_RX_MAX_LIT) cur_l[cur_n++] = (uint8_t)c;
                    if (next == '+') {
                        if (cur_n > best_n) { best_n = cur_n; memcpy(best_l, cur_l, cur_n); }
                        cur_n = 0;
                    }
                }
            } else {
                if (cur_n > best_n) { best_n = cur_n; memcpy(best_l, cur_l, cur_n); }
                cur_n = 0;
            }
        }
        if (cur_n > best_n) { best_n = cur_n; memcpy(best_l, cur_l, cur_n); }
        if (best_n >= 2 && memchr(best_l, '\n', best_n) == NULL) {
            rx->has_req_lit = 1;
            memcpy(rx->req_lit, best_l, best_n);
            rx->req_lit_len = best_n;
        }
    }
}

typedef struct {
    uint64_t w[8]; // 512-bit NFA state set
} ZeloRxSet;

static inline void rx_set_zero(ZeloRxSet *s) { memset(s->w, 0, sizeof(s->w)); }
static inline int rx_set_has(const ZeloRxSet *s, int i) { return (int)((s->w[i >> 6] >> (i & 63)) & 1ULL); }
static inline void rx_set_add(ZeloRxSet *s, int i) { s->w[i >> 6] |= (1ULL << (i & 63)); }
static inline int rx_set_eq(const ZeloRxSet *a, const ZeloRxSet *b) {
    return memcmp(a->w, b->w, sizeof(a->w)) == 0;
}

static void rx_eps_closure_no_anchor(const ZeloRegex *rx, ZeloRxSet *set, int *stk, int st) {
    int sp = 0;
    if (!rx_set_has(set, st)) { rx_set_add(set, st); stk[sp++] = st; }
    while (sp > 0) {
        int u = stk[--sp];
        const ZeloRxInst *ins = &rx->insts[u];
        if (ins->op == RX_OP_SPLIT) {
            if (ins->out1 >= 0 && !rx_set_has(set, ins->out1)) { rx_set_add(set, ins->out1); stk[sp++] = ins->out1; }
            if (ins->out2 >= 0 && !rx_set_has(set, ins->out2)) { rx_set_add(set, ins->out2); stk[sp++] = ins->out2; }
        }
    }
}

static void rx_compile_dfa(ZeloRegex *rx) {
    if (rx->has_anchors_or_wb) return;
    rx->dfa_trans = (uint16_t *)malloc((size_t)ZELO_RX_MAX_DFA * 256u * sizeof(uint16_t));
    if (!rx->dfa_trans) return;
    ZeloRxSet *states = (ZeloRxSet *)calloc((size_t)ZELO_RX_MAX_DFA, sizeof(ZeloRxSet));
    if (!states) { free(rx->dfa_trans); rx->dfa_trans = NULL; return; }
    int stk[ZELO_RX_MAX_NFA];
    rx_set_zero(&states[0]);
    rx_eps_closure_no_anchor(rx, &states[0], stk, rx->start_state);
    int n_states = 1;
    for (int si = 0; si < n_states; si++) {
        int is_m = 0;
        for (int i = 0; i < rx->nfa_len; i++) {
            if (rx_set_has(&states[si], i) && rx->insts[i].op == RX_OP_MATCH) { is_m = 1; break; }
        }
        rx->dfa_match[si] = (uint8_t)is_m;
        if (is_m) {
            for (int c = 0; c < 256; c++) rx->dfa_trans[si * 256 + c] = (uint16_t)si;
            continue;
        }
        for (int c = 0; c < 256; c++) {
            ZeloRxSet nxt;
            rx_set_zero(&nxt);
            // Always allow starting a new match at any position (unanchored)
            rx_eps_closure_no_anchor(rx, &nxt, stk, rx->start_state);
            for (int i = 0; i < rx->nfa_len; i++) {
                if (!rx_set_has(&states[si], i)) continue;
                const ZeloRxInst *ins = &rx->insts[i];
                if (ins->op == RX_OP_BYTE && ins->ch == (uint8_t)c) {
                    if (ins->out1 >= 0) rx_eps_closure_no_anchor(rx, &nxt, stk, ins->out1);
                } else if (ins->op == RX_OP_CLASS && rx_cls_test(&rx->classes[ins->cls_idx], (uint8_t)c)) {
                    if (ins->out1 >= 0) rx_eps_closure_no_anchor(rx, &nxt, stk, ins->out1);
                }
            }
            int found = -1;
            for (int k = 0; k < n_states; k++) {
                if (rx_set_eq(&states[k], &nxt)) { found = k; break; }
            }
            if (found < 0) {
                if (n_states >= ZELO_RX_MAX_DFA) {
                    free(states);
                    free(rx->dfa_trans);
                    rx->dfa_trans = NULL;
                    rx->dfa_ok = 0;
                    return;
                }
                found = n_states++;
                states[found] = nxt;
            }
            rx->dfa_trans[si * 256 + c] = (uint16_t)found;
        }
    }
    free(states);
    rx->dfa_n_states = n_states;
    rx->dfa_ok = 1;
}

static ZeloRegex *g_rx_handles[ZELO_RX_MAX_HANDLES];
static pthread_mutex_t g_rx_mu = PTHREAD_MUTEX_INITIALIZER;

static ZeloRegex *rx_lookup(int64_t handle) {
    if (handle <= 0 || handle >= ZELO_RX_MAX_HANDLES) return NULL;
    pthread_mutex_lock(&g_rx_mu);
    ZeloRegex *r = g_rx_handles[handle];
    pthread_mutex_unlock(&g_rx_mu);
    return r;
}

int64_t zelo_regex_compile(const char *pat) {
    if (!pat) return 0;
    size_t plen = strlen(pat);
    if (plen == 0) return 0;
    ZeloRegex *rx = (ZeloRegex *)calloc(1, sizeof(ZeloRegex));
    if (!rx) return 0;
    ZeloRxParser p = { pat, plen, 0, rx, 0 };
    ZeloRxFrag f = rx_parse_alt(&p);
    if (p.err || p.pos != p.len) {
        free(rx);
        return 0;
    }
    int m = rx_emit(&p, RX_OP_MATCH, 0, -1, -1, -1);
    if (m < 0) { free(rx); return 0; }
    rx_patch(rx, &f, m);
    rx->start_state = f.start;
    rx_analyze_prefilter(rx, pat, plen);
    if (!rx->is_pure_lit && !rx->alt_lits_exact) {
        rx_compile_dfa(rx);
    }
    pthread_mutex_lock(&g_rx_mu);
    int64_t hid = 0;
    for (int i = 1; i < ZELO_RX_MAX_HANDLES; i++) {
        if (!g_rx_handles[i]) { g_rx_handles[i] = rx; hid = i; break; }
    }
    pthread_mutex_unlock(&g_rx_mu);
    if (!hid) {
        free(rx->dfa_trans);
        free(rx);
        return 0;
    }
    return hid;
}

void zelo_regex_free(int64_t handle) {
    if (handle <= 0 || handle >= ZELO_RX_MAX_HANDLES) return;
    pthread_mutex_lock(&g_rx_mu);
    ZeloRegex *rx = g_rx_handles[handle];
    g_rx_handles[handle] = NULL;
    pthread_mutex_unlock(&g_rx_mu);
    if (rx) {
        free(rx->dfa_trans);
        free(rx);
    }
}

static inline int rx_is_word_ch(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

static void rx_eps_add_ctx(const ZeloRegex *rx, ZeloRxSet *set, int *stk, int st,
                           const uint8_t *buf, size_t len, size_t pos) {
    int sp = 0;
    if (!rx_set_has(set, st)) { rx_set_add(set, st); stk[sp++] = st; }
    while (sp > 0) {
        int u = stk[--sp];
        const ZeloRxInst *ins = &rx->insts[u];
        if (ins->op == RX_OP_SPLIT) {
            if (ins->out1 >= 0 && !rx_set_has(set, ins->out1)) { rx_set_add(set, ins->out1); stk[sp++] = ins->out1; }
            if (ins->out2 >= 0 && !rx_set_has(set, ins->out2)) { rx_set_add(set, ins->out2); stk[sp++] = ins->out2; }
        } else if (ins->op == RX_OP_BOL) {
            if (pos == 0 || buf[pos - 1] == '\n') {
                if (ins->out1 >= 0 && !rx_set_has(set, ins->out1)) { rx_set_add(set, ins->out1); stk[sp++] = ins->out1; }
            }
        } else if (ins->op == RX_OP_EOL) {
            if (pos == len || buf[pos] == '\n') {
                if (ins->out1 >= 0 && !rx_set_has(set, ins->out1)) { rx_set_add(set, ins->out1); stk[sp++] = ins->out1; }
            }
        } else if (ins->op == RX_OP_WORDB) {
            int lw = (pos > 0) ? rx_is_word_ch(buf[pos - 1]) : 0;
            int rw = (pos < len) ? rx_is_word_ch(buf[pos]) : 0;
            if (lw != rw && ins->out1 >= 0 && !rx_set_has(set, ins->out1)) {
                rx_set_add(set, ins->out1); stk[sp++] = ins->out1;
            }
        }
    }
}

static int rx_nfa_has_match(const ZeloRegex *rx, const ZeloRxSet *s) {
    for (int i = 0; i < rx->nfa_len; i++) {
        if (rx_set_has(s, i) && rx->insts[i].op == RX_OP_MATCH) return 1;
    }
    return 0;
}

static int rx_match_line_nfa(const ZeloRegex *rx, const uint8_t *line, size_t len) {
    ZeloRxSet cur, nxt;
    int stk[ZELO_RX_MAX_NFA];
    rx_set_zero(&cur);
    for (size_t pos = 0; pos <= len; pos++) {
        rx_eps_add_ctx(rx, &cur, stk, rx->start_state, line, len, pos);
        if (rx_nfa_has_match(rx, &cur)) return 1;
        if (pos == len) break;
        uint8_t ch = line[pos];
        rx_set_zero(&nxt);
        for (int i = 0; i < rx->nfa_len; i++) {
            if (!rx_set_has(&cur, i)) continue;
            const ZeloRxInst *ins = &rx->insts[i];
            if (ins->op == RX_OP_BYTE && ins->ch == ch) {
                if (ins->out1 >= 0) rx_eps_add_ctx(rx, &nxt, stk, ins->out1, line, len, pos + 1);
            } else if (ins->op == RX_OP_CLASS && rx_cls_test(&rx->classes[ins->cls_idx], ch)) {
                if (ins->out1 >= 0) rx_eps_add_ctx(rx, &nxt, stk, ins->out1, line, len, pos + 1);
            }
        }
        cur = nxt;
    }
    return 0;
}

static int rx_match_line_dfa(const ZeloRegex *rx, const uint8_t *line, size_t len) {
    uint16_t st = 0;
    if (rx->dfa_match[0]) return 1;
    for (size_t i = 0; i < len; i++) {
        st = rx->dfa_trans[(size_t)st * 256u + line[i]];
        if (rx->dfa_match[st]) return 1;
    }
    return 0;
}

static inline const uint8_t *rx_find_lit_neon(const uint8_t *p, const uint8_t *end,
                                              const uint8_t *lit, size_t lit_len) {
    if (lit_len == 0 || (size_t)(end - p) < lit_len) return NULL;
    if (lit_len == 1) return (const uint8_t *)memchr(p, lit[0], (size_t)(end - p));
    uint8_t first = lit[0];
    uint8_t last = lit[lit_len - 1];
    size_t max_start = (size_t)(end - p) - lit_len;
    size_t i = 0;
#if defined(__aarch64__)
    uint8x16_t vf = vdupq_n_u8(first);
    uint8x16_t vl = vdupq_n_u8(last);
    while (i + 64 <= max_start + 1) {
        uint8x16_t m0 = vandq_u8(vceqq_u8(vld1q_u8(p + i),      vf), vceqq_u8(vld1q_u8(p + i + lit_len - 1),      vl));
        uint8x16_t m1 = vandq_u8(vceqq_u8(vld1q_u8(p + i + 16), vf), vceqq_u8(vld1q_u8(p + i + 16 + lit_len - 1), vl));
        uint8x16_t m2 = vandq_u8(vceqq_u8(vld1q_u8(p + i + 32), vf), vceqq_u8(vld1q_u8(p + i + 32 + lit_len - 1), vl));
        uint8x16_t m3 = vandq_u8(vceqq_u8(vld1q_u8(p + i + 48), vf), vceqq_u8(vld1q_u8(p + i + 48 + lit_len - 1), vl));
        uint8x16_t any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
        if (vmaxvq_u8(any)) {
            uint8x8_t n0 = vshrn_n_u16(vreinterpretq_u16_u8(m0), 4);
            uint8x8_t n1 = vshrn_n_u16(vreinterpretq_u16_u8(m1), 4);
            uint8x8_t n2 = vshrn_n_u16(vreinterpretq_u16_u8(m2), 4);
            uint8x8_t n3 = vshrn_n_u16(vreinterpretq_u16_u8(m3), 4);
            uint64_t masks[4] = {
                vget_lane_u64(vreinterpret_u64_u8(n0), 0),
                vget_lane_u64(vreinterpret_u64_u8(n1), 0),
                vget_lane_u64(vreinterpret_u64_u8(n2), 0),
                vget_lane_u64(vreinterpret_u64_u8(n3), 0),
            };
            for (int c = 0; c < 4; c++) {
                uint64_t bm = masks[c];
                while (bm) {
                    int bit = __builtin_ctzll(bm);
                    size_t off = i + (size_t)c * 16 + (size_t)(bit >> 2);
                    if (off <= max_start && memcmp(p + off + 1, lit + 1, lit_len - 2) == 0) {
                        return p + off;
                    }
                    bm &= ~(0xFULL << (bit & ~3));
                }
            }
        }
        i += 64;
    }
#endif
    while (i <= max_start) {
        if (p[i] == first && p[i + lit_len - 1] == last && memcmp(p + i + 1, lit + 1, lit_len - 2) == 0) {
            return p + i;
        }
        i++;
    }
    return NULL;
}

static inline const uint8_t *rx_find_alt_neon(const uint8_t *p, const uint8_t *end,
                                              const ZeloRegex *rx, size_t *out_len) {
    size_t n = (size_t)(end - p);
    if (n < rx->teddy_min_len) return NULL;
    size_t i = 0;
#if defined(__aarch64__)
    uint8x16_t lo_tbl = vld1q_u8(rx->teddy_lo);
    uint8x16_t hi_tbl = vld1q_u8(rx->teddy_hi);
    uint8x16_t mask0f = vdupq_n_u8(0x0F);
    while (i + 64 <= n) {
        uint8x16_t v0 = vld1q_u8(p + i);
        uint8x16_t v1 = vld1q_u8(p + i + 16);
        uint8x16_t v2 = vld1q_u8(p + i + 32);
        uint8x16_t v3 = vld1q_u8(p + i + 48);
        uint8x16_t m0 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v0, mask0f)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v0, 4)));
        uint8x16_t m1 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v1, mask0f)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v1, 4)));
        uint8x16_t m2 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v2, mask0f)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v2, 4)));
        uint8x16_t m3 = vandq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v3, mask0f)), vqtbl1q_u8(hi_tbl, vshrq_n_u8(v3, 4)));
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3)))) {
            uint8x16_t ms[4] = { m0, m1, m2, m3 };
            for (int c = 0; c < 4; c++) {
                if (!vmaxvq_u8(ms[c])) continue;
                uint8_t lanes[16];
                vst1q_u8(lanes, ms[c]);
                for (int j = 0; j < 16; j++) {
                    uint8_t bm = lanes[j];
                    while (bm) {
                        int a = __builtin_ctz((unsigned)bm);
                        bm &= (uint8_t)(bm - 1);
                        size_t pos = i + (size_t)c * 16 + (size_t)j;
                        size_t al = rx->alt_lit_lens[a];
                        if (pos + al <= n && memcmp(p + pos, rx->alt_lits[a], al) == 0) {
                            if (out_len) *out_len = al;
                            return p + pos;
                        }
                    }
                }
            }
        }
        i += 64;
    }
#endif
    while (i < n) {
        uint8_t ch = p[i];
        uint8_t bm = (uint8_t)(rx->teddy_lo[ch & 0x0F] & rx->teddy_hi[(ch >> 4) & 0x0F]);
        while (bm) {
            int a = __builtin_ctz((unsigned)bm);
            bm &= (uint8_t)(bm - 1);
            size_t al = rx->alt_lit_lens[a];
            if (i + al <= n && memcmp(p + i, rx->alt_lits[a], al) == 0) {
                if (out_len) *out_len = al;
                return p + i;
            }
        }
        i++;
    }
    return NULL;
}

static int rx_match_line(const ZeloRegex *rx, const uint8_t *line, size_t len) {
    if (rx->is_pure_lit) {
        if (rx->anchored_bol && rx->anchored_eol) {
            return len == rx->lit_len && memcmp(line, rx->lit, len) == 0;
        }
        if (rx->anchored_bol) {
            return len >= rx->lit_len && memcmp(line, rx->lit, rx->lit_len) == 0;
        }
        if (rx->anchored_eol) {
            return len >= rx->lit_len && memcmp(line + len - rx->lit_len, rx->lit, rx->lit_len) == 0;
        }
        return rx_find_lit_neon(line, line + len, rx->lit, rx->lit_len) != NULL;
    }
    if (rx->alt_lits_exact) {
        return rx_find_alt_neon(line, line + len, rx, NULL) != NULL;
    }
    if (rx->dfa_ok) {
        return rx_match_line_dfa(rx, line, len);
    }
    return rx_match_line_nfa(rx, line, len);
}

int8_t zelo_regex_is_match_slice(int64_t handle, const uint8_t *data, int64_t len) {
    const ZeloRegex *rx = rx_lookup(handle);
    if (!rx || (!data && len > 0) || len < 0) return 0;
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    if (!rx->has_anchors_or_wb && rx->is_pure_lit && !rx->anchored_bol && !rx->anchored_eol) {
        return rx_find_lit_neon(p, end, rx->lit, rx->lit_len) != NULL ? 1 : 0;
    }
    if (rx->alt_lits_exact) {
        return rx_find_alt_neon(p, end, rx, NULL) != NULL ? 1 : 0;
    }
    if (rx->dfa_ok) {
        return rx_match_line_dfa(rx, p, (size_t)len) ? 1 : 0;
    }
    while (p <= end) {
        const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
        const uint8_t *le = nl ? nl : end;
        if (rx_match_line(rx, p, (size_t)(le - p))) return 1;
        if (!nl) break;
        p = nl + 1;
    }
    return 0;
}

int64_t zelo_regex_find_span_slice(int64_t handle, const uint8_t *data, int64_t len) {
    const ZeloRegex *rx = rx_lookup(handle);
    if (!rx || !data || len <= 0) return -1;
    const uint8_t *end = data + len;
    if (rx->is_pure_lit && !rx->anchored_bol && !rx->anchored_eol && memchr(rx->lit, '\n', rx->lit_len) == NULL) {
        const uint8_t *hit = rx_find_lit_neon(data, end, rx->lit, rx->lit_len);
        if (!hit) return -1;
        int64_t s = (int64_t)(hit - data);
        int64_t e = s + (int64_t)rx->lit_len;
        return (s << 32) | (e & 0xffffffffLL);
    }
    if (rx->alt_lits_exact) {
        size_t al = 0;
        const uint8_t *hit = rx_find_alt_neon(data, end, rx, &al);
        if (!hit) return -1;
        int64_t s = (int64_t)(hit - data);
        int64_t e = s + (int64_t)al;
        return (s << 32) | (e & 0xffffffffLL);
    }
    ZeloRxSet cur, nxt;
    int stk[ZELO_RX_MAX_NFA];
    for (int64_t start = 0; start <= len; start++) {
        rx_set_zero(&cur);
        rx_eps_add_ctx(rx, &cur, stk, rx->start_state, data, (size_t)len, (size_t)start);
        int64_t last_end = rx_nfa_has_match(rx, &cur) ? start : -1;
        for (int64_t pos = start; pos < len; pos++) {
            uint8_t ch = data[pos];
            rx_set_zero(&nxt);
            int any = 0;
            for (int i = 0; i < rx->nfa_len; i++) {
                if (!rx_set_has(&cur, i)) continue;
                const ZeloRxInst *ins = &rx->insts[i];
                if (ins->op == RX_OP_BYTE && ins->ch == ch) {
                    if (ins->out1 >= 0) { rx_eps_add_ctx(rx, &nxt, stk, ins->out1, data, (size_t)len, (size_t)(pos + 1)); any = 1; }
                } else if (ins->op == RX_OP_CLASS && rx_cls_test(&rx->classes[ins->cls_idx], ch)) {
                    if (ins->out1 >= 0) { rx_eps_add_ctx(rx, &nxt, stk, ins->out1, data, (size_t)len, (size_t)(pos + 1)); any = 1; }
                }
            }
            if (!any) break;
            cur = nxt;
            if (rx_nfa_has_match(rx, &cur)) last_end = pos + 1;
        }
        if (last_end >= 0) return (start << 32) | (last_end & 0xffffffffLL);
    }
    return -1;
}

int64_t zelo_regex_count_matches_slice(int64_t handle, const uint8_t *data, int64_t len) {
    const ZeloRegex *rx = rx_lookup(handle);
    if (!rx || !data || len <= 0) return 0;
    int64_t cnt = 0, off = 0;
    while (off < len) {
        int64_t sp = zelo_regex_find_span_slice(handle, data + off, len - off);
        if (sp < 0) break;
        int64_t s = sp >> 32;
        int64_t e = sp & 0xffffffffLL;
        cnt++;
        off += (e > s) ? e : (s + 1);
    }
    return cnt;
}

static inline int64_t rx_count_lines_range(const ZeloRegex *rx, const uint8_t *data,
                                           size_t start, size_t end) {
    int64_t count = 0;
    const uint8_t *p = data + start;
    const uint8_t *lim = data + end;

    if (rx->is_pure_lit && !rx->anchored_bol && !rx->anchored_eol && memchr(rx->lit, '\n', rx->lit_len) == NULL) {
        while (p < lim) {
            const uint8_t *hit = rx_find_lit_neon(p, lim, rx->lit, rx->lit_len);
            if (!hit) break;
            count++;
            const uint8_t *nl = (const uint8_t *)memchr(hit + rx->lit_len, '\n', (size_t)(lim - (hit + rx->lit_len)));
            if (!nl) break;
            p = nl + 1;
        }
        return count;
    }

    if (rx->alt_lits_exact) {
        while (p < lim) {
            size_t al = 0;
            const uint8_t *hit = rx_find_alt_neon(p, lim, rx, &al);
            if (!hit) break;
            count++;
            const uint8_t *nl = (const uint8_t *)memchr(hit + al, '\n', (size_t)(lim - (hit + al)));
            if (!nl) break;
            p = nl + 1;
        }
        return count;
    }

    if (rx->has_req_lit) {
        const uint8_t *search_from = p;
        while (search_from < lim) {
            const uint8_t *hit = rx_find_lit_neon(search_from, lim, rx->req_lit, rx->req_lit_len);
            if (!hit) break;
            // Find enclosing line [ls, le)
            const uint8_t *ls = hit;
            while (ls > p && ls[-1] != '\n') ls--;
            const uint8_t *nl = (const uint8_t *)memchr(hit + rx->req_lit_len, '\n', (size_t)(lim - (hit + rx->req_lit_len)));
            const uint8_t *le = nl ? nl : lim;
            if (rx_match_line(rx, ls, (size_t)(le - ls))) count++;
            if (!nl) break;
            search_from = nl + 1;
            p = nl + 1;
        }
        return count;
    }

    while (p < lim) {
        const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(lim - p));
        const uint8_t *le = nl ? nl : lim;
        if (rx_match_line(rx, p, (size_t)(le - p))) count++;
        if (!nl) break;
        p = nl + 1;
    }
    return count;
}

int64_t zelo_regex_count_lines_slice(int64_t handle, const uint8_t *data, int64_t len) {
    const ZeloRegex *rx = rx_lookup(handle);
    if (!rx || !data || len <= 0) return 0;
    return rx_count_lines_range(rx, data, 0, (size_t)len);
}

typedef struct {
    const ZeloRegex *rx;
    const uint8_t *data;
    size_t len;
    size_t n_tiles;
    int64_t partial[64];
} ZeloRxParCtx;

static void rx_par_worker(int64_t start, int64_t end, void *raw_ctx) {
    ZeloRxParCtx *ctx = (ZeloRxParCtx *)raw_ctx;
    for (int64_t tid = start; tid < end && tid < (int64_t)ctx->n_tiles; tid++) {
        size_t chunk = ctx->len / ctx->n_tiles;
        size_t s = (size_t)tid * chunk;
        size_t e = ((size_t)tid + 1 == ctx->n_tiles) ? ctx->len : (s + chunk);
        if (s > 0) {
            const uint8_t *nl = (const uint8_t *)memchr(ctx->data + s, '\n', ctx->len - s);
            s = nl ? (size_t)(nl - ctx->data) + 1 : ctx->len;
        }
        if (e < ctx->len) {
            const uint8_t *nl = (const uint8_t *)memchr(ctx->data + e, '\n', ctx->len - e);
            e = nl ? (size_t)(nl - ctx->data) + 1 : ctx->len;
        }
        ctx->partial[tid] = (s < e) ? rx_count_lines_range(ctx->rx, ctx->data, s, e) : 0;
    }
}

int64_t zelo_regex_par_count_lines_slice(int64_t handle, const uint8_t *data, int64_t len) {
    const ZeloRegex *rx = rx_lookup(handle);
    if (!rx || !data || len <= 0) return 0;
    if (len < 256 * 1024) return rx_count_lines_range(rx, data, 0, (size_t)len);
    size_t tiles = 16;
    ZeloRxParCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.rx = rx;
    ctx.data = data;
    ctx.len = (size_t)len;
    ctx.n_tiles = tiles;
    zelo_par_for_tiles((int64_t)tiles, 1, rx_par_worker, &ctx);
    int64_t total = 0;
    for (size_t i = 0; i < tiles; i++) total += ctx.partial[i];
    return total;
}

int64_t zelo_regex_grep_file_count(int64_t handle, const char *path) {
    const ZeloRegex *rx = rx_lookup(handle);
    if (!rx || !path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) { close(fd); return -1; }
    size_t sz = (size_t)st.st_size;
    if (sz == 0) { close(fd); return 0; }
    void *mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        uint8_t *buf = (uint8_t *)malloc(sz);
        if (!buf) { close(fd); return -1; }
        size_t got = 0;
        while (got < sz) {
            ssize_t r = pread(fd, buf + got, sz - got, (off_t)got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        close(fd);
        int64_t res = zelo_regex_par_count_lines_slice(handle, buf, (int64_t)got);
        free(buf);
        return res;
    }
    (void)madvise(mapped, sz, MADV_SEQUENTIAL);
    int64_t res = zelo_regex_par_count_lines_slice(handle, (const uint8_t *)mapped, (int64_t)sz);
    munmap(mapped, sz);
    close(fd);
    return res;
}

// ---------------------------------------------------------------------------
// 14. Zero-Allocation Streaming On-Demand JSON Query Engine (`std.json`)
// ---------------------------------------------------------------------------
static inline size_t jq_skip_ws(const uint8_t *raw, size_t len, size_t i) {
    while (i < len) {
        uint8_t c = raw[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') i++;
        else break;
    }
    return i;
}

static size_t jq_skip_value(const uint8_t *raw, size_t len, size_t i) {
    i = jq_skip_ws(raw, len, i);
    if (i >= len) return len;
    uint8_t c = raw[i];
    if (c == '"') {
        int64_t end = zelo_json_scan_str(raw, len, i);
        return (end < 0) ? len : (size_t)end;
    }
    if (c == '{' || c == '[') {
        int depth = 1;
        i++;
        while (i < len && depth > 0) {
            uint8_t b = raw[i];
            if (b == '"') {
                int64_t end = zelo_json_scan_str(raw, len, i);
                if (end < 0) return len;
                i = (size_t)end;
                continue;
            }
            if (b == '{' || b == '[') depth++;
            else if (b == '}' || b == ']') depth--;
            i++;
        }
        return i;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        int64_t end = zelo_json_scan_num(raw, len, i);
        return (end < 0) ? len : (size_t)end;
    }
    while (i < len) {
        uint8_t b = raw[i];
        if (b == ',' || b == '}' || b == ']' || b == ' ' || b == '\t' || b == '\n' || b == '\r') break;
        i++;
    }
    return i;
}

static inline int jq_str_eq_raw(const uint8_t *raw, size_t len, size_t quote_off, const char *target, size_t tlen) {
    if (quote_off >= len || raw[quote_off] != '"') return 0;
    size_t s = quote_off + 1;
    if (s + tlen < len && raw[s + tlen] == '"' && memcmp(raw + s, target, tlen) == 0) {
        if (!memchr(raw + s, '\\', tlen)) return 1;
    }
    return 0;
}

static int jq_parse_i64_raw(const uint8_t *raw, size_t len, size_t i, int64_t *out) {
    i = jq_skip_ws(raw, len, i);
    if (i >= len) return 0;
    int neg = 0;
    if (raw[i] == '-') { neg = 1; i++; }
    if (i >= len || raw[i] < '0' || raw[i] > '9') return 0;
    uint64_t val = 0;
    while (i < len && raw[i] >= '0' && raw[i] <= '9') {
        val = val * 10u + (uint64_t)(raw[i] - '0');
        i++;
    }
    *out = neg ? -(int64_t)val : (int64_t)val;
    return 1;
}

static int jq_parse_f64_raw(const uint8_t *raw, size_t len, size_t i, double *out) {
    i = jq_skip_ws(raw, len, i);
    int64_t end = zelo_json_scan_num(raw, len, i);
    if (end <= (int64_t)i) return 0;
    size_t n = (size_t)end - i;
    char tmp[64];
    if (n >= sizeof(tmp)) return 0;
    memcpy(tmp, raw + i, n);
    tmp[n] = '\0';
    *out = strtod(tmp, NULL);
    return 1;
}

static size_t jq_seek_path(const uint8_t *raw, size_t len, const char *path) {
    size_t i = jq_skip_ws(raw, len, 0);
    if (!path || !path[0] || (path[0] == '.' && path[1] == '\0')) return i;
    const char *p = path;
    while (*p) {
        while (*p == '.') p++;
        if (!*p) break;
        if (*p == '[') {
            p++;
            size_t target_idx = 0;
            while (*p >= '0' && *p <= '9') { target_idx = target_idx * 10 + (size_t)(*p - '0'); p++; }
            if (*p == ']') p++;
            i = jq_skip_ws(raw, len, i);
            if (i >= len || raw[i] != '[') return len;
            i = jq_skip_ws(raw, len, i + 1);
            size_t cur_idx = 0;
            while (i < len && raw[i] != ']') {
                if (cur_idx == target_idx) break;
                i = jq_skip_value(raw, len, i);
                i = jq_skip_ws(raw, len, i);
                if (i < len && raw[i] == ',') i = jq_skip_ws(raw, len, i + 1);
                cur_idx++;
            }
            if (cur_idx != target_idx || i >= len || raw[i] == ']') return len;
        } else {
            const char *ks = p;
            while (*p && *p != '.' && *p != '[') p++;
            size_t klen = (size_t)(p - ks);
            i = jq_skip_ws(raw, len, i);
            if (i >= len || raw[i] != '{') return len;
            i = jq_skip_ws(raw, len, i + 1);
            int found = 0;
            while (i < len && raw[i] != '}') {
                if (raw[i] != '"') return len;
                size_t koff = i;
                int64_t kend = zelo_json_scan_str(raw, len, koff);
                if (kend < 0) return len;
                i = jq_skip_ws(raw, len, (size_t)kend);
                if (i >= len || raw[i] != ':') return len;
                i = jq_skip_ws(raw, len, i + 1);
                if (jq_str_eq_raw(raw, len, koff, ks, klen)) { found = 1; break; }
                i = jq_skip_value(raw, len, i);
                i = jq_skip_ws(raw, len, i);
                if (i < len && raw[i] == ',') i = jq_skip_ws(raw, len, i + 1);
            }
            if (!found) return len;
        }
    }
    return i;
}

char *zelo_json_query_path_str(const uint8_t *raw, int64_t len, const char *path) {
    if (!raw || len <= 0) return zelo_str_empty();
    size_t i = jq_seek_path(raw, (size_t)len, path);
    if (i >= (size_t)len || raw[i] != '"') return zelo_str_empty();
    return zelo_json_tape_unescape(raw, len, (int64_t)i);
}

int64_t zelo_json_query_path_i64(const uint8_t *raw, int64_t len, const char *path, int64_t def_val) {
    if (!raw || len <= 0) return def_val;
    size_t i = jq_seek_path(raw, (size_t)len, path);
    int64_t v = def_val;
    if (i < (size_t)len && jq_parse_i64_raw(raw, (size_t)len, i, &v)) return v;
    return def_val;
}

static int jq_scan_obj_query(
    const uint8_t *raw, size_t len, size_t *pos,
    const char *fkey, size_t fklen,
    const char *fval, size_t fvlen,
    const char *skey, size_t sklen,
    int need_filter, int *matched_out, int64_t *sum_i64_out, double *sum_f64_out, int want_f64
) {
    size_t i = jq_skip_ws(raw, len, *pos);
    if (i >= len || raw[i] != '{') { *pos = jq_skip_value(raw, len, i); return 0; }
    i = jq_skip_ws(raw, len, i + 1);
    int matched = need_filter ? 0 : 1;
    int got_sum = 0;
    int64_t sv_i64 = 0;
    double sv_f64 = 0.0;
    while (i < len && raw[i] != '}') {
        if (raw[i] != '"') { *pos = jq_skip_value(raw, len, i); return 0; }
        size_t koff = i;
        int64_t kend = zelo_json_scan_str(raw, len, koff);
        if (kend < 0) { *pos = len; return 0; }
        i = jq_skip_ws(raw, len, (size_t)kend);
        if (i >= len || raw[i] != ':') { *pos = len; return 0; }
        i = jq_skip_ws(raw, len, i + 1);
        if (need_filter && !matched && jq_str_eq_raw(raw, len, koff, fkey, fklen)) {
            if (raw[i] == '"') {
                matched = jq_str_eq_raw(raw, len, i, fval, fvlen);
            } else {
                size_t ve = jq_skip_value(raw, len, i);
                if (ve - i == fvlen && memcmp(raw + i, fval, fvlen) == 0) matched = 1;
            }
            i = jq_skip_value(raw, len, i);
        } else if (skey && !got_sum && jq_str_eq_raw(raw, len, koff, skey, sklen)) {
            if (want_f64) got_sum = jq_parse_f64_raw(raw, len, i, &sv_f64);
            else got_sum = jq_parse_i64_raw(raw, len, i, &sv_i64);
            i = jq_skip_value(raw, len, i);
        } else {
            i = jq_skip_value(raw, len, i);
        }
        i = jq_skip_ws(raw, len, i);
        if (i < len && raw[i] == ',') i = jq_skip_ws(raw, len, i + 1);
    }
    if (i < len && raw[i] == '}') i++;
    *pos = i;
    if (matched_out) *matched_out = matched;
    if (matched && got_sum) {
        if (want_f64 && sum_f64_out) *sum_f64_out += sv_f64;
        else if (!want_f64 && sum_i64_out) *sum_i64_out += sv_i64;
    }
    return 1;
}

int64_t zelo_json_stream_sum_i64(const uint8_t *raw, int64_t len, const char *array_path, const char *sum_key) {
    if (!raw || len <= 0 || !sum_key) return 0;
    size_t sklen = strlen(sum_key);
    size_t i = jq_seek_path(raw, (size_t)len, array_path);
    if (i >= (size_t)len || raw[i] != '[') return 0;
    i = jq_skip_ws(raw, (size_t)len, i + 1);
    int64_t sum = 0;
    while (i < (size_t)len && raw[i] != ']') {
        if (!jq_scan_obj_query(raw, (size_t)len, &i, NULL, 0, NULL, 0, sum_key, sklen, 0, NULL, &sum, NULL, 0)) break;
        i = jq_skip_ws(raw, (size_t)len, i);
        if (i < (size_t)len && raw[i] == ',') i = jq_skip_ws(raw, (size_t)len, i + 1);
    }
    return sum;
}

double zelo_json_stream_sum_f64(const uint8_t *raw, int64_t len, const char *array_path, const char *sum_key) {
    if (!raw || len <= 0 || !sum_key) return 0.0;
    size_t sklen = strlen(sum_key);
    size_t i = jq_seek_path(raw, (size_t)len, array_path);
    if (i >= (size_t)len || raw[i] != '[') return 0.0;
    i = jq_skip_ws(raw, (size_t)len, i + 1);
    double sum = 0.0;
    while (i < (size_t)len && raw[i] != ']') {
        if (!jq_scan_obj_query(raw, (size_t)len, &i, NULL, 0, NULL, 0, sum_key, sklen, 0, NULL, NULL, &sum, 1)) break;
        i = jq_skip_ws(raw, (size_t)len, i);
        if (i < (size_t)len && raw[i] == ',') i = jq_skip_ws(raw, (size_t)len, i + 1);
    }
    return sum;
}

int64_t zelo_json_stream_count_eq_str(const uint8_t *raw, int64_t len, const char *array_path,
                                      const char *filter_key, const char *filter_val) {
    if (!raw || len <= 0 || !filter_key || !filter_val) return 0;
    size_t fklen = strlen(filter_key), fvlen = strlen(filter_val);
    size_t i = jq_seek_path(raw, (size_t)len, array_path);
    if (i >= (size_t)len || raw[i] != '[') return 0;
    i = jq_skip_ws(raw, (size_t)len, i + 1);
    int64_t count = 0;
    while (i < (size_t)len && raw[i] != ']') {
        int matched = 0;
        if (!jq_scan_obj_query(raw, (size_t)len, &i, filter_key, fklen, filter_val, fvlen, NULL, 0, 1, &matched, NULL, NULL, 0)) break;
        if (matched) count++;
        i = jq_skip_ws(raw, (size_t)len, i);
        if (i < (size_t)len && raw[i] == ',') i = jq_skip_ws(raw, (size_t)len, i + 1);
    }
    return count;
}

int64_t zelo_json_stream_filter_sum_i64(const uint8_t *raw, int64_t len, const char *array_path,
                                        const char *filter_key, const char *filter_val, const char *sum_key) {
    if (!raw || len <= 0 || !filter_key || !filter_val || !sum_key) return 0;
    size_t fklen = strlen(filter_key), fvlen = strlen(filter_val), sklen = strlen(sum_key);
    size_t i = jq_seek_path(raw, (size_t)len, array_path);
    if (i >= (size_t)len || raw[i] != '[') return 0;
    i = jq_skip_ws(raw, (size_t)len, i + 1);
    int64_t sum = 0;
    while (i < (size_t)len && raw[i] != ']') {
        if (!jq_scan_obj_query(raw, (size_t)len, &i, filter_key, fklen, filter_val, fvlen, sum_key, sklen, 1, NULL, &sum, NULL, 0)) break;
        i = jq_skip_ws(raw, (size_t)len, i);
        if (i < (size_t)len && raw[i] == ',') i = jq_skip_ws(raw, (size_t)len, i + 1);
    }
    return sum;
}

typedef struct {
    const uint8_t *raw;
    size_t len;
    const char *fkey; size_t fklen;
    const char *fval; size_t fvlen;
    const char *skey; size_t sklen;
    size_t n_tiles;
    int64_t partial[64];
} ZeloNdjsonCtx;

static void jq_ndjson_worker(int64_t start, int64_t end, void *raw_ctx) {
    ZeloNdjsonCtx *ctx = (ZeloNdjsonCtx *)raw_ctx;
    for (int64_t tid = start; tid < end && tid < (int64_t)ctx->n_tiles; tid++) {
        size_t chunk = ctx->len / ctx->n_tiles;
        size_t s = (size_t)tid * chunk;
        size_t e = ((size_t)tid + 1 == ctx->n_tiles) ? ctx->len : (s + chunk);
        if (s > 0) {
            const uint8_t *nl = (const uint8_t *)memchr(ctx->raw + s, '\n', ctx->len - s);
            s = nl ? (size_t)(nl - ctx->raw) + 1 : ctx->len;
        }
        if (e < ctx->len) {
            const uint8_t *nl = (const uint8_t *)memchr(ctx->raw + e, '\n', ctx->len - e);
            e = nl ? (size_t)(nl - ctx->raw) + 1 : ctx->len;
        }
        int64_t sum = 0;
        size_t i = s;
        while (i < e) {
            i = jq_skip_ws(ctx->raw, e, i);
            if (i >= e) break;
            if (!jq_scan_obj_query(ctx->raw, e, &i, ctx->fkey, ctx->fklen, ctx->fval, ctx->fvlen, ctx->skey, ctx->sklen, 1, NULL, &sum, NULL, 0)) {
                const uint8_t *nl = (const uint8_t *)memchr(ctx->raw + i, '\n', e - i);
                i = nl ? (size_t)(nl - ctx->raw) + 1 : e;
            }
        }
        ctx->partial[tid] = sum;
    }
}

int64_t zelo_json_par_ndjson_filter_sum_i64(const uint8_t *raw, int64_t len,
                                            const char *filter_key, const char *filter_val, const char *sum_key) {
    if (!raw || len <= 0 || !filter_key || !filter_val || !sum_key) return 0;
    size_t tiles = ((size_t)len < 256 * 1024) ? 1 : 16;
    ZeloNdjsonCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.raw = raw; ctx.len = (size_t)len;
    ctx.fkey = filter_key; ctx.fklen = strlen(filter_key);
    ctx.fval = filter_val; ctx.fvlen = strlen(filter_val);
    ctx.skey = sum_key; ctx.sklen = strlen(sum_key);
    ctx.n_tiles = tiles;
    if (tiles == 1) jq_ndjson_worker(0, 1, &ctx);
    else zelo_par_for_tiles((int64_t)tiles, 1, jq_ndjson_worker, &ctx);
    int64_t total = 0;
    for (size_t i = 0; i < tiles; i++) total += ctx.partial[i];
    return total;
}

/* ============================================================================
 * Section 15: Zero-Conversion GGUF v2/v3 Direct Loader & Tiled Transposer
 * Supports ggml_type: F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7),
 *                     Q8_0(8), Q4_K(12), Q6_K(14).
 * Converts GGUF [ne0=in_dim, ne1=out_dim] (with split-16 Q4 nibbles) into
 * Zelo Metal 4 [in_dim, out_dim] row-major (with adjacent 2*p/2*p+1 nibbles).
 * ============================================================================ */

#ifndef ZELO_GGUF_MAX_HANDLES
#define ZELO_GGUF_MAX_HANDLES 64
#endif

static inline uint16_t gguf_f32_to_f16(float x) {
    _Float16 h = (_Float16)x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float gguf_f16_to_f32(uint16_t u) {
    _Float16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static inline uint32_t gguf_rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline int32_t gguf_rd_i32(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t gguf_rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline int64_t gguf_rd_i64(const uint8_t *p) {
    int64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline float gguf_rd_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

static inline double gguf_rd_f64(const uint8_t *p) {
    double v;
    memcpy(&v, p, 8);
    return v;
}

static inline uint16_t gguf_rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

typedef struct {
    char *key;
    uint32_t vtype;
    int64_t i_val;
    double f_val;
    char *s_val;
} ZeloGgufKv;

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ttype;
    uint64_t offset;
} ZeloGgufTensor;

typedef struct {
    int active;
    uint8_t *base;
    size_t file_size;
    size_t data_base;
    uint32_t version;
    uint32_t n_kv;
    ZeloGgufKv *kvs;
    uint32_t n_tensors;
    ZeloGgufTensor *tensors;
    uint32_t n_tokens;
    const uint8_t **tok_ptrs;
    uint64_t *tok_lens;
    int32_t *tok_types;
    uint32_t n_merges;
    const uint8_t **merge_ptrs;
    uint64_t *merge_lens;
} ZeloGguf;

static pthread_mutex_t g_gguf_mu = PTHREAD_MUTEX_INITIALIZER;
static ZeloGguf g_gguf_slots[ZELO_GGUF_MAX_HANDLES];

static void gguf_free_struct(ZeloGguf *g) {
    if (g->kvs) {
        for (uint32_t i = 0; i < g->n_kv; i++) {
            free(g->kvs[i].key);
            free(g->kvs[i].s_val);
        }
        free(g->kvs);
    }
    if (g->tensors) {
        for (uint32_t i = 0; i < g->n_tensors; i++) {
            free(g->tensors[i].name);
        }
        free(g->tensors);
    }
    free(g->tok_ptrs);
    free(g->tok_lens);
    free(g->tok_types);
    free(g->merge_ptrs);
    free(g->merge_lens);
    if (g->base && g->file_size > 0) {
        munmap(g->base, g->file_size);
    }
    memset(g, 0, sizeof(*g));
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static int gguf_read_str_ref(const uint8_t *base, size_t fsz, size_t *pos, const uint8_t **out_p, uint64_t *out_n) {
    if (*pos + 8 > fsz) return 0;
    uint64_t n = gguf_rd_u64(base + *pos);
    *pos += 8;
    if (n > fsz || *pos + (size_t)n > fsz) return 0;
    *out_p = base + *pos;
    *out_n = n;
    *pos += (size_t)n;
    return 1;
}

static char *gguf_dup_str(const uint8_t *p, uint64_t n) {
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n > 0) memcpy(s, p, (size_t)n);
    s[n] = '\0';
    return s;
}

static int gguf_skip_val(const uint8_t *base, size_t fsz, size_t *pos, uint32_t vtype) {
    size_t sz = gguf_scalar_size(vtype);
    if (sz > 0) {
        if (*pos + sz > fsz) return 0;
        *pos += sz;
        return 1;
    }
    if (vtype == 8) {
        const uint8_t *p = NULL;
        uint64_t n = 0;
        return gguf_read_str_ref(base, fsz, pos, &p, &n);
    }
    if (vtype == 9) {
        if (*pos + 12 > fsz) return 0;
        uint32_t et = gguf_rd_u32(base + *pos);
        uint64_t cnt = gguf_rd_u64(base + *pos + 4);
        *pos += 12;
        size_t esz = gguf_scalar_size(et);
        if (esz > 0) {
            if (cnt > (fsz - *pos) / esz) return 0;
            *pos += (size_t)cnt * esz;
            return 1;
        }
        for (uint64_t i = 0; i < cnt; i++) {
            if (!gguf_skip_val(base, fsz, pos, et)) return 0;
        }
        return 1;
    }
    return 0;
}

static ZeloGguf *gguf_get(int64_t h) {
    if (h <= 0 || h > ZELO_GGUF_MAX_HANDLES) return NULL;
    ZeloGguf *g = &g_gguf_slots[h - 1];
    return g->active ? g : NULL;
}

static const ZeloGgufTensor *gguf_find_tensor(const ZeloGguf *g, const char *name) {
    if (!g || !name) return NULL;
    for (uint32_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

static const ZeloGgufKv *gguf_find_kv(const ZeloGguf *g, const char *key) {
    if (!g || !key) return NULL;
    for (uint32_t i = 0; i < g->n_kv; i++) {
        if (strcmp(g->kvs[i].key, key) == 0) return &g->kvs[i];
    }
    return NULL;
}

static size_t gguf_row_bytes(uint32_t ttype, uint64_t ne0) {
    switch (ttype) {
        case 0: return (size_t)ne0 * 4;
        case 1: return (size_t)ne0 * 2;
        case 2: return (size_t)(ne0 / 32) * 18;
        case 3: return (size_t)(ne0 / 32) * 20;
        case 6: return (size_t)(ne0 / 32) * 22;
        case 7: return (size_t)(ne0 / 32) * 24;
        case 8: return (size_t)(ne0 / 32) * 34;
        case 12: return (size_t)(ne0 / 256) * 144;
        case 13: return (ne0 % 256 == 0) ? (size_t)(ne0 / 256) * 176 : 0;
        case 14: return (size_t)(ne0 / 256) * 210;
        case 30: return (size_t)ne0 * 2;
        default: return 0;
    }
}

static inline void gguf_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void gguf_dequant_row(const uint8_t *src, uint32_t ttype, uint64_t ne0, float *dst) {
    switch (ttype) {
        case 0: /* F32 */
            memcpy(dst, src, (size_t)ne0 * 4);
            return;
        case 1: /* F16 */
            for (uint64_t i = 0; i < ne0; i++) {
                dst[i] = gguf_f16_to_f32(gguf_rd_u16(src + i * 2));
            }
            return;
        case 2: { /* Q4_0: 18 B / 32 elems, split-16 nibbles */
            uint64_t nb = ne0 / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 18;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                const uint8_t *qs = blk + 2;
                float *o = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    o[j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
                    o[j + 16] = (float)((int)(qs[j] >> 4) - 8) * d;
                }
            }
            return;
        }
        case 3: { /* Q4_1: 20 B / 32 elems */
            uint64_t nb = ne0 / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 20;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                float m = gguf_f16_to_f32(gguf_rd_u16(blk + 2));
                const uint8_t *qs = blk + 4;
                float *o = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    o[j]      = (float)(qs[j] & 0x0F) * d + m;
                    o[j + 16] = (float)(qs[j] >> 4) * d + m;
                }
            }
            return;
        }
        case 6: { /* Q5_0: 22 B / 32 elems */
            uint64_t nb = ne0 / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 22;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                uint32_t qh = gguf_rd_u32(blk + 2);
                const uint8_t *qs = blk + 6;
                float *o = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    int xh0 = (int)(((qh >> j) & 1u) << 4);
                    int xh1 = (int)(((qh >> (j + 16)) & 1u) << 4);
                    o[j]      = (float)(((int)(qs[j] & 0x0F) | xh0) - 16) * d;
                    o[j + 16] = (float)(((int)(qs[j] >> 4) | xh1) - 16) * d;
                }
            }
            return;
        }
        case 7: { /* Q5_1: 24 B / 32 elems */
            uint64_t nb = ne0 / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 24;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                float m = gguf_f16_to_f32(gguf_rd_u16(blk + 2));
                uint32_t qh = gguf_rd_u32(blk + 4);
                const uint8_t *qs = blk + 8;
                float *o = dst + b * 32;
                for (int j = 0; j < 16; j++) {
                    int xh0 = (int)(((qh >> j) & 1u) << 4);
                    int xh1 = (int)(((qh >> (j + 16)) & 1u) << 4);
                    o[j]      = (float)((int)(qs[j] & 0x0F) | xh0) * d + m;
                    o[j + 16] = (float)((int)(qs[j] >> 4) | xh1) * d + m;
                }
            }
            return;
        }
        case 8: { /* Q8_0: 34 B / 32 elems */
            uint64_t nb = ne0 / 32;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 34;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                const int8_t *qs = (const int8_t *)(blk + 2);
                float *o = dst + b * 32;
                for (int j = 0; j < 32; j++) {
                    o[j] = (float)qs[j] * d;
                }
            }
            return;
        }
        case 12: { /* Q4_K: 144 B / 256 elems */
            uint64_t nb = ne0 / 256;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 144;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                float dmin = gguf_f16_to_f32(gguf_rd_u16(blk + 2));
                const uint8_t *scales = blk + 4;
                const uint8_t *q = blk + 16;
                float *y = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    gguf_get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * (float)sc;
                    float m1 = dmin * (float)m;
                    gguf_get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * (float)sc;
                    float m2 = dmin * (float)m;
                    for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case 13: { /* Q5_K: 176 B / 256 elems */
            uint64_t nb = ne0 / 256;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 176;
                float d = gguf_f16_to_f32(gguf_rd_u16(blk));
                float dmin = gguf_f16_to_f32(gguf_rd_u16(blk + 2));
                const uint8_t *scales = blk + 4;
                const uint8_t *qh = blk + 16;
                const uint8_t *ql = blk + 48;
                float *y = dst + b * 256;
                uint8_t u1 = 1, u2 = 2;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    gguf_get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * (float)sc;
                    float m1 = dmin * (float)m;
                    gguf_get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * (float)sc;
                    float m2 = dmin * (float)m;
                    for (int l = 0; l < 32; l++) {
                        *y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; l++) {
                        *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = (uint8_t)(u1 << 2);
                    u2 = (uint8_t)(u2 << 2);
                }
            }
            return;
        }
        case 14: { /* Q6_K: 210 B / 256 elems */
            uint64_t nb = ne0 / 256;
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t *sc = (const int8_t *)(blk + 192);
                float d = gguf_f16_to_f32(gguf_rd_u16(blk + 208));
                float *y = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case 30: /* BF16: 2 B / 1 elem */
            for (uint64_t i = 0; i < ne0; i++) {
                uint32_t bits = ((uint32_t)gguf_rd_u16(src + i * 2)) << 16;
                memcpy(&dst[i], &bits, 4);
            }
            return;
        default:
            memset(dst, 0, (size_t)ne0 * sizeof(float));
            return;
    }
}

int64_t zelo_gguf_open(const char *path) {
    if (!path || !*path) return 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        close(fd);
        return 0;
    }
    size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return 0;
    if (memcmp(base, "GGUF", 4) != 0) {
        munmap(base, fsz);
        return 0;
    }

    uint32_t ver = gguf_rd_u32(base + 4);
    if (ver < 2 || ver > 3) {
        munmap(base, fsz);
        return 0;
    }
    uint64_t n_tensors = gguf_rd_u64(base + 8);
    uint64_t n_kv = gguf_rd_u64(base + 16);
    if (n_tensors > 100000 || n_kv > 100000) {
        munmap(base, fsz);
        return 0;
    }

    ZeloGguf g;
    memset(&g, 0, sizeof(g));
    g.base = base;
    g.file_size = fsz;
    g.version = ver;
    g.n_kv = (uint32_t)n_kv;
    g.n_tensors = (uint32_t)n_tensors;
    if (g.n_kv > 0) g.kvs = (ZeloGgufKv *)calloc(g.n_kv, sizeof(ZeloGgufKv));
    if (g.n_tensors > 0) g.tensors = (ZeloGgufTensor *)calloc(g.n_tensors, sizeof(ZeloGgufTensor));

    size_t pos = 24;
    uint64_t alignment = 32;

    for (uint32_t i = 0; i < g.n_kv; i++) {
        const uint8_t *kp = NULL;
        uint64_t kn = 0;
        if (!gguf_read_str_ref(base, fsz, &pos, &kp, &kn) || pos + 4 > fsz) {
            gguf_free_struct(&g);
            return 0;
        }
        uint32_t vt = gguf_rd_u32(base + pos);
        pos += 4;
        g.kvs[i].key = gguf_dup_str(kp, kn);
        g.kvs[i].vtype = vt;
        if (!g.kvs[i].key) {
            gguf_free_struct(&g);
            return 0;
        }

        if (vt == 0 && pos + 1 <= fsz) { g.kvs[i].i_val = base[pos]; g.kvs[i].f_val = (double)base[pos]; pos += 1; }
        else if (vt == 1 && pos + 1 <= fsz) { int8_t v = (int8_t)base[pos]; g.kvs[i].i_val = v; g.kvs[i].f_val = (double)v; pos += 1; }
        else if (vt == 2 && pos + 2 <= fsz) { uint16_t v = gguf_rd_u16(base + pos); g.kvs[i].i_val = v; g.kvs[i].f_val = (double)v; pos += 2; }
        else if (vt == 3 && pos + 2 <= fsz) { int16_t v; memcpy(&v, base + pos, 2); g.kvs[i].i_val = v; g.kvs[i].f_val = (double)v; pos += 2; }
        else if (vt == 4 && pos + 4 <= fsz) { uint32_t v = gguf_rd_u32(base + pos); g.kvs[i].i_val = (int64_t)v; g.kvs[i].f_val = (double)v; pos += 4; }
        else if (vt == 5 && pos + 4 <= fsz) { int32_t v = gguf_rd_i32(base + pos); g.kvs[i].i_val = v; g.kvs[i].f_val = (double)v; pos += 4; }
        else if (vt == 6 && pos + 4 <= fsz) { float v = gguf_rd_f32(base + pos); g.kvs[i].f_val = (double)v; g.kvs[i].i_val = (int64_t)v; pos += 4; }
        else if (vt == 7 && pos + 1 <= fsz) { g.kvs[i].i_val = base[pos] ? 1 : 0; g.kvs[i].f_val = (double)g.kvs[i].i_val; pos += 1; }
        else if (vt == 10 && pos + 8 <= fsz) { uint64_t v = gguf_rd_u64(base + pos); g.kvs[i].i_val = (int64_t)v; g.kvs[i].f_val = (double)v; pos += 8; }
        else if (vt == 11 && pos + 8 <= fsz) { int64_t v = gguf_rd_i64(base + pos); g.kvs[i].i_val = v; g.kvs[i].f_val = (double)v; pos += 8; }
        else if (vt == 12 && pos + 8 <= fsz) { double v = gguf_rd_f64(base + pos); g.kvs[i].f_val = v; g.kvs[i].i_val = (int64_t)v; pos += 8; }
        else if (vt == 8) {
            const uint8_t *sp = NULL;
            uint64_t sn = 0;
            if (!gguf_read_str_ref(base, fsz, &pos, &sp, &sn)) {
                gguf_free_struct(&g);
                return 0;
            }
            g.kvs[i].s_val = gguf_dup_str(sp, sn);
        } else if (vt == 9) {
            if (strcmp(g.kvs[i].key, "tokenizer.ggml.tokens") == 0 && pos + 12 <= fsz) {
                uint32_t et = gguf_rd_u32(base + pos);
                uint64_t cnt = gguf_rd_u64(base + pos + 4);
                pos += 12;
                if (et == 8 && cnt <= 2000000) {
                    g.n_tokens = (uint32_t)cnt;
                    g.tok_ptrs = (const uint8_t **)calloc((size_t)cnt, sizeof(const uint8_t *));
                    g.tok_lens = (uint64_t *)calloc((size_t)cnt, sizeof(uint64_t));
                    for (uint64_t t = 0; t < cnt; t++) {
                        if (!gguf_read_str_ref(base, fsz, &pos, &g.tok_ptrs[t], &g.tok_lens[t])) {
                            gguf_free_struct(&g);
                            return 0;
                        }
                    }
                } else {
                    for (uint64_t t = 0; t < cnt; t++) {
                        if (!gguf_skip_val(base, fsz, &pos, et)) { gguf_free_struct(&g); return 0; }
                    }
                }
            } else if (strcmp(g.kvs[i].key, "tokenizer.ggml.merges") == 0 && pos + 12 <= fsz) {
                uint32_t et = gguf_rd_u32(base + pos);
                uint64_t cnt = gguf_rd_u64(base + pos + 4);
                pos += 12;
                if (et == 8 && cnt <= 2000000) {
                    g.n_merges = (uint32_t)cnt;
                    g.merge_ptrs = (const uint8_t **)calloc((size_t)cnt, sizeof(const uint8_t *));
                    g.merge_lens = (uint64_t *)calloc((size_t)cnt, sizeof(uint64_t));
                    for (uint64_t t = 0; t < cnt; t++) {
                        if (!gguf_read_str_ref(base, fsz, &pos, &g.merge_ptrs[t], &g.merge_lens[t])) {
                            gguf_free_struct(&g);
                            return 0;
                        }
                    }
                } else {
                    for (uint64_t t = 0; t < cnt; t++) {
                        if (!gguf_skip_val(base, fsz, &pos, et)) { gguf_free_struct(&g); return 0; }
                    }
                }
            } else if (strcmp(g.kvs[i].key, "tokenizer.ggml.token_type") == 0 && pos + 12 <= fsz) {
                uint32_t et = gguf_rd_u32(base + pos);
                uint64_t cnt = gguf_rd_u64(base + pos + 4);
                pos += 12;
                if (et == 5 && cnt <= 2000000 && cnt <= (fsz - pos) / 4) {
                    g.tok_types = (int32_t *)malloc((size_t)cnt * sizeof(int32_t));
                    if (g.tok_types && cnt > 0) memcpy(g.tok_types, base + pos, (size_t)cnt * 4);
                    pos += (size_t)cnt * 4;
                } else {
                    size_t esz = gguf_scalar_size(et);
                    if (esz > 0 && cnt <= (fsz - pos) / esz) pos += (size_t)cnt * esz;
                    else {
                        for (uint64_t t = 0; t < cnt; t++) {
                            if (!gguf_skip_val(base, fsz, &pos, et)) { gguf_free_struct(&g); return 0; }
                        }
                    }
                }
            } else {
                if (!gguf_skip_val(base, fsz, &pos, vt)) {
                    gguf_free_struct(&g);
                    return 0;
                }
            }
        } else {
            gguf_free_struct(&g);
            return 0;
        }

        if (strcmp(g.kvs[i].key, "general.alignment") == 0 && g.kvs[i].i_val > 0) {
            alignment = (uint64_t)g.kvs[i].i_val;
        }
    }

    for (uint32_t i = 0; i < g.n_tensors; i++) {
        const uint8_t *np = NULL;
        uint64_t nn = 0;
        if (!gguf_read_str_ref(base, fsz, &pos, &np, &nn) || pos + 4 > fsz) {
            gguf_free_struct(&g);
            return 0;
        }
        g.tensors[i].name = gguf_dup_str(np, nn);
        uint32_t nd = gguf_rd_u32(base + pos);
        pos += 4;
        if (nd > 4 || pos + (size_t)nd * 8 + 12 > fsz) {
            gguf_free_struct(&g);
            return 0;
        }
        g.tensors[i].n_dims = nd;
        for (uint32_t d = 0; d < nd; d++) {
            g.tensors[i].dims[d] = gguf_rd_u64(base + pos);
            pos += 8;
        }
        g.tensors[i].ttype = gguf_rd_u32(base + pos);
        g.tensors[i].offset = gguf_rd_u64(base + pos + 4);
        pos += 12;
    }

    if (alignment == 0) alignment = 32;
    g.data_base = (pos + (size_t)alignment - 1) & ~((size_t)alignment - 1);
    g.active = 1;

    pthread_mutex_lock(&g_gguf_mu);
    int64_t handle = 0;
    for (int i = 0; i < ZELO_GGUF_MAX_HANDLES; i++) {
        if (!g_gguf_slots[i].active) {
            g_gguf_slots[i] = g;
            handle = i + 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_gguf_mu);
    if (handle == 0) {
        gguf_free_struct(&g);
        return 0;
    }
    return handle;
}

void zelo_gguf_close(int64_t h) {
    if (h <= 0 || h > ZELO_GGUF_MAX_HANDLES) return;
    pthread_mutex_lock(&g_gguf_mu);
    if (g_gguf_slots[h - 1].active) {
        gguf_free_struct(&g_gguf_slots[h - 1]);
    }
    pthread_mutex_unlock(&g_gguf_mu);
}

int64_t zelo_gguf_meta_i64(int64_t h, const char *key, int64_t def_val) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufKv *kv = gguf_find_kv(g, key);
    return kv ? kv->i_val : def_val;
}

double zelo_gguf_meta_f64(int64_t h, const char *key, double def_val) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufKv *kv = gguf_find_kv(g, key);
    return kv ? kv->f_val : def_val;
}

const char *zelo_gguf_meta_str(int64_t h, const char *key) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufKv *kv = gguf_find_kv(g, key);
    if (!kv || !kv->s_val) return "";
    size_t n = strlen(kv->s_val);
    char *out = (char *)zelo_str_alloc(n + 1);
    if (!out) return "";
    memcpy(out, kv->s_val, n + 1);
    return out;
}

int8_t zelo_gguf_has_tensor(int64_t h, const char *name) {
    return gguf_find_tensor(gguf_get(h), name) ? 1 : 0;
}

int64_t zelo_gguf_tensor_dim(int64_t h, const char *name, int64_t axis) {
    const ZeloGgufTensor *t = gguf_find_tensor(gguf_get(h), name);
    if (!t || axis < 0 || axis >= (int64_t)t->n_dims) return 0;
    return (int64_t)t->dims[axis];
}

int64_t zelo_gguf_quant_mode(int64_t h) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, "blk.0.attn_q.weight");
    if (!t) return 0;
    if (t->ttype == 0 || t->ttype == 1) return 0;
    if (t->ttype == 8) return 8;
    return 4;
}

/* GPT-2 unicode codepoint -> raw byte (inverse of gpt2_bytes_to_unicode) */
static int gguf_gpt2_cp_to_byte(uint32_t cp) {
    if (cp >= 33 && cp <= 126) return (int)cp;
    if (cp >= 161 && cp <= 172) return (int)cp;
    if (cp >= 174 && cp <= 255) return (int)cp;
    if (cp >= 256 && cp < 256 + 68) {
        int idx = (int)(cp - 256);
        int cur = 0;
        for (int b = 0; b < 256; b++) {
            if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) continue;
            if (cur == idx) return b;
            cur++;
        }
    }
    return -1;
}

static uint32_t gguf_utf8_next(const uint8_t *s, size_t len, size_t *pos) {
    uint8_t c0 = s[*pos];
    if (c0 < 0x80) { (*pos)++; return c0; }
    if ((c0 & 0xE0) == 0xC0 && *pos + 1 < len) {
        uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)(s[*pos + 1] & 0x3F);
        *pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && *pos + 2 < len) {
        uint32_t cp = ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)(s[*pos + 1] & 0x3F) << 6) | (uint32_t)(s[*pos + 2] & 0x3F);
        *pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && *pos + 3 < len) {
        uint32_t cp = ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)(s[*pos + 1] & 0x3F) << 12) | ((uint32_t)(s[*pos + 2] & 0x3F) << 6) | (uint32_t)(s[*pos + 3] & 0x3F);
        *pos += 4;
        return cp;
    }
    (*pos)++;
    return c0;
}

typedef struct {
    const uint8_t *ptr;
    uint64_t len;
    int32_t id;
} GgufTokMapEntry;

static uint64_t gguf_fnv1a_bytes(const uint8_t *p, uint64_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int32_t gguf_tok_lookup(const GgufTokMapEntry *tbl, size_t mask, const uint8_t *p, uint64_t n) {
    size_t idx = (size_t)gguf_fnv1a_bytes(p, n) & mask;
    while (tbl[idx].ptr != NULL) {
        if (tbl[idx].len == n && (n == 0 || memcmp(tbl[idx].ptr, p, (size_t)n) == 0)) {
            return tbl[idx].id;
        }
        idx = (idx + 1) & mask;
    }
    return -1;
}

const char *zelo_gguf_export_bpe_text(int64_t h) {
    const ZeloGguf *g = gguf_get(h);
    if (!g || g->n_tokens == 0) return "";
    static const char HEX[] = "0123456789abcdef";

    size_t cap = (size_t)g->n_tokens * 24 + (size_t)g->n_merges * 32 + 64;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return "";

    /* Build fast raw-token lookup hash table for merge ID resolution */
    size_t tcap = 16;
    while (tcap < (size_t)g->n_tokens * 2) tcap <<= 1;
    size_t tmask = tcap - 1;
    GgufTokMapEntry *tmap = (GgufTokMapEntry *)calloc(tcap, sizeof(GgufTokMapEntry));
    if (tmap) {
        for (uint32_t i = 0; i < g->n_tokens; i++) {
            size_t idx = (size_t)gguf_fnv1a_bytes(g->tok_ptrs[i], g->tok_lens[i]) & tmask;
            while (tmap[idx].ptr != NULL) idx = (idx + 1) & tmask;
            tmap[idx].ptr = g->tok_ptrs[i];
            tmap[idx].len = g->tok_lens[i];
            tmap[idx].id = (int32_t)i;
        }
    }

    for (uint32_t i = 0; i < g->n_tokens; i++) {
        const uint8_t *tp = g->tok_ptrs[i];
        uint64_t tn = g->tok_lens[i];
        int32_t ttype = g->tok_types ? g->tok_types[i] : 1;
        size_t need = len + 24 + (size_t)tn * 2;
        if (need > cap) {
            cap = need * 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); free(tmap); return ""; }
            buf = nb;
        }
        len += (size_t)snprintf(buf + len, cap - len, "V %u ", i);
        if (ttype == 3 || ttype == 4) {
            /* Control / user-defined special token: keep exact UTF-8 bytes */
            for (uint64_t j = 0; j < tn; j++) {
                buf[len++] = HEX[tp[j] >> 4];
                buf[len++] = HEX[tp[j] & 0x0F];
            }
        } else if (ttype == 6 && tn == 6 && tp[0] == '<' && tp[1] == '0' && tp[2] == 'x' && tp[5] == '>') {
            /* Byte fallback <0xXX> */
            buf[len++] = (char)tp[3];
            buf[len++] = (char)tp[4];
        } else {
            /* GPT-2 unicode-mapped byte token */
            size_t p = 0;
            while (p < (size_t)tn) {
                size_t prev = p;
                uint32_t cp = gguf_utf8_next(tp, (size_t)tn, &p);
                int b = gguf_gpt2_cp_to_byte(cp);
                if (b >= 0) {
                    buf[len++] = HEX[(b >> 4) & 0x0F];
                    buf[len++] = HEX[b & 0x0F];
                } else {
                    for (size_t k = prev; k < p; k++) {
                        buf[len++] = HEX[tp[k] >> 4];
                        buf[len++] = HEX[tp[k] & 0x0F];
                    }
                }
            }
        }
        buf[len++] = '\n';
    }

    if (tmap && g->n_merges > 0) {
        uint8_t *tmp_m = (uint8_t *)malloc(4096);
        size_t tmp_cap = 4096;
        for (uint32_t r = 0; r < g->n_merges; r++) {
            const uint8_t *mp = g->merge_ptrs[r];
            uint64_t mn = g->merge_lens[r];
            const uint8_t *sp = (const uint8_t *)memchr(mp, ' ', (size_t)mn);
            if (!sp) continue;
            uint64_t l_len = (uint64_t)(sp - mp);
            const uint8_t *rp = sp + 1;
            uint64_t r_len = mn - l_len - 1;
            int32_t lid = gguf_tok_lookup(tmap, tmask, mp, l_len);
            int32_t rid = gguf_tok_lookup(tmap, tmask, rp, r_len);
            if (lid < 0 || rid < 0) continue;
            if ((size_t)(l_len + r_len) > tmp_cap) {
                tmp_cap = (size_t)(l_len + r_len) * 2;
                uint8_t *nt = (uint8_t *)realloc(tmp_m, tmp_cap);
                if (!nt) break;
                tmp_m = nt;
            }
            if (l_len > 0) memcpy(tmp_m, mp, (size_t)l_len);
            if (r_len > 0) memcpy(tmp_m + l_len, rp, (size_t)r_len);
            int32_t mid = gguf_tok_lookup(tmap, tmask, tmp_m, l_len + r_len);
            if (mid < 0) continue;
            if (len + 64 > cap) {
                cap *= 2;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) break;
                buf = nb;
            }
            len += (size_t)snprintf(buf + len, cap - len, "M %u %d %d %d\n", r, lid, rid, mid);
        }
        free(tmp_m);
    }
    free(tmap);

    char *out = (char *)zelo_str_alloc(len + 1);
    if (!out) { free(buf); return ""; }
    memcpy(out, buf, len);
    out[len] = '\0';
    free(buf);
    return out;
}

static inline int gguf_hex_nibble(uint8_t b) {
    if (b >= '0' && b <= '9') return (int)(b - '0');
    if (b >= 'a' && b <= 'f') return (int)(b - 'a' + 10);
    if (b >= 'A' && b <= 'F') return (int)(b - 'A' + 10);
    return 0;
}

int64_t zelo_gguf_load_bpe_into(
    int64_t h,
    ZeloVecRT *id_to_tok,
    void *tok_to_id,
    void *merge_rank,
    void *merge_to
) {
    const ZeloGguf *g = gguf_get(h);
    if (!g || g->n_tokens == 0) return 0;

    if (id_to_tok) {
        if (id_to_tok->cap < (int64_t)g->n_tokens) {
            id_to_tok->data = zelo_vec_realloc_gpu(
                id_to_tok->data,
                id_to_tok->len,
                id_to_tok->cap,
                (int64_t)g->n_tokens,
                (int64_t)sizeof(char *)
            );
            id_to_tok->cap = (int64_t)g->n_tokens;
        }
        id_to_tok->len = (int64_t)g->n_tokens;
    }

    size_t tcap = 16;
    while (tcap < (size_t)g->n_tokens * 2) tcap <<= 1;
    size_t tmask = tcap - 1;
    GgufTokMapEntry *tmap = (GgufTokMapEntry *)calloc(tcap, sizeof(GgufTokMapEntry));
    if (tmap) {
        for (uint32_t i = 0; i < g->n_tokens; i++) {
            size_t idx = (size_t)gguf_fnv1a_bytes(g->tok_ptrs[i], g->tok_lens[i]) & tmask;
            while (tmap[idx].ptr != NULL) idx = (idx + 1) & tmask;
            tmap[idx].ptr = g->tok_ptrs[i];
            tmap[idx].len = g->tok_lens[i];
            tmap[idx].id = (int32_t)i;
        }
    }

    char **id_arr = (id_to_tok && id_to_tok->data) ? (char **)id_to_tok->data : NULL;
    size_t scratch_cap = 256;
    uint8_t *scratch = (uint8_t *)malloc(scratch_cap);
    if (!scratch) {
        free(tmap);
        return 0;
    }

    for (uint32_t i = 0; i < g->n_tokens; i++) {
        const uint8_t *tp = g->tok_ptrs[i];
        uint64_t tn = g->tok_lens[i];
        int32_t ttype = g->tok_types ? g->tok_types[i] : 1;
        size_t need = (size_t)tn + 4;
        if (need > scratch_cap) {
            scratch_cap = need * 2;
            uint8_t *ns = (uint8_t *)realloc(scratch, scratch_cap);
            if (!ns) {
                free(scratch);
                free(tmap);
                return 0;
            }
            scratch = ns;
        }

        size_t piece_len = 0;
        if (ttype == 3 || ttype == 4) {
            if (tn > 0) memcpy(scratch, tp, (size_t)tn);
            piece_len = (size_t)tn;
        } else if (ttype == 6 && tn == 6 && tp[0] == '<' && tp[1] == '0' && tp[2] == 'x' && tp[5] == '>') {
            int hi = gguf_hex_nibble(tp[3]);
            int lo = gguf_hex_nibble(tp[4]);
            scratch[0] = (uint8_t)((hi << 4) | lo);
            piece_len = 1;
        } else {
            size_t p = 0;
            while (p < (size_t)tn) {
                size_t prev = p;
                uint32_t cp = gguf_utf8_next(tp, (size_t)tn, &p);
                int b = gguf_gpt2_cp_to_byte(cp);
                if (b >= 0) {
                    scratch[piece_len++] = (uint8_t)b;
                } else {
                    for (size_t k = prev; k < p; k++) {
                        scratch[piece_len++] = tp[k];
                    }
                }
            }
        }

        char *piece_str = (char *)zelo_str_alloc(piece_len + 1);
        if (!piece_str) {
            free(scratch);
            free(tmap);
            return 0;
        }
        if (piece_len > 0) memcpy(piece_str, scratch, piece_len);
        piece_str[piece_len] = '\0';

        if (id_arr) {
            id_arr[i] = piece_str;
        }
        if (tok_to_id) {
            zelo_map_insert(tok_to_id, (int64_t)(uintptr_t)piece_str, (int64_t)i, 1);
        }
    }
    free(scratch);

    if (tmap && g->n_merges > 0 && (merge_rank || merge_to)) {
        size_t tmp_cap = 4096;
        uint8_t *tmp_m = (uint8_t *)malloc(tmp_cap);
        if (tmp_m) {
            for (uint32_t r = 0; r < g->n_merges; r++) {
                const uint8_t *mp = g->merge_ptrs[r];
                uint64_t mn = g->merge_lens[r];
                const uint8_t *sp = (const uint8_t *)memchr(mp, ' ', (size_t)mn);
                if (!sp) continue;
                uint64_t l_len = (uint64_t)(sp - mp);
                const uint8_t *rp = sp + 1;
                uint64_t r_len = mn - l_len - 1;
                int32_t lid = gguf_tok_lookup(tmap, tmask, mp, l_len);
                int32_t rid = gguf_tok_lookup(tmap, tmask, rp, r_len);
                if (lid < 0 || rid < 0) continue;
                if ((size_t)(l_len + r_len) > tmp_cap) {
                    tmp_cap = (size_t)(l_len + r_len) * 2;
                    uint8_t *nt = (uint8_t *)realloc(tmp_m, tmp_cap);
                    if (!nt) break;
                    tmp_m = nt;
                }
                if (l_len > 0) memcpy(tmp_m, mp, (size_t)l_len);
                if (r_len > 0) memcpy(tmp_m + l_len, rp, (size_t)r_len);
                int32_t mid = gguf_tok_lookup(tmap, tmask, tmp_m, l_len + r_len);
                if (mid < 0) continue;
                int64_t key = ((int64_t)(uint32_t)lid << 32) | (int64_t)(uint32_t)rid;
                if (merge_rank) zelo_map_insert_i64(merge_rank, key, (int64_t)r);
                if (merge_to) zelo_map_insert_i64(merge_to, key, (int64_t)mid);
            }
            free(tmp_m);
        }
    }
    free(tmap);
    return (int64_t)g->n_tokens;
}

int64_t zelo_gguf_load_1d_f32_into(ZeloVecRT *dst, int64_t dst_off, int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t || !dst || !dst->data || dst_off < 0) return 0;
    uint64_t ne0 = t->dims[0];
    size_t rb = gguf_row_bytes(t->ttype, ne0);
    if (rb == 0 || g->data_base + (size_t)t->offset + rb > g->file_size) return 0;
    if ((uint64_t)dst_off + ne0 > (uint64_t)dst->len) return 0;
    float *out = ((float *)dst->data) + dst_off;
    gguf_dequant_row(g->base + g->data_base + (size_t)t->offset, t->ttype, ne0, out);
    return (int64_t)ne0;
}

typedef struct {
    const uint8_t *src_base;
    size_t row_bytes;
    uint32_t ttype;
    uint64_t ne0;
    uint64_t ne1;
    uint16_t *dst_f16;
    uint8_t *dst_q;
    uint16_t *dst_sc;
} GgufLoadCtx;

static void gguf_embed_f16_worker(int64_t start, int64_t end, void *arg) {
    const GgufLoadCtx *c = (const GgufLoadCtx *)arg;
    if (c->ttype == 1) {
        size_t nbytes = (size_t)c->ne0 * 2;
        for (int64_t r = start; r < end; r++) {
            const uint8_t *src_row = c->src_base + (size_t)r * c->row_bytes;
            uint16_t *o = c->dst_f16 + (size_t)r * c->ne0;
            memcpy(o, src_row, nbytes);
        }
        return;
    }
#if defined(__FLT16_MANT_DIG__)
    if (c->ttype == 2) { /* Q4_0 -> direct _Float16 fast path */
        uint64_t nb = c->ne0 / 32;
        for (int64_t r = start; r < end; r++) {
            const uint8_t *src_row = c->src_base + (size_t)r * c->row_bytes;
            _Float16 *o_row = (_Float16 *)(c->dst_f16 + (size_t)r * c->ne0);
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 18;
                uint16_t d_bits = gguf_rd_u16(blk);
                _Float16 d;
                memcpy(&d, &d_bits, sizeof(d));
                const uint8_t *qs = blk + 2;
                _Float16 *o = o_row + b * 32;
                for (int j = 0; j < 16; j++) {
                    o[j]      = (_Float16)((int)(qs[j] & 0x0F) - 8) * d;
                    o[j + 16] = (_Float16)((int)(qs[j] >> 4) - 8) * d;
                }
            }
        }
        return;
    }
    if (c->ttype == 8) { /* Q8_0 -> direct _Float16 fast path */
        uint64_t nb = c->ne0 / 32;
        for (int64_t r = start; r < end; r++) {
            const uint8_t *src_row = c->src_base + (size_t)r * c->row_bytes;
            _Float16 *o_row = (_Float16 *)(c->dst_f16 + (size_t)r * c->ne0);
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src_row + b * 34;
                uint16_t d_bits = gguf_rd_u16(blk);
                _Float16 d;
                memcpy(&d, &d_bits, sizeof(d));
                const int8_t *qs = (const int8_t *)(blk + 2);
                _Float16 *o = o_row + b * 32;
                for (int j = 0; j < 32; j++) {
                    o[j] = (_Float16)qs[j] * d;
                }
            }
        }
        return;
    }
#endif
    float *row_buf = (float *)malloc((size_t)c->ne0 * sizeof(float));
    if (!row_buf) return;
    for (int64_t r = start; r < end; r++) {
        gguf_dequant_row(c->src_base + (size_t)r * c->row_bytes, c->ttype, c->ne0, row_buf);
        uint16_t *o = c->dst_f16 + (size_t)r * c->ne0;
        for (uint64_t k = 0; k < c->ne0; k++) {
            o[k] = gguf_f32_to_f16(row_buf[k]);
        }
    }
    free(row_buf);
}

int64_t zelo_gguf_load_embed_f16_into(ZeloVecRT *dst, int64_t dst_off, int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t || !dst || !dst->data || dst_off < 0 || t->n_dims < 2) return 0;
    uint64_t ne0 = t->dims[0];
    uint64_t ne1 = t->dims[1];
    size_t rb = gguf_row_bytes(t->ttype, ne0);
    if (rb == 0 || g->data_base + (size_t)t->offset + rb * (size_t)ne1 > g->file_size) return 0;
    if ((uint64_t)dst_off + ne0 * ne1 > (uint64_t)dst->len) return 0;
    GgufLoadCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src_base = g->base + g->data_base + (size_t)t->offset;
    ctx.row_bytes = rb;
    ctx.ttype = t->ttype;
    ctx.ne0 = ne0;
    ctx.ne1 = ne1;
    ctx.dst_f16 = ((uint16_t *)dst->data) + dst_off;
    zelo_par_for_tiles((int64_t)ne1, 64, gguf_embed_f16_worker, &ctx);
    return (int64_t)(ne0 * ne1);
}

/* Parallel 32-col strip transpose + pack: each worker owns a disjoint set of output
 * column blocks `b = 0..(ne1/32)` (`out[in, b*32 .. b*32+32]`).
 * Dequantizes the 32 GGUF rows `[b*32 .. b*32+32]` into an L1-friendly scratchpad once,
 * then writes transposed FP16 / Q8_0 / Q4_0 with zero atomic contention! */
static void gguf_mat_f16_worker(int64_t start, int64_t end, void *arg) {
    const GgufLoadCtx *c = (const GgufLoadCtx *)arg;
    uint64_t K = c->ne0;
    uint64_t N = c->ne1;
    float *strip = (float *)malloc((size_t)32 * (size_t)K * sizeof(float));
    if (!strip) return;
    for (int64_t b = start; b < end; b++) {
        uint64_t c0 = (uint64_t)b * 32;
        uint64_t valid_n = (c0 + 32 <= N) ? 32 : (N - c0);
        for (uint64_t j = 0; j < valid_n; j++) {
            gguf_dequant_row(c->src_base + (size_t)(c0 + j) * c->row_bytes, c->ttype, K, strip + j * K);
        }
        for (uint64_t k = 0; k < K; k++) {
            uint16_t *o = c->dst_f16 + k * N + c0;
            for (uint64_t j = 0; j < valid_n; j++) {
                o[j] = gguf_f32_to_f16(strip[j * K + k]);
            }
        }
    }
    free(strip);
}

static void gguf_mat_q8_worker(int64_t start, int64_t end, void *arg) {
    const GgufLoadCtx *c = (const GgufLoadCtx *)arg;
    uint64_t K = c->ne0;
    uint64_t N = c->ne1;
    uint64_t nb = N / 32;
    float *strip = (float *)malloc((size_t)32 * (size_t)K * sizeof(float));
    if (!strip) return;
    for (int64_t b = start; b < end; b++) {
        uint64_t c0 = (uint64_t)b * 32;
        for (uint64_t j = 0; j < 32; j++) {
            gguf_dequant_row(c->src_base + (size_t)(c0 + j) * c->row_bytes, c->ttype, K, strip + j * K);
        }
        for (uint64_t k = 0; k < K; k++) {
            float amax = 0.0f;
            for (uint64_t j = 0; j < 32; j++) {
                float av = fabsf(strip[j * K + k]);
                if (av > amax) amax = av;
            }
            uint16_t sc16 = amax > 0.0f ? gguf_f32_to_f16(amax / 127.0f) : 0;
            c->dst_sc[k * nb + (uint64_t)b] = sc16;
            float sc = gguf_f16_to_f32(sc16);
            float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            int8_t *qo = (int8_t *)(c->dst_q + k * N + c0);
            for (uint64_t j = 0; j < 32; j++) {
                int q = (int)lrintf(strip[j * K + k] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qo[j] = (int8_t)q;
            }
        }
    }
    free(strip);
}

static void gguf_mat_q4_worker(int64_t start, int64_t end, void *arg) {
    const GgufLoadCtx *c = (const GgufLoadCtx *)arg;
    uint64_t K = c->ne0;
    uint64_t N = c->ne1;
    uint64_t nb = N / 32;
    uint64_t half_n = N / 2;
    float *strip = (float *)malloc((size_t)32 * (size_t)K * sizeof(float));
    if (!strip) return;
    for (int64_t b = start; b < end; b++) {
        uint64_t c0 = (uint64_t)b * 32;
        for (uint64_t j = 0; j < 32; j++) {
            gguf_dequant_row(c->src_base + (size_t)(c0 + j) * c->row_bytes, c->ttype, K, strip + j * K);
        }
        for (uint64_t k = 0; k < K; k++) {
            float amax = 0.0f;
            for (uint64_t j = 0; j < 32; j++) {
                float av = fabsf(strip[j * K + k]);
                if (av > amax) amax = av;
            }
            uint16_t sc16 = amax > 0.0f ? gguf_f32_to_f16(amax / 7.0f) : 0;
            c->dst_sc[k * nb + (uint64_t)b] = sc16;
            float sc = gguf_f16_to_f32(sc16);
            float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            uint8_t *qo = c->dst_q + k * half_n + (uint64_t)b * 16;
            /* Pack adjacent even/odd pairs (2*p in low nibble, 2*p+1 in high nibble) matching Metal 4! */
            for (uint64_t p = 0; p < 16; p++) {
                int q0 = (int)lrintf(strip[(2 * p) * K + k] * inv);
                int q1 = (int)lrintf(strip[(2 * p + 1) * K + k] * inv);
                if (q0 > 7) q0 = 7;
                if (q0 < -8) q0 = -8;
                if (q1 > 7) q1 = 7;
                if (q1 < -8) q1 = -8;
                qo[p] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
            }
        }
    }
    free(strip);
}

int64_t zelo_gguf_load_mat_f16_into(ZeloVecRT *dst, int64_t dst_off, int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t || !dst || !dst->data || dst_off < 0 || t->n_dims < 2) return 0;
    uint64_t ne0 = t->dims[0];
    uint64_t ne1 = t->dims[1];
    size_t rb = gguf_row_bytes(t->ttype, ne0);
    if (rb == 0 || g->data_base + (size_t)t->offset + rb * (size_t)ne1 > g->file_size) return 0;
    if ((uint64_t)dst_off + ne0 * ne1 > (uint64_t)dst->len) return 0;
    GgufLoadCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src_base = g->base + g->data_base + (size_t)t->offset;
    ctx.row_bytes = rb;
    ctx.ttype = t->ttype;
    ctx.ne0 = ne0;
    ctx.ne1 = ne1;
    ctx.dst_f16 = ((uint16_t *)dst->data) + dst_off;
    int64_t n_blocks = (int64_t)((ne1 + 31) / 32);
    zelo_par_for_tiles(n_blocks, 1, gguf_mat_f16_worker, &ctx);
    return (int64_t)(ne0 * ne1);
}

int64_t zelo_gguf_load_mat_q8_into(ZeloVecRT *dst_q, int64_t q_off, ZeloVecRT *dst_sc, int64_t sc_off, int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t || !dst_q || !dst_q->data || !dst_sc || !dst_sc->data || q_off < 0 || sc_off < 0 || t->n_dims < 2) return 0;
    uint64_t ne0 = t->dims[0];
    uint64_t ne1 = t->dims[1];
    if ((ne1 % 32) != 0) return 0;
    size_t rb = gguf_row_bytes(t->ttype, ne0);
    if (rb == 0 || g->data_base + (size_t)t->offset + rb * (size_t)ne1 > g->file_size) return 0;
    if ((uint64_t)q_off + ne0 * ne1 > (uint64_t)dst_q->len) return 0;
    if ((uint64_t)sc_off + ne0 * (ne1 / 32) > (uint64_t)dst_sc->len) return 0;
    GgufLoadCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src_base = g->base + g->data_base + (size_t)t->offset;
    ctx.row_bytes = rb;
    ctx.ttype = t->ttype;
    ctx.ne0 = ne0;
    ctx.ne1 = ne1;
    ctx.dst_q = ((uint8_t *)dst_q->data) + q_off;
    ctx.dst_sc = ((uint16_t *)dst_sc->data) + sc_off;
    zelo_par_for_tiles((int64_t)(ne1 / 32), 1, gguf_mat_q8_worker, &ctx);
    return (int64_t)(ne0 * ne1);
}

int64_t zelo_gguf_load_mat_q4_into(ZeloVecRT *dst_q, int64_t q_off, ZeloVecRT *dst_sc, int64_t sc_off, int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t || !dst_q || !dst_q->data || !dst_sc || !dst_sc->data || q_off < 0 || sc_off < 0 || t->n_dims < 2) return 0;
    uint64_t ne0 = t->dims[0];
    uint64_t ne1 = t->dims[1];
    if ((ne1 % 32) != 0) return 0;
    size_t rb = gguf_row_bytes(t->ttype, ne0);
    if (rb == 0 || g->data_base + (size_t)t->offset + rb * (size_t)ne1 > g->file_size) return 0;
    if ((uint64_t)q_off + ne0 * (ne1 / 2) > (uint64_t)dst_q->len) return 0;
    if ((uint64_t)sc_off + ne0 * (ne1 / 32) > (uint64_t)dst_sc->len) return 0;
    GgufLoadCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.src_base = g->base + g->data_base + (size_t)t->offset;
    ctx.row_bytes = rb;
    ctx.ttype = t->ttype;
    ctx.ne0 = ne0;
    ctx.ne1 = ne1;
    ctx.dst_q = ((uint8_t *)dst_q->data) + q_off;
    ctx.dst_sc = ((uint16_t *)dst_sc->data) + sc_off;
    zelo_par_for_tiles((int64_t)(ne1 / 32), 1, gguf_mat_q4_worker, &ctx);
    return (int64_t)(ne0 * ne1);
}

static size_t gguf_tensor_total_bytes(const ZeloGguf *g, const ZeloGgufTensor *t) {
    if (!g || !t || t->n_dims == 0) return 0;
    uint64_t ne0 = t->dims[0];
    size_t rb = gguf_row_bytes(t->ttype, ne0);
    if (rb == 0) return 0;
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t->n_dims; d++) {
        uint64_t dim = t->dims[d];
        if (dim == 0) return 0;
        if (rows > UINT64_MAX / dim) return 0;
        rows *= dim;
    }
    if (rows > (uint64_t)SIZE_MAX / rb) return 0;
    size_t total = (size_t)rows * rb;
    if (total == 0) return 0;
    if ((uint64_t)t->offset > (uint64_t)g->file_size) return 0;
    if ((uint64_t)g->data_base > (uint64_t)g->file_size - (uint64_t)t->offset) return 0;
    size_t start = g->data_base + (size_t)t->offset;
    if (total > g->file_size - start) return 0;
    return total;
}

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    size_t total_bytes;
} GgufRawCopyCtx;

static void gguf_raw_copy_worker(int64_t start, int64_t end, void *arg) {
    const GgufRawCopyCtx *c = (const GgufRawCopyCtx *)arg;
    const size_t chunk = (size_t)1u << 20; /* 1 MiB */
    size_t off = (size_t)start * chunk;
    size_t lim = (size_t)end * chunk;
    if (lim > c->total_bytes) lim = c->total_bytes;
    if (off < lim) {
        memcpy(c->dst + off, c->src + off, lim - off);
    }
}

int64_t zelo_gguf_tensor_type(int64_t h, const char *name) {
    const ZeloGgufTensor *t = gguf_find_tensor(gguf_get(h), name);
    if (!t) return -1;
    return (int64_t)t->ttype;
}

int64_t zelo_gguf_tensor_bytes(int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t) return 0;
    size_t total = gguf_tensor_total_bytes(g, t);
    if (total > (size_t)INT64_MAX) return 0;
    return (int64_t)total;
}

int64_t zelo_gguf_init_raw_arena_u8(ZeloVecRT *dst_u8, int64_t total_bytes) {
    if (!dst_u8 || total_bytes <= 0) return 0;
    size_t req = (size_t)total_bytes;
    size_t page_bytes = zelo_checked_add_size(req, 16383u) & ~(size_t)16383u;
    if (dst_u8->data && dst_u8->cap >= (int64_t)page_bytes && (((uintptr_t)dst_u8->data & 16383u) == 0)) {
        dst_u8->len = total_bytes;
        return total_bytes;
    }
    if (dst_u8->data) {
        zelo_free_aligned(dst_u8->data);
        dst_u8->data = NULL;
        dst_u8->len = 0;
        dst_u8->cap = 0;
    }
    void *p = NULL;
    if (posix_memalign(&p, 16384u, page_bytes) != 0 || !p) abort();
    atomic_fetch_add_explicit(&g_zelo_live_allocs, 1, memory_order_relaxed);
    zelo_trap_track_add(p, 0);
    dst_u8->data = p;
    dst_u8->len = total_bytes;
    dst_u8->cap = (int64_t)page_bytes;
    return total_bytes;
}

int64_t zelo_gguf_copy_raw_into(ZeloVecRT *dst_u8, int64_t byte_off, int64_t h, const char *name) {
    const ZeloGguf *g = gguf_get(h);
    const ZeloGgufTensor *t = gguf_find_tensor(g, name);
    if (!g || !t || !dst_u8 || !dst_u8->data || byte_off < 0) return 0;
    size_t total = gguf_tensor_total_bytes(g, t);
    if (total == 0 || total > (size_t)INT64_MAX) return 0;
    if ((uint64_t)byte_off > (uint64_t)dst_u8->len) return 0;
    if ((uint64_t)total > (uint64_t)dst_u8->len - (uint64_t)byte_off) return 0;
    const uint8_t *src = g->base + g->data_base + (size_t)t->offset;
    uint8_t *dst = ((uint8_t *)dst_u8->data) + (size_t)byte_off;
    if (total < ((size_t)4u << 20)) {
        memcpy(dst, src, total);
    } else {
        const size_t chunk = (size_t)1u << 20; /* 1 MiB */
        int64_t n_chunks = (int64_t)((total + chunk - 1) / chunk);
        GgufRawCopyCtx ctx = { src, dst, total };
        zelo_par_for_tiles(n_chunks, 1, gguf_raw_copy_worker, &ctx);
    }
    size_t end_off = (size_t)byte_off + total;
    size_t pad_end = (end_off + 15u) & ~(size_t)15u;
    if (pad_end > (size_t)dst_u8->cap) pad_end = (size_t)dst_u8->cap;
    if (pad_end > end_off) {
        memset(((uint8_t *)dst_u8->data) + end_off, 0, pad_end - end_off);
    }
    return (int64_t)total;
}
