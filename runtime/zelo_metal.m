// runtime/zelo_metal.m — Zero-Copy Unified-Memory Apple Silicon Metal 4 GPU Compute Runtime.
//
// Features:
// - Zero CPU<->GPU copy via `newBufferWithBytesNoCopy:` on 16 KiB-aligned Unified Memory buffers.
// - AOT-embedded AIR64 `.metallib` loading + persistent `MTLBinaryArchive` disk cache (compiled AGX GPU ISA!).
// - Pipelined single-`MTLCommandBuffer` batching across consecutive 1D `gpu for`, 2D `gpu for (r,c)`, and GEMM calls.
// - Hardware Apple Silicon `simdgroup_float8x8` tiled shared-memory GEMM (`zelo_gpu_matmul_f32`).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <malloc/malloc.h>
#include <pthread.h>
#include <sys/stat.h>

#define MAX_PIPELINES 128
#define MAX_BUF_CACHE 256
#define GPU_REDUCE_GROUPS 256
#define GPU_THREADS_PER_GROUP 256
#define METAL_MAX_BUFFER_SLOTS 31
#define METAL_MAX_SETBYTES_LEN 4096

typedef struct {
    const char *name;
    const char *msl_ptr;
    uint64_t key_hash;
    BOOL use_metal4;
    id<MTLComputePipelineState> pso;
} PipelineEntry;

typedef struct {
    void *ptr;
    size_t len;
    id<MTLBuffer> buf;
} BufCacheEntry;

typedef struct {
    void *host_ptr;
    size_t byte_len;
} HostRangeEntry;

static pthread_mutex_t g_metal_mu = PTHREAD_MUTEX_INITIALIZER;

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_aot_lib = nil;
static const uint8_t *g_aot_data = NULL;
static size_t g_aot_len = 0;
static id<MTLCommandBuffer> g_active_cb = nil;
static id<MTLComputeCommandEncoder> g_active_enc = nil;

static PipelineEntry g_pipelines[MAX_PIPELINES];
static int g_num_pipelines = 0;

static BufCacheEntry g_buf_cache[MAX_BUF_CACHE];
static int g_num_buf_cache = 0;

// Unbounded dynamic tracking for staged copybacks and ALL in-flight host ranges/MTLBuffers bound to g_active_cb.
static HostRangeEntry *g_staged_hosts = NULL;
static size_t g_num_staged = 0;
static size_t g_cap_staged = 0;
static NSMutableArray<id<MTLBuffer>> *g_staged_bufs = nil;

static HostRangeEntry *g_inflight_ranges = NULL;
static size_t g_num_inflight_ranges = 0;
static size_t g_cap_inflight_ranges = 0;
static NSMutableArray<id<MTLBuffer>> *g_inflight_bufs = nil;

static id<MTLBuffer> g_reduce_out_buf = nil;

static inline int zelo_ranges_overlap(const void *p1, size_t len1, const void *p2, size_t len2) {
    if (!p1 || !p2 || len1 == 0 || len2 == 0) return 0;
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    uintptr_t a1 = (a0 <= UINTPTR_MAX - len1) ? (a0 + len1) : UINTPTR_MAX;
    uintptr_t b1 = (b0 <= UINTPTR_MAX - len2) ? (b0 + len2) : UINTPTR_MAX;
    return (a0 < b1) && (b0 < a1);
}

static uint64_t zl_fnv1a(const char *a, const char *b, const char *c) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const char *strs[3] = { a ? a : "", b ? b : "", c ? c : "" };
    for (int s = 0; s < 3; s++) {
        for (const unsigned char *p = (const unsigned char *)strs[s]; *p; p++) {
            h ^= *p;
            h *= 0x100000001b3ULL;
        }
        h ^= 0xff;
        h *= 0x100000001b3ULL;
    }
    return h;
}

void zelo_gpu_register_metallib(const void *data, int64_t len) {
    pthread_mutex_lock(&g_metal_mu);
    if (data && len > 0) {
        g_aot_data = (const uint8_t *)data;
        g_aot_len = (size_t)len;
    }
    pthread_mutex_unlock(&g_metal_mu);
}

extern void zelo_register_free_hook(void (*hook)(void *));
extern void zelo_gpu_bounds_trap(const char *op, int64_t need, int64_t cap);
void zelo_gpu_sync(void);
static void zelo_gpu_sync_locked(void);

static void zelo_track_inflight_locked(void *host_ptr, size_t byte_len, id<MTLBuffer> buf) {
    if (!g_inflight_bufs) {
        g_inflight_bufs = [[NSMutableArray alloc] init];
    }
    if (buf) {
        [g_inflight_bufs addObject:buf];
    }
    if (!host_ptr || byte_len == 0) return;
    for (size_t i = 0; i < g_num_inflight_ranges; i++) {
        if (g_inflight_ranges[i].host_ptr == host_ptr && g_inflight_ranges[i].byte_len >= byte_len) {
            return;
        }
    }
    if (g_num_inflight_ranges >= g_cap_inflight_ranges) {
        size_t ncap = g_cap_inflight_ranges == 0 ? 64 : g_cap_inflight_ranges * 2;
        if (ncap > SIZE_MAX / sizeof(HostRangeEntry)) abort();
        HostRangeEntry *np = (HostRangeEntry *)realloc(g_inflight_ranges, ncap * sizeof(HostRangeEntry));
        if (!np) abort();
        g_inflight_ranges = np;
        g_cap_inflight_ranges = ncap;
    }
    g_inflight_ranges[g_num_inflight_ranges].host_ptr = host_ptr;
    g_inflight_ranges[g_num_inflight_ranges].byte_len = byte_len;
    g_num_inflight_ranges++;
}

static void zelo_metal_on_free(void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_metal_mu);
    if (!g_dev) {
        pthread_mutex_unlock(&g_metal_mu);
        return;
    }
    // Determine full allocation span so slices inside `ptr` (e.g. `ptr + 4`) are ALWAYS caught!
    size_t alloc_sz = malloc_size(ptr);
    if (alloc_sz == 0) alloc_sz = 1;

    int found = 0;
    for (int i = 0; i < g_num_buf_cache; i++) {
        if (zelo_ranges_overlap(ptr, alloc_sz, g_buf_cache[i].ptr, g_buf_cache[i].len)) {
            found = 1;
            break;
        }
    }
    if (!found) {
        for (size_t i = 0; i < g_num_staged; i++) {
            if (zelo_ranges_overlap(ptr, alloc_sz, g_staged_hosts[i].host_ptr, g_staged_hosts[i].byte_len)) {
                found = 1;
                break;
            }
        }
    }
    if (!found) {
        for (size_t i = 0; i < g_num_inflight_ranges; i++) {
            if (zelo_ranges_overlap(ptr, alloc_sz, g_inflight_ranges[i].host_ptr, g_inflight_ranges[i].byte_len)) {
                found = 1;
                break;
            }
        }
    }
    if (!found) {
        pthread_mutex_unlock(&g_metal_mu);
        return;
    }
    // Flush any in-flight GPU work referencing `ptr` or any interior slice BEFORE memcpy/free!
    zelo_gpu_sync_locked();
    for (int i = 0; i < g_num_buf_cache; ) {
        if (zelo_ranges_overlap(ptr, alloc_sz, g_buf_cache[i].ptr, g_buf_cache[i].len)) {
            g_buf_cache[i].buf = nil;
            g_buf_cache[i] = g_buf_cache[g_num_buf_cache - 1];
            g_buf_cache[g_num_buf_cache - 1].ptr = NULL;
            g_buf_cache[g_num_buf_cache - 1].len = 0;
            g_buf_cache[g_num_buf_cache - 1].buf = nil;
            g_num_buf_cache--;
        } else {
            i++;
        }
    }
    pthread_mutex_unlock(&g_metal_mu);
}

static size_t zelo_check_gpu_slice(
    const char *op,
    const void *ptr,
    int64_t len,
    int64_t off,
    int64_t rows,
    int64_t cols,
    size_t elem_bytes,
    uint64_t max_index_limit,
    uint64_t max_dim_limit
) {
    if (!ptr || len <= 0 || off < 0 || rows <= 0 || cols <= 0 || elem_bytes == 0) {
        zelo_gpu_bounds_trap(op, -1, len);
    }
    if ((uint64_t)rows > max_dim_limit || (uint64_t)cols > max_dim_limit || (uint64_t)off > max_index_limit) {
        zelo_gpu_bounds_trap(op, INT64_MAX, len);
    }
    if (rows > INT64_MAX / cols) {
        zelo_gpu_bounds_trap(op, INT64_MAX, len);
    }
    int64_t count = rows * cols;
    if (off > INT64_MAX - count) {
        zelo_gpu_bounds_trap(op, INT64_MAX, len);
    }
    int64_t need = off + count;
    if (need > len || (uint64_t)need > max_index_limit) {
        zelo_gpu_bounds_trap(op, need, len);
    }
    uint64_t ulen = (uint64_t)len;
    if (ulen > (uint64_t)SIZE_MAX || (size_t)ulen > (SIZE_MAX - 16383) / elem_bytes) {
        zelo_gpu_bounds_trap(op, len, (int64_t)((SIZE_MAX - 16383) / elem_bytes));
    }
    return (size_t)ulen * elem_bytes;
}

static void zelo_validate_gpu_loop_args(
    const char *op,
    int32_t reserved_slots,
    const char *msl_src,
    const char *kernel_name,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars
) {
    if (!msl_src || !kernel_name || n_ptrs < 0 || n_scalars < 0 || reserved_slots < 0) {
        zelo_gpu_bounds_trap(op, -1, 0);
    }
    int64_t total_slots = (int64_t)reserved_slots + (int64_t)n_ptrs + (n_scalars > 0 ? 1 : 0);
    if (total_slots > METAL_MAX_BUFFER_SLOTS) {
        zelo_gpu_bounds_trap(op, total_slots, METAL_MAX_BUFFER_SLOTS);
    }
    if (n_ptrs > 0 && (!ptrs || !byte_lens)) {
        zelo_gpu_bounds_trap(op, n_ptrs, 0);
    }
    if (n_scalars > 0 && !scalars) {
        zelo_gpu_bounds_trap(op, n_scalars, 0);
    }
    if ((uint64_t)n_scalars > (uint64_t)(METAL_MAX_SETBYTES_LEN / sizeof(uint64_t))) {
        zelo_gpu_bounds_trap(op, (int64_t)n_scalars * (int64_t)sizeof(uint64_t), METAL_MAX_SETBYTES_LEN);
    }
    for (int32_t i = 0; i < n_ptrs; i++) {
        if (!ptrs[i] || byte_lens[i] <= 0) {
            zelo_gpu_bounds_trap(op, byte_lens[i], 0);
        }
        if ((uint64_t)byte_lens[i] > (uint64_t)(SIZE_MAX - 16383)) {
            zelo_gpu_bounds_trap(op, byte_lens[i], (int64_t)(SIZE_MAX - 16383));
        }
    }
}

static NSUInteger zelo_checked_span_nsu(const char *op, int64_t start, int64_t end) {
    uint64_t span = (uint64_t)end - (uint64_t)start;
    if (span == 0 || span > (uint64_t)NSUIntegerMax) {
        zelo_gpu_bounds_trap(op, -1, 0);
    }
    return (NSUInteger)span;
}

static void zelo_metal_init_locked(void) {
    if (g_dev) return;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "zelo-gpu: no Metal GPU device available\n");
            abort();
        }
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) {
            fprintf(stderr, "zelo-gpu: failed to create Metal command queue\n");
            abort();
        }
        if (g_aot_data && g_aot_len > 0) {
            dispatch_data_t dd = dispatch_data_create(g_aot_data, g_aot_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NSError *lerr = nil;
            g_aot_lib = [g_dev newLibraryWithData:dd error:&lerr];
        }
        g_reduce_out_buf = [g_dev newBufferWithLength:GPU_REDUCE_GROUPS * 8
                                              options:MTLResourceStorageModeShared];
        if (!g_reduce_out_buf) {
            fprintf(stderr, "zelo-gpu: failed to allocate reduction output buffer\n");
            abort();
        }
        g_staged_bufs = [[NSMutableArray alloc] init];
        g_inflight_bufs = [[NSMutableArray alloc] init];
        zelo_register_free_hook(zelo_metal_on_free);
    }
}

static NSString *zelo_pso_cache_path(const char *msl_src, const char *kernel_name) {
    const char *tmp = getenv("ZELO_CACHE_DIR");
    if (!tmp || !*tmp) tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    NSString *baseStr = [NSString stringWithUTF8String:tmp];
    if (!baseStr) baseStr = @"/tmp";
    NSString *dirStr = [baseStr stringByAppendingPathComponent:@"zelo-metal-cache"];
    [[NSFileManager defaultManager] createDirectoryAtPath:dirStr
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    uint64_t h = zl_fnv1a(g_dev.name.UTF8String, msl_src, kernel_name);
    NSString *fname = [NSString stringWithFormat:@"pso_%016llx.binarch", (unsigned long long)h];
    return [dirStr stringByAppendingPathComponent:fname];
}

static const char *ZELO_GEMM_MSL;
static const char *ZELO_MPP_GEMM_MSL;

static id<MTLComputePipelineState> zelo_get_pipeline_ex(const char *msl_src, const char *kernel_name, BOOL use_metal4) {
    // O(1) pointer fast path ONLY for internal immutable static MSL tables (never for external caller buffers!)
    // Always compares kernel_name contents via strcmp to prevent mutable name buffer false hits.
    if (msl_src == ZELO_GEMM_MSL || msl_src == ZELO_MPP_GEMM_MSL) {
        for (int i = 0; i < g_num_pipelines; i++) {
            if (g_pipelines[i].msl_ptr == msl_src &&
                g_pipelines[i].use_metal4 == use_metal4 &&
                strcmp(g_pipelines[i].name, kernel_name) == 0) {
                return g_pipelines[i].pso;
            }
        }
    }
    uint64_t khash = zl_fnv1a(msl_src, kernel_name, use_metal4 ? "m4" : "m3");
    for (int i = 0; i < g_num_pipelines; i++) {
        if (g_pipelines[i].key_hash == khash &&
            g_pipelines[i].use_metal4 == use_metal4 &&
            strcmp(g_pipelines[i].name, kernel_name) == 0) {
            return g_pipelines[i].pso;
        }
    }
    @autoreleasepool {
        NSError *err = nil;
        NSString *fnName = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> fn = nil;
        if (!use_metal4 && g_aot_lib) {
            fn = [g_aot_lib newFunctionWithName:fnName];
        }
        if (!fn) {
            NSString *src = [NSString stringWithUTF8String:msl_src];
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0)
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
#endif
#if defined(__MAC_26_0)
            if (use_metal4) {
                if (@available(macOS 26.0, *)) {
                    opts.languageVersion = MTLLanguageVersion4_0;
                }
            }
#endif
            id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "zelo-gpu: MSL compile error for `%s`: %s\n--- MSL ---\n%s\n",
                        kernel_name, err ? err.localizedDescription.UTF8String : "unknown", msl_src);
                abort();
            }
            fn = [lib newFunctionWithName:fnName];
        }
        if (!fn) {
            fprintf(stderr, "zelo-gpu: kernel `%s` not found in Metal library\n", kernel_name);
            abort();
        }

        // Persistent `MTLBinaryArchive` disk cache for compiled Apple Silicon AGX GPU machine code!
        MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (strncmp(kernel_name, "zl_simdgroup_gemm", 17) == 0 ||
            strncmp(kernel_name, "zl_mpp_gemm_", 12) == 0 ||
            strncmp(kernel_name, "zl_gpu_red_", 11) == 0) {
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }

        NSString *archPath = zelo_pso_cache_path(msl_src, kernel_name);
        NSURL *archURL = [NSURL fileURLWithPath:archPath];
        BOOL cacheExists = [[NSFileManager defaultManager] fileExistsAtPath:archPath];
        id<MTLComputePipelineState> pso = nil;

        if (cacheExists) {
            MTLBinaryArchiveDescriptor *bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
            bdesc.url = archURL;
            NSError *aerr = nil;
            id<MTLBinaryArchive> arch = [g_dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
            if (arch) {
                desc.binaryArchives = @[arch];
                pso = [g_dev newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&err];
            }
        }
        if (!pso) {
            pso = [g_dev newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
            if (!pso) {
                fprintf(stderr, "zelo-gpu: PSO build failed for `%s`: %s\n",
                        kernel_name, err ? err.localizedDescription.UTF8String : "unknown");
                abort();
            }
            // Serialize native GPU binary into disk archive for subsequent instant warm starts
            MTLBinaryArchiveDescriptor *bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
            NSError *aerr = nil;
            id<MTLBinaryArchive> arch = [g_dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
            if (arch && [arch addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                [arch serializeToURL:archURL error:&aerr];
            }
        }

        if (g_num_pipelines < MAX_PIPELINES) {
            g_pipelines[g_num_pipelines].name = strdup(kernel_name);
            g_pipelines[g_num_pipelines].msl_ptr = (msl_src == ZELO_GEMM_MSL || msl_src == ZELO_MPP_GEMM_MSL) ? msl_src : NULL;
            g_pipelines[g_num_pipelines].key_hash = khash;
            g_pipelines[g_num_pipelines].use_metal4 = use_metal4;
            g_pipelines[g_num_pipelines].pso = pso;
            g_num_pipelines++;
        }
        return pso;
    }
}

static id<MTLComputePipelineState> zelo_get_pipeline(const char *msl_src, const char *kernel_name) {
    return zelo_get_pipeline_ex(msl_src, kernel_name, NO);
}

static int zelo_can_nocopy_wrap(void *ptr, size_t byte_len, size_t *out_aligned) {
    if (((uintptr_t)ptr & 16383) != 0 || byte_len > SIZE_MAX - 16383) return 0;
    size_t aligned_len = (byte_len + 16383) & ~(size_t)16383;
    // Only use page-rounded NoCopy when the heap allocation actually owns the entire rounded page range!
    if (malloc_size(ptr) < aligned_len) return 0;
    *out_aligned = aligned_len;
    return 1;
}

static void zelo_prepare_batch_locked(void *const *ptrs, const size_t *lens, size_t count) {
    // Reject distinct overlapping bindings inside a single dispatch if either requires staging
    for (size_t i = 0; i < count; i++) {
        for (size_t j = i + 1; j < count; j++) {
            if (ptrs[i] != ptrs[j] && zelo_ranges_overlap(ptrs[i], lens[i], ptrs[j], lens[j])) {
                size_t dummy = 0;
                if (!zelo_can_nocopy_wrap(ptrs[i], lens[i], &dummy) ||
                    !zelo_can_nocopy_wrap(ptrs[j], lens[j], &dummy)) {
                    zelo_gpu_bounds_trap("gpu_staged_overlap", (int64_t)lens[i], (int64_t)lens[j]);
                }
            }
        }
    }
    if (g_num_staged == 0) return;
    // Flush pending staged buffers whenever a new binding overlaps any staged range (unless exact/smaller same base)
    for (size_t k = 0; k < count; k++) {
        void *p = ptrs[k];
        size_t need = lens[k];
        for (size_t i = 0; i < g_num_staged; i++) {
            if (zelo_ranges_overlap(p, need, g_staged_hosts[i].host_ptr, g_staged_hosts[i].byte_len)) {
                if (!(g_staged_hosts[i].host_ptr == p && g_staged_hosts[i].byte_len >= need)) {
                    zelo_gpu_sync_locked();
                    return;
                }
            }
        }
    }
}

static id<MTLBuffer> zelo_wrap_buffer_locked(void *ptr, size_t byte_len, int writable) {
    if (!ptr || byte_len == 0 || byte_len > SIZE_MAX - 16383) {
        zelo_gpu_bounds_trap("gpu_wrap_buffer", (int64_t)byte_len, 0);
    }
    size_t aligned_len = 0;
    if (zelo_can_nocopy_wrap(ptr, byte_len, &aligned_len)) {
        int existing_idx = -1;
        for (int i = 0; i < g_num_buf_cache; i++) {
            if (g_buf_cache[i].ptr == ptr) {
                if (g_buf_cache[i].len >= aligned_len) {
                    id<MTLBuffer> cached = g_buf_cache[i].buf;
                    zelo_track_inflight_locked(ptr, aligned_len, cached);
                    return cached;
                }
                existing_idx = i;
                break;
            }
        }
        id<MTLBuffer> buf = [g_dev newBufferWithBytesNoCopy:ptr
                                                     length:aligned_len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (buf) {
            if (existing_idx >= 0) {
                g_buf_cache[existing_idx].len = aligned_len;
                g_buf_cache[existing_idx].buf = buf;
            } else if (g_num_buf_cache < MAX_BUF_CACHE) {
                g_buf_cache[g_num_buf_cache].ptr = ptr;
                g_buf_cache[g_num_buf_cache].len = aligned_len;
                g_buf_cache[g_num_buf_cache].buf = buf;
                g_num_buf_cache++;
            }
            // Always retain and track host range through completion, even when cache is full!
            zelo_track_inflight_locked(ptr, aligned_len, buf);
            return buf;
        }
    }

    // Fallback for tiny/unaligned/non-malloc buffers (e.g. static const .rodata or mmap):
    // reuse an already-staged writable buffer if present, and ONLY register write-back on
    // `zelo_gpu_sync()` when `writable != 0` so read-only/const host memory is NEVER written!
    for (size_t i = 0; i < g_num_staged; i++) {
        if (g_staged_hosts[i].host_ptr == ptr && g_staged_hosts[i].byte_len >= byte_len) {
            id<MTLBuffer> existing = g_staged_bufs[i];
            zelo_track_inflight_locked(ptr, byte_len, existing);
            return existing;
        }
    }
    id<MTLBuffer> sbuf = [g_dev newBufferWithBytes:ptr
                                            length:byte_len
                                           options:MTLResourceStorageModeShared];
    if (!sbuf) {
        fprintf(stderr, "zelo-gpu: failed to stage buffer %p (len %zu)\n", ptr, byte_len);
        abort();
    }
    if (writable) {
        if (g_num_staged >= g_cap_staged) {
            size_t ncap = g_cap_staged == 0 ? 64 : g_cap_staged * 2;
            if (ncap > SIZE_MAX / sizeof(HostRangeEntry)) abort();
            HostRangeEntry *np = (HostRangeEntry *)realloc(g_staged_hosts, ncap * sizeof(HostRangeEntry));
            if (!np) abort();
            g_staged_hosts = np;
            g_cap_staged = ncap;
        }
        if (!g_staged_bufs) {
            g_staged_bufs = [[NSMutableArray alloc] init];
        }
        g_staged_hosts[g_num_staged].host_ptr = ptr;
        g_staged_hosts[g_num_staged].byte_len = byte_len;
        [g_staged_bufs addObject:sbuf];
        g_num_staged++;
    }
    zelo_track_inflight_locked(ptr, byte_len, sbuf);
    return sbuf;
}

static void zelo_ensure_encoder_locked(void) {
    if (!g_active_cb) {
        g_active_cb = [g_queue commandBufferWithUnretainedReferences];
        if (!g_active_cb) {
            fprintf(stderr, "zelo-gpu: failed to allocate Metal command buffer\n");
            abort();
        }
        g_active_enc = [g_active_cb computeCommandEncoder];
        if (!g_active_enc) {
            g_active_cb = nil;
            fprintf(stderr, "zelo-gpu: failed to create Metal compute command encoder\n");
            abort();
        }
    }
}

static void zelo_gpu_sync_locked(void) {
    if (!g_active_cb && g_num_staged == 0 && g_num_inflight_ranges == 0) return;
    @autoreleasepool {
        if (g_active_enc) {
            [g_active_enc endEncoding];
            g_active_enc = nil;
        }
        id<MTLCommandBuffer> cb = g_active_cb;
        g_active_cb = nil;
        if (cb) {
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError *cerr = [cb error];
                [g_staged_bufs removeAllObjects];
                g_num_staged = 0;
                [g_inflight_bufs removeAllObjects];
                g_num_inflight_ranges = 0;
                fprintf(stderr, "zelo-gpu: command buffer failed (status=%lu): %s\n",
                        (unsigned long)[cb status],
                        cerr ? cerr.localizedDescription.UTF8String : "unknown");
                abort();
            }
        }
        for (size_t i = 0; i < g_num_staged; i++) {
            id<MTLBuffer> sbuf = g_staged_bufs[i];
            memcpy(g_staged_hosts[i].host_ptr, [sbuf contents], g_staged_hosts[i].byte_len);
        }
        [g_staged_bufs removeAllObjects];
        g_num_staged = 0;
        [g_inflight_bufs removeAllObjects];
        g_num_inflight_ranges = 0;
    }
}

void zelo_gpu_sync(void) {
    pthread_mutex_lock(&g_metal_mu);
    zelo_gpu_sync_locked();
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_for(
    const char *msl_src,
    const char *kernel_name,
    int64_t start,
    int64_t end,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars,
    uint64_t write_mask
) {
    if (end <= start) return;
    zelo_validate_gpu_loop_args("gpu_for", 1, msl_src, kernel_name, ptrs, byte_lens, n_ptrs, scalars, n_scalars);
    NSUInteger count = zelo_checked_span_nsu("gpu_for", start, end);

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    id<MTLComputePipelineState> pso = zelo_get_pipeline(msl_src, kernel_name);

    @autoreleasepool {
        if (n_ptrs > 0) {
            size_t *lens = (size_t *)malloc((size_t)n_ptrs * sizeof(size_t));
            int *wflags = (int *)malloc((size_t)n_ptrs * sizeof(int));
            if (!lens || !wflags) abort();
            for (int32_t i = 0; i < n_ptrs; i++) {
                lens[i] = (size_t)byte_lens[i];
                wflags[i] = (i < 64) ? (int)((write_mask >> (uint32_t)i) & 1ULL) : 1;
            }
            zelo_prepare_batch_locked((void *const *)ptrs, lens, (size_t)n_ptrs);
            for (int32_t i = 0; i < n_ptrs; i++) {
                for (int32_t j = i + 1; j < n_ptrs; j++) {
                    if (ptrs[j] == ptrs[i]) {
                        if (lens[j] > lens[i]) lens[i] = lens[j];
                        if (wflags[j]) wflags[i] = 1;
                    }
                }
            }
            NSMutableArray<id<MTLBuffer>> *wrapped = [NSMutableArray arrayWithCapacity:(NSUInteger)n_ptrs];
            for (int32_t i = 0; i < n_ptrs; i++) {
                [wrapped addObject:zelo_wrap_buffer_locked(ptrs[i], lens[i], wflags[i])];
            }
            free(lens);
            free(wflags);
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            int64_t range[2] = { start, end };
            [g_active_enc setBytes:range length:sizeof(range) atIndex:0];
            for (int32_t i = 0; i < n_ptrs; i++) {
                [g_active_enc setBuffer:wrapped[(NSUInteger)i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
        } else {
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            int64_t range[2] = { start, end };
            [g_active_enc setBytes:range length:sizeof(range) atIndex:0];
        }
        if (n_scalars > 0) {
            [g_active_enc setBytes:scalars
                            length:(NSUInteger)n_scalars * sizeof(uint64_t)
                           atIndex:(NSUInteger)(1 + n_ptrs)];
        }

        NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;
        if (tg > GPU_THREADS_PER_GROUP) tg = GPU_THREADS_PER_GROUP;
        if (tg > count) tg = count;
        [g_active_enc dispatchThreads:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    pthread_mutex_unlock(&g_metal_mu);
}

/// Pipelined zero-copy 2D Metal GPU dispatch for `gpu for (r, c) in r0..r1, c0..c1` (16x16 tiles!).
void zelo_gpu_for_2d(
    const char *msl_src,
    const char *kernel_name,
    int64_t r0,
    int64_t r1,
    int64_t c0,
    int64_t c1,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars,
    int32_t use_tg_grid,
    uint64_t write_mask
) {
    if (r1 <= r0 || c1 <= c0) return;
    zelo_validate_gpu_loop_args("gpu_for_2d", 1, msl_src, kernel_name, ptrs, byte_lens, n_ptrs, scalars, n_scalars);
    NSUInteger h = zelo_checked_span_nsu("gpu_for_2d.rows", r0, r1);
    NSUInteger w = zelo_checked_span_nsu("gpu_for_2d.cols", c0, c1);

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    id<MTLComputePipelineState> pso = zelo_get_pipeline(msl_src, kernel_name);

    @autoreleasepool {
        if (n_ptrs > 0) {
            size_t *lens = (size_t *)malloc((size_t)n_ptrs * sizeof(size_t));
            int *wflags = (int *)malloc((size_t)n_ptrs * sizeof(int));
            if (!lens || !wflags) abort();
            for (int32_t i = 0; i < n_ptrs; i++) {
                lens[i] = (size_t)byte_lens[i];
                wflags[i] = (i < 64) ? (int)((write_mask >> (uint32_t)i) & 1ULL) : 1;
            }
            zelo_prepare_batch_locked((void *const *)ptrs, lens, (size_t)n_ptrs);
            for (int32_t i = 0; i < n_ptrs; i++) {
                for (int32_t j = i + 1; j < n_ptrs; j++) {
                    if (ptrs[j] == ptrs[i]) {
                        if (lens[j] > lens[i]) lens[i] = lens[j];
                        if (wflags[j]) wflags[i] = 1;
                    }
                }
            }
            NSMutableArray<id<MTLBuffer>> *wrapped = [NSMutableArray arrayWithCapacity:(NSUInteger)n_ptrs];
            for (int32_t i = 0; i < n_ptrs; i++) {
                [wrapped addObject:zelo_wrap_buffer_locked(ptrs[i], lens[i], wflags[i])];
            }
            free(lens);
            free(wflags);
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            int64_t bounds[4] = { r0, r1, c0, c1 };
            [g_active_enc setBytes:bounds length:sizeof(bounds) atIndex:0];
            for (int32_t i = 0; i < n_ptrs; i++) {
                [g_active_enc setBuffer:wrapped[(NSUInteger)i] offset:0 atIndex:(NSUInteger)(1 + i)];
            }
        } else {
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            int64_t bounds[4] = { r0, r1, c0, c1 };
            [g_active_enc setBytes:bounds length:sizeof(bounds) atIndex:0];
        }
        if (n_scalars > 0) {
            [g_active_enc setBytes:scalars
                            length:(NSUInteger)n_scalars * sizeof(uint64_t)
                           atIndex:(NSUInteger)(1 + n_ptrs)];
        }

        if (use_tg_grid) {
            // Exact uniform 16x16 threadgroups so user `shared` tiles + `gpu_barrier()` never deadlock
            MTLSize groups = MTLSizeMake(((w - 1) / 16) + 1, ((h - 1) / 16) + 1, 1);
            [g_active_enc dispatchThreadgroups:groups
                         threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else {
            NSUInteger tgx = w < 16 ? w : 16;
            NSUInteger tgy = h < 16 ? h : 16;
            [g_active_enc dispatchThreads:MTLSizeMake(w, h, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
        }
    }
    pthread_mutex_unlock(&g_metal_mu);
}

/// Apple Silicon Hardware `simdgroup_float8x8` Tiled Shared-Memory Matrix Multiply (`C = A * B`).
/// - Fast path 1 (`M,N % 64 == 0, K % 32 == 0`): 64x64 output tile per 256-thread group (8 simdgroups in 2x4,
///   each holding 8 ZERO-SPILL scalar `simdgroup_float8x8` accumulators covering 32x16 -> 4.6+ TFLOP/s on M5 Pro!).
/// - Fast path 2 (`M,N,K % 32 == 0`): 32x32 output tile per 128-thread group (4 simdgroups, 2x2 scalar accumulators).
/// - General path: arbitrary M, N, K with hardware FMA.
static const char *ZELO_GEMM_MSL =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "struct GemmDims { uint M; uint N; uint K; uint pad; };\n"
    "kernel void zl_simdgroup_gemm64(\n"
    "    device const float *A [[buffer(0)]],\n"
    "    device const float *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant GemmDims &d [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint row_base = tgid.y * 64;\n"
    "    uint col_base = tgid.x * 64;\n"
    "    uint sg_r = (sg_id >> 2) * 32;\n"
    "    uint sg_c = (sg_id & 3) * 16;\n"
    "\n"
    "    threadgroup float As[64][36];\n"
    "    threadgroup float Bs[32][68];\n"
    "\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;\n"
    "    simdgroup_float8x8 c20 = c00, c21 = c00, c30 = c00, c31 = c00;\n"
    "\n"
    "    uint a_r = tid >> 3;          // 0..31 (32 rows x 8 float4 = 256 threads)\n"
    "    uint a_c = (tid & 7) << 2;    // 0, 4, ..., 28\n"
    "    uint b_r = tid >> 4;          // 0..15 (16 rows x 16 float4 = 256 threads)\n"
    "    uint b_c = (tid & 15) << 2;   // 0, 4, ..., 60\n"
    "\n"
    "    for (uint kt = 0; kt < d.K; kt += 32) {\n"
    "        *(threadgroup float4 *)(&As[a_r][a_c])      = *(device const float4 *)(A + (row_base + a_r) * d.K + kt + a_c);\n"
    "        *(threadgroup float4 *)(&As[a_r + 32][a_c]) = *(device const float4 *)(A + (row_base + a_r + 32) * d.K + kt + a_c);\n"
    "        *(threadgroup float4 *)(&Bs[b_r][b_c])      = *(device const float4 *)(B + (kt + b_r) * d.N + col_base + b_c);\n"
    "        *(threadgroup float4 *)(&Bs[b_r + 16][b_c]) = *(device const float4 *)(B + (kt + b_r + 16) * d.N + col_base + b_c);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0; kk < 32; kk += 8) {\n"
    "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36);\n"
    "            simdgroup_load(a1, &As[sg_r + 8][kk], 36);\n"
    "            simdgroup_load(a2, &As[sg_r + 16][kk], 36);\n"
    "            simdgroup_load(a3, &As[sg_r + 24][kk], 36);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 68);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8], 68);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "            simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "            simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    simdgroup_store(c00, C + (row_base + sg_r) * d.N + (col_base + sg_c), d.N);\n"
    "    simdgroup_store(c01, C + (row_base + sg_r) * d.N + (col_base + sg_c + 8), d.N);\n"
    "    simdgroup_store(c10, C + (row_base + sg_r + 8) * d.N + (col_base + sg_c), d.N);\n"
    "    simdgroup_store(c11, C + (row_base + sg_r + 8) * d.N + (col_base + sg_c + 8), d.N);\n"
    "    simdgroup_store(c20, C + (row_base + sg_r + 16) * d.N + (col_base + sg_c), d.N);\n"
    "    simdgroup_store(c21, C + (row_base + sg_r + 16) * d.N + (col_base + sg_c + 8), d.N);\n"
    "    simdgroup_store(c30, C + (row_base + sg_r + 24) * d.N + (col_base + sg_c), d.N);\n"
    "    simdgroup_store(c31, C + (row_base + sg_r + 24) * d.N + (col_base + sg_c + 8), d.N);\n"
    "}\n"
    "\n"
    "kernel void zl_simdgroup_gemm32(\n"
    "    device const float *A [[buffer(0)]],\n"
    "    device const float *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant GemmDims &d [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint row_base = tgid.y * 32;\n"
    "    uint col_base = tgid.x * 32;\n"
    "    uint sg_r = (sg_id >> 1) * 16;\n"
    "    uint sg_c = (sg_id & 1) * 16;\n"
    "\n"
    "    threadgroup float As[32][36];\n"
    "    threadgroup float Bs[32][36];\n"
    "\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    uint load_r0 = tid >> 3;\n"
    "    uint load_c  = (tid & 7) << 2;\n"
    "    uint load_r1 = load_r0 + 16;\n"
    "\n"
    "    for (uint kt = 0; kt < d.K; kt += 32) {\n"
    "        float4 a_top = *(device const float4 *)(A + (row_base + load_r0) * d.K + kt + load_c);\n"
    "        float4 a_bot = *(device const float4 *)(A + (row_base + load_r1) * d.K + kt + load_c);\n"
    "        *(threadgroup float4 *)(&As[load_r0][load_c]) = a_top;\n"
    "        *(threadgroup float4 *)(&As[load_r1][load_c]) = a_bot;\n"
    "\n"
    "        float4 b_top = *(device const float4 *)(B + (kt + load_r0) * d.N + col_base + load_c);\n"
    "        float4 b_bot = *(device const float4 *)(B + (kt + load_r1) * d.N + col_base + load_c);\n"
    "        *(threadgroup float4 *)(&Bs[load_r0][load_c]) = b_top;\n"
    "        *(threadgroup float4 *)(&Bs[load_r1][load_c]) = b_bot;\n"
    "\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0; kk < 32; kk += 8) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36);\n"
    "            simdgroup_load(a1, &As[sg_r + 8][kk], 36);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8], 36);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    simdgroup_store(c00, C + (row_base + sg_r) * d.N + (col_base + sg_c), d.N);\n"
    "    simdgroup_store(c01, C + (row_base + sg_r) * d.N + (col_base + sg_c + 8), d.N);\n"
    "    simdgroup_store(c10, C + (row_base + sg_r + 8) * d.N + (col_base + sg_c), d.N);\n"
    "    simdgroup_store(c11, C + (row_base + sg_r + 8) * d.N + (col_base + sg_c + 8), d.N);\n"
    "}\n"
    "\n"
    "kernel void zl_gemm_general(\n"
    "    device const float *A [[buffer(0)]],\n"
    "    device const float *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant GemmDims &d [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.y >= d.M || gid.x >= d.N) return;\n"
    "    float acc = 0.0f;\n"
    "    for (uint k = 0; k < d.K; k++) {\n"
    "        acc = fma(A[gid.y * d.K + k], B[k * d.N + gid.x], acc);\n"
    "    }\n"
    "    C[gid.y * d.N + gid.x] = acc;\n"
    "}\n"
    "\n"
    "kernel void zl_gemm_f16_general(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const half *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], b_off = d[5];\n"
    "    if (gid.y >= M || gid.x >= N) return;\n"
    "    device const half *a = A + a_off + gid.y * K;\n"
    "    device const half *b = B + b_off + gid.x;\n"
    "    float acc = 0.0f;\n"
    "    for (uint k = 0; k < K; k++) {\n"
    "        acc = fma((float)a[k], (float)b[k * N], acc);\n"
    "    }\n"
    "    C[c_off + gid.y * N + gid.x] = acc;\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_f16_vec4(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const half *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    // Split-K=8 x 32-lane coalesced half4 GEMV (256 threads/TG, 128 output cols/TG, full 256B cache-line reads)\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], b_off = d[5];\n"
    "    uint col = (tgid.x * 32 + tid.x) * 4;\n"
    "    threadgroup float4 sh[8][32];\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (col + 3 < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const half *b = B + b_off + col;\n"
    "        for (uint k = tid.y; k < K; k += 8) {\n"
    "            float av = (float)a[k];\n"
    "            half4 bv = *(device const half4 *)(b + k * N);\n"
    "            acc = fma(float4(bv), av, acc);\n"
    "        }\n"
    "    }\n"
    "    sh[tid.y][tid.x] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid.y == 0 && col + 3 < N) {\n"
    "        float4 total = sh[0][tid.x] + sh[1][tid.x] + sh[2][tid.x] + sh[3][tid.x]\n"
    "                     + sh[4][tid.x] + sh[5][tid.x] + sh[6][tid.x] + sh[7][tid.x];\n"
    "        *(device float4 *)(C + c_off + col) = total;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q8_vec4(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const char *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    // Split-K=8 x 32-lane coalesced char4 Q8_0 (32-elem block scale) GEMV (~1.88x less DRAM traffic than FP16!)\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint col = (tgid.x * 32 + tid.x) * 4;\n"
    "    uint blk = col >> 5;\n"
    "    threadgroup float4 sh[8][32];\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (col + 3 < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const char *q = Q + q_off + col;\n"
    "        device const half *s = S + s_off + blk;\n"
    "        for (uint k = tid.y; k < K; k += 8) {\n"
    "            float av_s = (float)a[k] * (float)s[k * blocks_per_row];\n"
    "            char4 qv = *(device const char4 *)(q + k * N);\n"
    "            acc = fma(float4(qv), av_s, acc);\n"
    "        }\n"
    "    }\n"
    "    sh[tid.y][tid.x] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid.y == 0 && col + 3 < N) {\n"
    "        float4 total = sh[0][tid.x] + sh[1][tid.x] + sh[2][tid.x] + sh[3][tid.x]\n"
    "                     + sh[4][tid.x] + sh[5][tid.x] + sh[6][tid.x] + sh[7][tid.x];\n"
    "        *(device float4 *)(C + c_off + col) = total;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemm_q8_vec4(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const char *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint col = gid.x * 4;\n"
    "    if (gid.y >= M || col + 3 >= N) return;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint blk = col >> 5;\n"
    "    device const half *a = A + a_off + gid.y * K;\n"
    "    device const char *q = Q + q_off + col;\n"
    "    device const half *s = S + s_off + blk;\n"
    "    float4 acc = float4(0.0f);\n"
    "    for (uint k = 0; k < K; k++) {\n"
    "        float av_s = (float)a[k] * (float)s[k * blocks_per_row];\n"
    "        char4 qv = *(device const char4 *)(q + k * N);\n"
    "        acc = fma(float4(qv), av_s, acc);\n"
    "    }\n"
    "    *(device float4 *)(C + c_off + gid.y * N + col) = acc;\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q4_vec8(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const uchar *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint2 tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    // Split-K=8 x 32-lane coalesced uchar4 Q4_0 (32-elem block scale, 8 cols/thread, 256 cols/TG)\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint half_N = N >> 1;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint col8 = (tgid.x * 32 + tid.x) * 8;\n"
    "    uint blk = col8 >> 5;\n"
    "    threadgroup float4 sh0[8][32];\n"
    "    threadgroup float4 sh1[8][32];\n"
    "    float4 acc0 = float4(0.0f);\n"
    "    float4 acc1 = float4(0.0f);\n"
    "    if (col8 + 7 < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const uchar *q = Q + q_off + (col8 >> 1);\n"
    "        device const half *s = S + s_off + blk;\n"
    "        for (uint k = tid.y; k < K; k += 8) {\n"
    "            float av_s = (float)a[k] * (float)s[k * blocks_per_row];\n"
    "            uchar4 qv = *(device const uchar4 *)(q + k * half_N);\n"
    "            float4 w0 = float4(\n"
    "                int(qv.x & 0x0Fu) - 8,\n"
    "                int((qv.x >> 4) & 0x0Fu) - 8,\n"
    "                int(qv.y & 0x0Fu) - 8,\n"
    "                int((qv.y >> 4) & 0x0Fu) - 8\n"
    "            );\n"
    "            float4 w1 = float4(\n"
    "                int(qv.z & 0x0Fu) - 8,\n"
    "                int((qv.z >> 4) & 0x0Fu) - 8,\n"
    "                int(qv.w & 0x0Fu) - 8,\n"
    "                int((qv.w >> 4) & 0x0Fu) - 8\n"
    "            );\n"
    "            acc0 = fma(w0, av_s, acc0);\n"
    "            acc1 = fma(w1, av_s, acc1);\n"
    "        }\n"
    "    }\n"
    "    sh0[tid.y][tid.x] = acc0;\n"
    "    sh1[tid.y][tid.x] = acc1;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid.y == 0 && col8 + 7 < N) {\n"
    "        float4 tot0 = sh0[0][tid.x] + sh0[1][tid.x] + sh0[2][tid.x] + sh0[3][tid.x]\n"
    "                    + sh0[4][tid.x] + sh0[5][tid.x] + sh0[6][tid.x] + sh0[7][tid.x];\n"
    "        float4 tot1 = sh1[0][tid.x] + sh1[1][tid.x] + sh1[2][tid.x] + sh1[3][tid.x]\n"
    "                    + sh1[4][tid.x] + sh1[5][tid.x] + sh1[6][tid.x] + sh1[7][tid.x];\n"
    "        *(device float4 *)(C + c_off + col8)     = tot0;\n"
    "        *(device float4 *)(C + c_off + col8 + 4) = tot1;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemm_q4_vec8(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const uchar *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint col8 = gid.x * 8;\n"
    "    if (gid.y >= M || col8 + 7 >= N) return;\n"
    "    uint half_N = N >> 1;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint blk = col8 >> 5;\n"
    "    device const half *a = A + a_off + gid.y * K;\n"
    "    device const uchar *q = Q + q_off + (col8 >> 1);\n"
    "    device const half *s = S + s_off + blk;\n"
    "    float4 acc0 = float4(0.0f);\n"
    "    float4 acc1 = float4(0.0f);\n"
    "    for (uint k = 0; k < K; k++) {\n"
    "        float av_s = (float)a[k] * (float)s[k * blocks_per_row];\n"
    "        uchar4 qv = *(device const uchar4 *)(q + k * half_N);\n"
    "        float4 w0 = float4(\n"
    "            int(qv.x & 0x0Fu) - 8,\n"
    "            int((qv.x >> 4) & 0x0Fu) - 8,\n"
    "            int(qv.y & 0x0Fu) - 8,\n"
    "            int((qv.y >> 4) & 0x0Fu) - 8\n"
    "        );\n"
    "        float4 w1 = float4(\n"
    "            int(qv.z & 0x0Fu) - 8,\n"
    "            int((qv.z >> 4) & 0x0Fu) - 8,\n"
    "            int(qv.w & 0x0Fu) - 8,\n"
    "            int((qv.w >> 4) & 0x0Fu) - 8\n"
    "        );\n"
    "        acc0 = fma(w0, av_s, acc0);\n"
    "        acc1 = fma(w1, av_s, acc1);\n"
    "    }\n"
    "    *(device float4 *)(C + c_off + gid.y * N + col8)     = acc0;\n"
    "    *(device float4 *)(C + c_off + gid.y * N + col8 + 4) = acc1;\n"
    "}\n";

#if defined(__MAC_26_0)
/// Apple Silicon Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) GEMM kernels:
/// - `zl_mpp_gemm_f16_128`: 128x128 8-simdgroup FP16xFP16->FP32 -> 12.8+ TFLOP/s on Apple M5 Pro!
/// - `zl_mpp_gemm_f16_64`:   64x64  4-simdgroup FP16xFP16->FP32 (arbitrary M, N, K)
/// - `zl_mpp_gemm_f32_64`:   64x64  4-simdgroup FP32xFP32->FP32 -> 5.5+ TFLOP/s on Apple M5 Pro!
static const char *ZELO_MPP_GEMM_MSL =
    "#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "kernel void zl_mpp_gemm_f16_128(\n"
    "    device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + d[4], dextents<int32_t, 2>(d[2], d[0]));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + d[5], dextents<int32_t, 2>(d[1], d[2]));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + d[3], dextents<int32_t, 2>(d[1], d[0]));\n"
    "    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, false, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<8>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 128);\n"
    "    auto sB = tB.slice((int)tgid.x * 128, 0);\n"
    "    auto sC = tC.slice((int)tgid.x * 128, (int)tgid.y * 128);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n"
    "kernel void zl_mpp_gemm_f16_64(\n"
    "    device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + d[4], dextents<int32_t, 2>(d[2], d[0]));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + d[5], dextents<int32_t, 2>(d[1], d[2]));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + d[3], dextents<int32_t, 2>(d[1], d[0]));\n"
    "    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, false, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 64);\n"
    "    auto sB = tB.slice((int)tgid.x * 64, 0);\n"
    "    auto sC = tC.slice((int)tgid.x * 64, (int)tgid.y * 64);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n"
    "kernel void zl_mpp_gemm_f32_64(\n"
    "    device float *A [[buffer(0)]], device float *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint4 &d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(d.z, d.x));\n"
    "    auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(d.y, d.z));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(d.y, d.x));\n"
    "    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, false, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 64);\n"
    "    auto sB = tB.slice((int)tgid.x * 64, 0);\n"
    "    auto sC = tC.slice((int)tgid.x * 64, (int)tgid.y * 64);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n";
#endif

void zelo_gpu_matmul_f32(
    void *c_ptr, int64_t c_len,
    void *a_ptr, int64_t a_len,
    void *b_ptr, int64_t b_len,
    int64_t M,
    int64_t N,
    int64_t K
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    size_t c_bytes = zelo_check_gpu_slice("gpu_matmul_f32.C", c_ptr, c_len, 0, M, N, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t a_bytes = zelo_check_gpu_slice("gpu_matmul_f32.A", a_ptr, a_len, 0, M, K, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t b_bytes = zelo_check_gpu_slice("gpu_matmul_f32.B", b_ptr, b_len, 0, K, N, sizeof(float), UINT32_MAX, INT32_MAX);

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    void *batch_ptrs[3] = { a_ptr, b_ptr, c_ptr };
    size_t batch_lens[3] = { a_bytes, b_bytes, c_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);

#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        if (M >= 64 && N >= 64 && K >= 32) {
            id<MTLComputePipelineState> pso = zelo_get_pipeline_ex(ZELO_MPP_GEMM_MSL, "zl_mpp_gemm_f32_64", YES);
            @autoreleasepool {
                id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_ptr, a_bytes, 0);
                id<MTLBuffer> bufB = zelo_wrap_buffer_locked(b_ptr, b_bytes, 0);
                id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_ptr, c_bytes, 1);
                zelo_ensure_encoder_locked();
                [g_active_enc setComputePipelineState:pso];
                uint32_t dims[4] = { (uint32_t)M, (uint32_t)N, (uint32_t)K, 0 };
                [g_active_enc setBuffer:bufA offset:0 atIndex:0];
                [g_active_enc setBuffer:bufB offset:0 atIndex:1];
                [g_active_enc setBuffer:bufC offset:0 atIndex:2];
                [g_active_enc setBytes:dims length:sizeof(dims) atIndex:3];
                MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            pthread_mutex_unlock(&g_metal_mu);
            return;
        }
    }
#endif

    BOOL aligned64 = (M >= 64) && (N >= 64) && ((M & 63) == 0) && ((N & 63) == 0) && ((K & 31) == 0);
    BOOL aligned32 = ((M & 31) == 0) && ((N & 31) == 0) && ((K & 31) == 0);
    const char *kname = aligned64 ? "zl_simdgroup_gemm64"
                      : (aligned32 ? "zl_simdgroup_gemm32" : "zl_gemm_general");
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, kname);

    @autoreleasepool {
        id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_ptr, a_bytes, 0);
        id<MTLBuffer> bufB = zelo_wrap_buffer_locked(b_ptr, b_bytes, 0);
        id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_ptr, c_bytes, 1);
        zelo_ensure_encoder_locked();
        [g_active_enc setComputePipelineState:pso];
        uint32_t dims[4] = { (uint32_t)M, (uint32_t)N, (uint32_t)K, 0 };

        [g_active_enc setBuffer:bufA offset:0 atIndex:0];
        [g_active_enc setBuffer:bufB offset:0 atIndex:1];
        [g_active_enc setBuffer:bufC offset:0 atIndex:2];
        [g_active_enc setBytes:dims length:sizeof(dims) atIndex:3];

        if (aligned64) {
            MTLSize groups = MTLSizeMake((NSUInteger)(N / 64), (NSUInteger)(M / 64), 1);
            MTLSize tg = MTLSizeMake(256, 1, 1);
            [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        } else if (aligned32) {
            MTLSize groups = MTLSizeMake((NSUInteger)(N / 32), (NSUInteger)(M / 32), 1);
            MTLSize tg = MTLSizeMake(128, 1, 1);
            [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        } else {
            NSUInteger tgx = (NSUInteger)N < 16 ? (NSUInteger)N : 16;
            NSUInteger tgy = (NSUInteger)M < 16 ? (NSUInteger)M : 16;
            [g_active_enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
        }
    }
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_matmul_f16_off(
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *b_f16_ptr, int64_t b_len, int64_t b_off,
    int64_t M,
    int64_t N,
    int64_t K
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    size_t c_bytes = zelo_check_gpu_slice("gpu_matmul_f16.C", c_f32_ptr, c_len, c_off, M, N, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t a_bytes = zelo_check_gpu_slice("gpu_matmul_f16.A", a_f16_ptr, a_len, a_off, M, K, 2, UINT32_MAX, INT32_MAX);
    size_t b_bytes = zelo_check_gpu_slice("gpu_matmul_f16.B", b_f16_ptr, b_len, b_off, K, N, 2, UINT32_MAX, INT32_MAX);

    uint32_t dims[8] = {
        (uint32_t)M, (uint32_t)N, (uint32_t)K,
        (uint32_t)c_off, (uint32_t)a_off, (uint32_t)b_off, 0, 0
    };

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    void *batch_ptrs[3] = { a_f16_ptr, b_f16_ptr, c_f32_ptr };
    size_t batch_lens[3] = { a_bytes, b_bytes, c_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);

    // High-bandwidth coalesced half4 Split-K=8 GEMV fast path for single-token autoregressive LLM Decode (M == 1)!
    if (M == 1 && (N & 3) == 0 && ((c_off & 3) == 0) && ((b_off & 3) == 0)) {
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_gemv_f16_vec4");
        @autoreleasepool {
            id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
            id<MTLBuffer> bufB = zelo_wrap_buffer_locked(b_f16_ptr, b_bytes, 0);
            id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            [g_active_enc setBuffer:bufA offset:0 atIndex:0];
            [g_active_enc setBuffer:bufB offset:0 atIndex:1];
            [g_active_enc setBuffer:bufC offset:0 atIndex:2];
            [g_active_enc setBytes:dims length:sizeof(dims) atIndex:3];
            NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 128 + 1);
            [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        pthread_mutex_unlock(&g_metal_mu);
        return;
    }

#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        if (M >= 2) {
            BOOL use128 = (M >= 128) && (N >= 128);
            const char *kname = use128 ? "zl_mpp_gemm_f16_128" : "zl_mpp_gemm_f16_64";
            id<MTLComputePipelineState> pso = zelo_get_pipeline_ex(ZELO_MPP_GEMM_MSL, kname, YES);
            @autoreleasepool {
                id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
                id<MTLBuffer> bufB = zelo_wrap_buffer_locked(b_f16_ptr, b_bytes, 0);
                id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
                zelo_ensure_encoder_locked();
                [g_active_enc setComputePipelineState:pso];
                [g_active_enc setBuffer:bufA offset:0 atIndex:0];
                [g_active_enc setBuffer:bufB offset:0 atIndex:1];
                [g_active_enc setBuffer:bufC offset:0 atIndex:2];
                [g_active_enc setBytes:dims length:sizeof(dims) atIndex:3];
                if (use128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            pthread_mutex_unlock(&g_metal_mu);
            return;
        }
    }
#endif

    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_gemm_f16_general");
    @autoreleasepool {
        id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
        id<MTLBuffer> bufB = zelo_wrap_buffer_locked(b_f16_ptr, b_bytes, 0);
        id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
        zelo_ensure_encoder_locked();
        [g_active_enc setComputePipelineState:pso];
        [g_active_enc setBuffer:bufA offset:0 atIndex:0];
        [g_active_enc setBuffer:bufB offset:0 atIndex:1];
        [g_active_enc setBuffer:bufC offset:0 atIndex:2];
        [g_active_enc setBytes:dims length:sizeof(dims) atIndex:3];
        NSUInteger tgx = (NSUInteger)N < 16 ? (NSUInteger)N : 16;
        NSUInteger tgy = (NSUInteger)M < 16 ? (NSUInteger)M : 16;
        [g_active_enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
    }
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_matmul_f16(
    void *c_f32_ptr, int64_t c_len,
    void *a_f16_ptr, int64_t a_len,
    void *b_f16_ptr, int64_t b_len,
    int64_t M,
    int64_t N,
    int64_t K
) {
    zelo_gpu_matmul_f16_off(c_f32_ptr, c_len, 0, a_f16_ptr, a_len, 0, b_f16_ptr, b_len, 0, M, N, K);
}

void zelo_gpu_matmul_q8_off(
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *q_i8_ptr,  int64_t q_len, int64_t q_off,
    void *s_f16_ptr, int64_t s_len, int64_t s_off,
    int64_t M,
    int64_t N,
    int64_t K
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((N & 31) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_q8_off.N_align32", N, 32);
    }
    if ((q_off & 3) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_q8_off.q_off_align4", q_off, 4);
    }
    if ((c_off & 3) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_q8_off.c_off_align4", c_off, 4);
    }
    size_t c_bytes = zelo_check_gpu_slice("gpu_matmul_q8.C", c_f32_ptr, c_len, c_off, M, N, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t a_bytes = zelo_check_gpu_slice("gpu_matmul_q8.A", a_f16_ptr, a_len, a_off, M, K, 2, UINT32_MAX, INT32_MAX);
    size_t q_bytes = zelo_check_gpu_slice("gpu_matmul_q8.Q", q_i8_ptr,  q_len, q_off, K, N, 1, UINT32_MAX, INT32_MAX);
    size_t s_bytes = zelo_check_gpu_slice("gpu_matmul_q8.S", s_f16_ptr, s_len, s_off, K, N >> 5, 2, UINT32_MAX, INT32_MAX);

    uint32_t dims[8] = {
        (uint32_t)M, (uint32_t)N, (uint32_t)K,
        (uint32_t)c_off, (uint32_t)a_off, (uint32_t)q_off, (uint32_t)s_off, 0
    };

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    void *batch_ptrs[4] = { a_f16_ptr, q_i8_ptr, s_f16_ptr, c_f32_ptr };
    size_t batch_lens[4] = { a_bytes, q_bytes, s_bytes, c_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 4);

    @autoreleasepool {
        id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
        id<MTLBuffer> bufQ = zelo_wrap_buffer_locked(q_i8_ptr, q_bytes, 0);
        id<MTLBuffer> bufS = zelo_wrap_buffer_locked(s_f16_ptr, s_bytes, 0);
        id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
        zelo_ensure_encoder_locked();

        if (M == 1) {
            id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_gemv_q8_vec4");
            [g_active_enc setComputePipelineState:pso];
            [g_active_enc setBuffer:bufA offset:0 atIndex:0];
            [g_active_enc setBuffer:bufQ offset:0 atIndex:1];
            [g_active_enc setBuffer:bufS offset:0 atIndex:2];
            [g_active_enc setBuffer:bufC offset:0 atIndex:3];
            [g_active_enc setBytes:dims length:sizeof(dims) atIndex:4];
            NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 128 + 1);
            [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else {
            id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_gemm_q8_vec4");
            [g_active_enc setComputePipelineState:pso];
            [g_active_enc setBuffer:bufA offset:0 atIndex:0];
            [g_active_enc setBuffer:bufQ offset:0 atIndex:1];
            [g_active_enc setBuffer:bufS offset:0 atIndex:2];
            [g_active_enc setBuffer:bufC offset:0 atIndex:3];
            [g_active_enc setBytes:dims length:sizeof(dims) atIndex:4];
            NSUInteger cols4 = (NSUInteger)(N / 4);
            NSUInteger tgx = cols4 < 16 ? cols4 : 16;
            NSUInteger tgy = (NSUInteger)M < 16 ? (NSUInteger)M : 16;
            [g_active_enc dispatchThreads:MTLSizeMake(cols4, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
        }
    }
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_matmul_q4_off(
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *q_u8_ptr,  int64_t q_len, int64_t q_off,
    void *s_f16_ptr, int64_t s_len, int64_t s_off,
    int64_t M,
    int64_t N,
    int64_t K
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((N & 31) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_q4_off.N_align32", N, 32);
    }
    if ((q_off & 3) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_q4_off.q_off_align4", q_off, 4);
    }
    if ((c_off & 3) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_q4_off.c_off_align4", c_off, 4);
    }
    size_t c_bytes = zelo_check_gpu_slice("gpu_matmul_q4.C", c_f32_ptr, c_len, c_off, M, N, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t a_bytes = zelo_check_gpu_slice("gpu_matmul_q4.A", a_f16_ptr, a_len, a_off, M, K, 2, UINT32_MAX, INT32_MAX);
    size_t q_bytes = zelo_check_gpu_slice("gpu_matmul_q4.Q", q_u8_ptr,  q_len, q_off, K, N >> 1, 1, UINT32_MAX, INT32_MAX);
    size_t s_bytes = zelo_check_gpu_slice("gpu_matmul_q4.S", s_f16_ptr, s_len, s_off, K, N >> 5, 2, UINT32_MAX, INT32_MAX);

    uint32_t dims[8] = {
        (uint32_t)M, (uint32_t)N, (uint32_t)K,
        (uint32_t)c_off, (uint32_t)a_off, (uint32_t)q_off, (uint32_t)s_off, 0
    };

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    void *batch_ptrs[4] = { a_f16_ptr, q_u8_ptr, s_f16_ptr, c_f32_ptr };
    size_t batch_lens[4] = { a_bytes, q_bytes, s_bytes, c_bytes };
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (batch_ptrs[j] == batch_ptrs[i] && batch_lens[j] > batch_lens[i]) {
                batch_lens[i] = batch_lens[j];
            }
        }
    }
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 4);

    @autoreleasepool {
        id<MTLBuffer> bufA = zelo_wrap_buffer_locked(batch_ptrs[0], batch_lens[0], 0);
        id<MTLBuffer> bufQ = zelo_wrap_buffer_locked(batch_ptrs[1], batch_lens[1], 0);
        id<MTLBuffer> bufS = zelo_wrap_buffer_locked(batch_ptrs[2], batch_lens[2], 0);
        id<MTLBuffer> bufC = zelo_wrap_buffer_locked(batch_ptrs[3], batch_lens[3], 1);
        const char *kname = (M == 1) ? "zl_gemv_q4_vec8" : "zl_gemm_q4_vec8";
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, kname);
        zelo_ensure_encoder_locked();
        [g_active_enc setComputePipelineState:pso];
        [g_active_enc setBuffer:bufA offset:0 atIndex:0];
        [g_active_enc setBuffer:bufQ offset:0 atIndex:1];
        [g_active_enc setBuffer:bufS offset:0 atIndex:2];
        [g_active_enc setBuffer:bufC offset:0 atIndex:3];
        [g_active_enc setBytes:dims length:sizeof(dims) atIndex:4];

        if (M == 1) {
            NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 256 + 1);
            [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        } else {
            NSUInteger cols8 = (NSUInteger)(N / 8);
            NSUInteger tgx = cols8 < 16 ? cols8 : 16;
            NSUInteger tgy = (NSUInteger)M < 16 ? (NSUInteger)M : 16;
            [g_active_enc dispatchThreads:MTLSizeMake(cols8, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
        }
    }
    pthread_mutex_unlock(&g_metal_mu);
}

static void zelo_gpu_reduce_dispatch_locked(
    const char *msl_src,
    const char *kernel_name,
    int64_t start,
    int64_t end,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars
) {
    zelo_metal_init_locked();
    id<MTLComputePipelineState> pso = zelo_get_pipeline(msl_src, kernel_name);

    @autoreleasepool {
        if (n_ptrs > 0) {
            size_t *lens = (size_t *)malloc((size_t)n_ptrs * sizeof(size_t));
            if (!lens) abort();
            for (int32_t i = 0; i < n_ptrs; i++) lens[i] = (size_t)byte_lens[i];
            zelo_prepare_batch_locked((void *const *)ptrs, lens, (size_t)n_ptrs);
            for (int32_t i = 0; i < n_ptrs; i++) {
                for (int32_t j = i + 1; j < n_ptrs; j++) {
                    if (ptrs[j] == ptrs[i] && lens[j] > lens[i]) lens[i] = lens[j];
                }
            }
            NSMutableArray<id<MTLBuffer>> *wrapped = [NSMutableArray arrayWithCapacity:(NSUInteger)n_ptrs];
            for (int32_t i = 0; i < n_ptrs; i++) {
                [wrapped addObject:zelo_wrap_buffer_locked(ptrs[i], lens[i], 0)];
            }
            free(lens);
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            int64_t range[2] = { start, end };
            [g_active_enc setBytes:range length:sizeof(range) atIndex:0];
            [g_active_enc setBuffer:g_reduce_out_buf offset:0 atIndex:1];
            for (int32_t i = 0; i < n_ptrs; i++) {
                [g_active_enc setBuffer:wrapped[(NSUInteger)i] offset:0 atIndex:(NSUInteger)(2 + i)];
            }
        } else {
            zelo_ensure_encoder_locked();
            [g_active_enc setComputePipelineState:pso];
            int64_t range[2] = { start, end };
            [g_active_enc setBytes:range length:sizeof(range) atIndex:0];
            [g_active_enc setBuffer:g_reduce_out_buf offset:0 atIndex:1];
        }
        if (n_scalars > 0) {
            [g_active_enc setBytes:scalars
                            length:(NSUInteger)n_scalars * sizeof(uint64_t)
                           atIndex:(NSUInteger)(2 + n_ptrs)];
        }

        [g_active_enc dispatchThreadgroups:MTLSizeMake(GPU_REDUCE_GROUPS, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(GPU_THREADS_PER_GROUP, 1, 1)];
    }
    zelo_gpu_sync_locked();
}

double zelo_gpu_reduce_f64(
    const char *msl_src,
    const char *kernel_name,
    int64_t start,
    int64_t end,
    int32_t op,
    double init,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars
) {
    if (end <= start) return init;
    zelo_validate_gpu_loop_args("gpu_reduce_f64", 2, msl_src, kernel_name, ptrs, byte_lens, n_ptrs, scalars, n_scalars);
    (void)zelo_checked_span_nsu("gpu_reduce_f64", start, end);

    pthread_mutex_lock(&g_metal_mu);
    zelo_gpu_reduce_dispatch_locked(msl_src, kernel_name, start, end, ptrs, byte_lens, n_ptrs, scalars, n_scalars);
    const float *partials = (const float *)[g_reduce_out_buf contents];
    double acc = init;
    for (int i = 0; i < GPU_REDUCE_GROUPS; i++) {
        double v = (double)partials[i];
        if (op == 0) acc += v;
        else if (op == 1) acc *= v;
        else if (op == 2) acc = v < acc ? v : acc;
        else if (op == 3) acc = v > acc ? v : acc;
    }
    pthread_mutex_unlock(&g_metal_mu);
    return acc;
}

float zelo_gpu_reduce_f32(
    const char *msl_src,
    const char *kernel_name,
    int64_t start,
    int64_t end,
    int32_t op,
    float init,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars
) {
    return (float)zelo_gpu_reduce_f64(
        msl_src, kernel_name, start, end, op, (double)init, ptrs, byte_lens, n_ptrs, scalars, n_scalars
    );
}

int64_t zelo_gpu_reduce_i64(
    const char *msl_src,
    const char *kernel_name,
    int64_t start,
    int64_t end,
    int32_t op,
    int64_t init,
    void **ptrs,
    int64_t *byte_lens,
    int32_t n_ptrs,
    uint64_t *scalars,
    int32_t n_scalars
) {
    if (end <= start) return init;
    zelo_validate_gpu_loop_args("gpu_reduce_i64", 2, msl_src, kernel_name, ptrs, byte_lens, n_ptrs, scalars, n_scalars);
    (void)zelo_checked_span_nsu("gpu_reduce_i64", start, end);

    pthread_mutex_lock(&g_metal_mu);
    zelo_gpu_reduce_dispatch_locked(msl_src, kernel_name, start, end, ptrs, byte_lens, n_ptrs, scalars, n_scalars);
    const int64_t *partials = (const int64_t *)[g_reduce_out_buf contents];
    int64_t acc = init;
    for (int i = 0; i < GPU_REDUCE_GROUPS; i++) {
        int64_t v = partials[i];
        if (op == 0) acc = (int64_t)((uint64_t)acc + (uint64_t)v);
        else if (op == 1) acc = (int64_t)((uint64_t)acc * (uint64_t)v);
        else if (op == 2) acc = v < acc ? v : acc;
        else if (op == 3) acc = v > acc ? v : acc;
        else acc ^= v;
    }
    pthread_mutex_unlock(&g_metal_mu);
    return acc;
}
