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
#include <dlfcn.h>
#include <mach-o/loader.h>

#define MAX_PIPELINES 256
#define MAX_BUF_CACHE 256
#define GPU_REDUCE_GROUPS 256
#define GPU_THREADS_PER_GROUP 256
#define METAL_MAX_BUFFER_SLOTS 31
#define METAL_MAX_SETBYTES_LEN 4096

typedef struct {
    const char *name;
    const char *name_ptr;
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
    const void *buf_tag;
} HostRangeEntry;

static pthread_mutex_t g_metal_mu = PTHREAD_MUTEX_INITIALIZER;

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_aot_lib = nil;
static const uint8_t *g_aot_data = NULL;
static size_t g_aot_len = 0;
static id<MTLCommandBuffer> g_active_cb = nil;
static id<MTLComputeCommandEncoder> g_active_enc = nil;
static __unsafe_unretained id<MTLComputePipelineState> g_bound_pso = nil;
static __unsafe_unretained id<MTLBuffer> g_bound_bufs[METAL_MAX_BUFFER_SLOTS];

static PipelineEntry g_pipelines[MAX_PIPELINES];
static int g_num_pipelines = 0;
static int g_last_pso_idx = -1;

static BufCacheEntry g_buf_cache[MAX_BUF_CACHE];
static int g_num_buf_cache = 0;
static int g_last_buf_idx = -1;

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
static id<MTLBuffer> g_dequant_f16_buf = nil;
static size_t g_dequant_f16_cap = 0;

static const void *g_q8_1_src_ptr = NULL;

static inline void zelo_invalidate_q8_1_cache_locked(void) {
    g_q8_1_src_ptr = NULL;
}

static id<MTLBuffer> zelo_get_dequant_f16_buf_locked(size_t need_bytes) {
    if (need_bytes == 0) return nil;
    size_t aligned = (need_bytes + 0xFFFFFu) & ~((size_t)0xFFFFFu);
    if (!g_dequant_f16_buf || g_dequant_f16_cap < aligned) {
        if (g_dequant_f16_buf && g_inflight_bufs) {
            [g_inflight_bufs addObject:g_dequant_f16_buf];
        }
        g_dequant_f16_buf = [g_dev newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
        g_dequant_f16_cap = g_dequant_f16_buf ? aligned : 0;
    }
    return g_dequant_f16_buf;
}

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
    const void *btag = (__bridge const void *)buf;
    if (host_ptr && byte_len > 0) {
        size_t scan_start = g_num_inflight_ranges > 4 ? g_num_inflight_ranges - 4 : 0;
        for (size_t i = g_num_inflight_ranges; i > scan_start; ) {
            i--;
            if (g_inflight_ranges[i].host_ptr == host_ptr &&
                g_inflight_ranges[i].byte_len >= byte_len &&
                g_inflight_ranges[i].buf_tag == btag) {
                return;
            }
        }
        for (size_t i = 0; i < g_num_inflight_ranges; i++) {
            if (g_inflight_ranges[i].host_ptr == host_ptr) {
                if (g_inflight_ranges[i].byte_len >= byte_len && g_inflight_ranges[i].buf_tag == btag) {
                    return;
                }
                if (byte_len > g_inflight_ranges[i].byte_len) {
                    g_inflight_ranges[i].byte_len = byte_len;
                }
                if (g_inflight_ranges[i].buf_tag != btag) {
                    g_inflight_ranges[i].buf_tag = btag;
                    if (!g_inflight_bufs) g_inflight_bufs = [[NSMutableArray alloc] init];
                    if (buf) [g_inflight_bufs addObject:buf];
                }
                return;
            }
        }
    }
    if (!g_inflight_bufs) {
        g_inflight_bufs = [[NSMutableArray alloc] init];
    }
    if (buf) {
        [g_inflight_bufs addObject:buf];
    }
    if (!host_ptr || byte_len == 0) return;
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
    g_inflight_ranges[g_num_inflight_ranges].buf_tag = btag;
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
            int last_idx = g_num_buf_cache - 1;
            g_buf_cache[i].buf = nil;
            g_buf_cache[i] = g_buf_cache[last_idx];
            g_buf_cache[last_idx].ptr = NULL;
            g_buf_cache[last_idx].len = 0;
            g_buf_cache[last_idx].buf = nil;
            g_num_buf_cache--;
            if (g_last_buf_idx == i) g_last_buf_idx = -1;
            else if (g_last_buf_idx == last_idx) g_last_buf_idx = i;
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
static const char *ZELO_FUSED_MPP_GGUF_MSL;
static const char *ZELO_GGUF_MSL;
static const char *ZELO_FLASH_ATTN_MSL;
static const char *ZELO_UTIL_MSL;

/// Verifies (once per PSO creation on the cold path) whether `ptr` lies inside a hardware
/// write-protected Mach-O segment (`__TEXT,__cstring` / `__TEXT,__const`), enabling sound O(1)
/// `(name_ptr, msl_ptr)` pointer-identity lookup while rejecting mutable stack/heap/`__DATA` buffers.
static BOOL zelo_is_ro_image_ptr(const void *ptr) {
    if (!ptr) return NO;
    Dl_info info;
    if (!dladdr(ptr, &info) || !info.dli_fbase) return NO;
    const struct mach_header_64 *mh = (const struct mach_header_64 *)info.dli_fbase;
    if (mh->magic != MH_MAGIC_64) return NO;
    uintptr_t addr = (uintptr_t)ptr;
    const uint8_t *cmd_base = (const uint8_t *)(mh + 1);
    size_t max_cmds_bytes = (size_t)mh->sizeofcmds;
    size_t off = 0;
    intptr_t slide = 0;
    BOOL got_slide = NO;
    for (uint32_t i = 0; i < mh->ncmds; i++) {
        if (off + sizeof(struct load_command) > max_cmds_bytes) return NO;
        const struct load_command *lc = (const struct load_command *)(cmd_base + off);
        if (lc->cmdsize < sizeof(struct load_command) || off + lc->cmdsize > max_cmds_bytes) return NO;
        if (lc->cmd == LC_SEGMENT_64 && lc->cmdsize >= sizeof(struct segment_command_64)) {
            const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
            if (strncmp(seg->segname, "__TEXT", 16) == 0) {
                slide = (intptr_t)((uintptr_t)mh - (uintptr_t)seg->vmaddr);
                got_slide = YES;
                break;
            }
        }
        off += lc->cmdsize;
    }
    if (!got_slide) return NO;
    off = 0;
    for (uint32_t i = 0; i < mh->ncmds; i++) {
        if (off + sizeof(struct load_command) > max_cmds_bytes) return NO;
        const struct load_command *lc = (const struct load_command *)(cmd_base + off);
        if (lc->cmdsize < sizeof(struct load_command) || off + lc->cmdsize > max_cmds_bytes) return NO;
        if (lc->cmd == LC_SEGMENT_64 && lc->cmdsize >= sizeof(struct segment_command_64)) {
            const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
            uintptr_t seg_start = (uintptr_t)((intptr_t)seg->vmaddr + slide);
            if (seg->vmsize <= UINTPTR_MAX - seg_start) {
                uintptr_t seg_end = seg_start + (uintptr_t)seg->vmsize;
                if (addr >= seg_start && addr < seg_end) {
                    return ((seg->initprot & VM_PROT_WRITE) == 0 && (seg->maxprot & VM_PROT_WRITE) == 0) ? YES : NO;
                }
            }
        }
        off += lc->cmdsize;
    }
    return NO;
}

static id<MTLComputePipelineState> zelo_get_pipeline_ex(const char *msl_src, const char *kernel_name, BOOL use_metal4) {
    // 1. O(1) MRU + pointer-identity fast path for verified immutable Mach-O string literals (`(name_ptr, msl_ptr)`):
    //    bypasses multi-KB `zl_fnv1a` hashing AND `strcmp` completely on compiled Zelo kernels!
    if (g_last_pso_idx >= 0 && g_last_pso_idx < g_num_pipelines) {
        const PipelineEntry *last = &g_pipelines[g_last_pso_idx];
        if (last->msl_ptr != NULL && last->msl_ptr == msl_src && last->use_metal4 == use_metal4) {
            if ((last->name_ptr != NULL && last->name_ptr == kernel_name) ||
                strcmp(last->name, kernel_name) == 0) {
                return last->pso;
            }
        }
    }
    for (int i = 0; i < g_num_pipelines; i++) {
        const PipelineEntry *e = &g_pipelines[i];
        if (e->msl_ptr != NULL && e->msl_ptr == msl_src && e->use_metal4 == use_metal4) {
            if ((e->name_ptr != NULL && e->name_ptr == kernel_name) ||
                strcmp(e->name, kernel_name) == 0) {
                g_last_pso_idx = i;
                return e->pso;
            }
        }
    }

    // 2. Fallback content-hash lookup for cold PSOs or dynamic caller-owned string buffers
    uint64_t khash = zl_fnv1a(msl_src, kernel_name, use_metal4 ? "m4" : "m3");
    for (int i = 0; i < g_num_pipelines; i++) {
        if (g_pipelines[i].key_hash == khash &&
            g_pipelines[i].use_metal4 == use_metal4 &&
            strcmp(g_pipelines[i].name, kernel_name) == 0) {
            g_last_pso_idx = i;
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
            strncmp(kernel_name, "zl_fused_mpp_", 13) == 0 ||
            strncmp(kernel_name, "zl_gpu_red_", 11) == 0 ||
            strncmp(kernel_name, "zl_gpu_rowpar_", 14) == 0 ||
            strncmp(kernel_name, "zl_gemv_", 8) == 0 ||
            strncmp(kernel_name, "zl_flash_attn_", 14) == 0 ||
            strncmp(kernel_name, "zl_dequant_", 11) == 0 ||
            strncmp(kernel_name, "zl_rms_norm_", 12) == 0 ||
            strncmp(kernel_name, "zl_residual_rms_norm_", 21) == 0 ||
            strncmp(kernel_name, "zl_argmax_", 10) == 0) {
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
            BOOL ro_msl = (msl_src == ZELO_GEMM_MSL || msl_src == ZELO_MPP_GEMM_MSL || msl_src == ZELO_FUSED_MPP_GGUF_MSL || msl_src == ZELO_GGUF_MSL || msl_src == ZELO_FLASH_ATTN_MSL || msl_src == ZELO_UTIL_MSL) || zelo_is_ro_image_ptr(msl_src);
            BOOL ro_name = zelo_is_ro_image_ptr(kernel_name);
            g_pipelines[g_num_pipelines].name = strdup(kernel_name);
            g_pipelines[g_num_pipelines].name_ptr = ro_name ? kernel_name : NULL;
            g_pipelines[g_num_pipelines].msl_ptr = ro_msl ? msl_src : NULL;
            g_pipelines[g_num_pipelines].key_hash = khash;
            g_pipelines[g_num_pipelines].use_metal4 = use_metal4;
            g_pipelines[g_num_pipelines].pso = pso;
            g_last_pso_idx = g_num_pipelines;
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
    // Zero-`malloc_size` MRU + cache fast path: cache entries are guaranteed 16 KiB-aligned
    // and evicted on free before reallocation, so `entry.ptr == ptr && entry.len >= byte_len` is exact.
    if (g_last_buf_idx >= 0 && g_last_buf_idx < g_num_buf_cache) {
        const BufCacheEntry *last = &g_buf_cache[g_last_buf_idx];
        if (last->buf && last->ptr == ptr && last->len >= byte_len) {
            id<MTLBuffer> cached = last->buf;
            zelo_track_inflight_locked(ptr, last->len, cached);
            return cached;
        }
    }
    for (int i = 0; i < g_num_buf_cache; i++) {
        if (g_buf_cache[i].buf && g_buf_cache[i].ptr == ptr && g_buf_cache[i].len >= byte_len) {
            g_last_buf_idx = i;
            id<MTLBuffer> cached = g_buf_cache[i].buf;
            zelo_track_inflight_locked(ptr, g_buf_cache[i].len, cached);
            return cached;
        }
    }
    size_t aligned_len = 0;
    if (zelo_can_nocopy_wrap(ptr, byte_len, &aligned_len)) {
        int existing_idx = -1;
        for (int i = 0; i < g_num_buf_cache; i++) {
            if (g_buf_cache[i].ptr == ptr) {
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
                g_last_buf_idx = existing_idx;
            } else if (g_num_buf_cache < MAX_BUF_CACHE) {
                g_buf_cache[g_num_buf_cache].ptr = ptr;
                g_buf_cache[g_num_buf_cache].len = aligned_len;
                g_buf_cache[g_num_buf_cache].buf = buf;
                g_last_buf_idx = g_num_buf_cache;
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

static inline void zelo_reset_encoder_cache_locked(void) {
    g_bound_pso = nil;
    memset((void *)g_bound_bufs, 0, sizeof(g_bound_bufs));
    zelo_invalidate_q8_1_cache_locked();
}

static inline void zelo_enc_set_pso_locked(id<MTLComputePipelineState> pso) {
    if (g_bound_pso != pso) {
        [g_active_enc setComputePipelineState:pso];
        g_bound_pso = pso;
    }
}

static inline void zelo_enc_set_buf_locked(id<MTLBuffer> buf, NSUInteger idx) {
    if (idx < METAL_MAX_BUFFER_SLOTS && g_bound_bufs[idx] == buf) return;
    [g_active_enc setBuffer:buf offset:0 atIndex:idx];
    if (idx < METAL_MAX_BUFFER_SLOTS) g_bound_bufs[idx] = buf;
}

static inline void zelo_enc_set_bytes_locked(const void *bytes, NSUInteger len, NSUInteger idx) {
    if (idx < METAL_MAX_BUFFER_SLOTS) g_bound_bufs[idx] = nil;
    [g_active_enc setBytes:bytes length:len atIndex:idx];
}

static void zelo_ensure_encoder_locked(void) {
    if (!g_active_cb) {
        @autoreleasepool {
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
            zelo_reset_encoder_cache_locked();
        }
    }
}

static void zelo_gpu_sync_locked(void) {
    if (!g_active_cb && g_num_staged == 0 && g_num_inflight_ranges == 0) return;
    @autoreleasepool {
        zelo_reset_encoder_cache_locked();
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
    zelo_invalidate_q8_1_cache_locked();
    id<MTLComputePipelineState> pso = zelo_get_pipeline(msl_src, kernel_name);

    @autoreleasepool {
        if (n_ptrs > 0) {
            size_t lens[METAL_MAX_BUFFER_SLOTS];
            int wflags[METAL_MAX_BUFFER_SLOTS];
            __unsafe_unretained id<MTLBuffer> wrapped[METAL_MAX_BUFFER_SLOTS];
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
            for (int32_t i = 0; i < n_ptrs; i++) {
                wrapped[i] = zelo_wrap_buffer_locked(ptrs[i], lens[i], wflags[i]);
            }
            zelo_ensure_encoder_locked();
            zelo_invalidate_q8_1_cache_locked();
            zelo_enc_set_pso_locked(pso);
            int64_t range[2] = { start, end };
            zelo_enc_set_bytes_locked(range, sizeof(range), 0);
            for (int32_t i = 0; i < n_ptrs; i++) {
                zelo_enc_set_buf_locked(wrapped[i], (NSUInteger)(1 + i));
            }
        } else {
            zelo_ensure_encoder_locked();
            zelo_invalidate_q8_1_cache_locked();
            zelo_enc_set_pso_locked(pso);
            int64_t range[2] = { start, end };
            zelo_enc_set_bytes_locked(range, sizeof(range), 0);
        }
        if (n_scalars > 0) {
            zelo_enc_set_bytes_locked(scalars,
                                      (NSUInteger)n_scalars * sizeof(uint64_t),
                                      (NSUInteger)(1 + n_ptrs));
        }

        if (strncmp(kernel_name, "zl_gpu_rowpar_", 14) == 0) {
            [g_active_enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(GPU_THREADS_PER_GROUP, 1, 1)];
        } else {
            NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;
            if (tg > GPU_THREADS_PER_GROUP) tg = GPU_THREADS_PER_GROUP;
            if (tg > count) tg = count;
            [g_active_enc dispatchThreads:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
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
    zelo_invalidate_q8_1_cache_locked();
    id<MTLComputePipelineState> pso = zelo_get_pipeline(msl_src, kernel_name);

    @autoreleasepool {
        if (n_ptrs > 0) {
            size_t lens[METAL_MAX_BUFFER_SLOTS];
            int wflags[METAL_MAX_BUFFER_SLOTS];
            __unsafe_unretained id<MTLBuffer> wrapped[METAL_MAX_BUFFER_SLOTS];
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
            for (int32_t i = 0; i < n_ptrs; i++) {
                wrapped[i] = zelo_wrap_buffer_locked(ptrs[i], lens[i], wflags[i]);
            }
            zelo_ensure_encoder_locked();
            zelo_invalidate_q8_1_cache_locked();
            zelo_enc_set_pso_locked(pso);
            int64_t bounds[4] = { r0, r1, c0, c1 };
            zelo_enc_set_bytes_locked(bounds, sizeof(bounds), 0);
            for (int32_t i = 0; i < n_ptrs; i++) {
                zelo_enc_set_buf_locked(wrapped[i], (NSUInteger)(1 + i));
            }
        } else {
            zelo_ensure_encoder_locked();
            zelo_invalidate_q8_1_cache_locked();
            zelo_enc_set_pso_locked(pso);
            int64_t bounds[4] = { r0, r1, c0, c1 };
            zelo_enc_set_bytes_locked(bounds, sizeof(bounds), 0);
        }
        if (n_scalars > 0) {
            zelo_enc_set_bytes_locked(scalars,
                                      (NSUInteger)n_scalars * sizeof(uint64_t),
                                      (NSUInteger)(1 + n_ptrs));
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
    "kernel void zl_simdgroup_gemm_q8_32(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const char *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    // Hardware simdgroup_float8x8 Q8_0 Prefill GEMM: cooperative 32x32 on-chip SRAM dequantization!\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint row_base = tgid.y * 32u;\n"
    "    uint col_base = tgid.x * 32u;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint sg_r = (sg_id >> 1) * 16u;\n"
    "    uint sg_c = (sg_id & 1u) * 16u;\n"
    "    threadgroup float As[32][36];\n"
    "    threadgroup float Bs[32][36];\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;\n"
    "    uint lr0 = tid >> 3;\n"
    "    uint lc  = (tid & 7u) << 2;\n"
    "    uint lr1 = lr0 + 16u;\n"
    "    for (uint kt = 0u; kt < K; kt += 32u) {\n"
    "        if (row_base + lr0 < M) {\n"
    "            device const half *ap = A + a_off + (row_base + lr0) * K + kt + lc;\n"
    "            *(threadgroup float4 *)(&As[lr0][lc]) = float4((float)ap[0], (float)ap[1], (float)ap[2], (float)ap[3]);\n"
    "        } else {\n"
    "            *(threadgroup float4 *)(&As[lr0][lc]) = float4(0.0f);\n"
    "        }\n"
    "        if (row_base + lr1 < M) {\n"
    "            device const half *ap = A + a_off + (row_base + lr1) * K + kt + lc;\n"
    "            *(threadgroup float4 *)(&As[lr1][lc]) = float4((float)ap[0], (float)ap[1], (float)ap[2], (float)ap[3]);\n"
    "        } else {\n"
    "            *(threadgroup float4 *)(&As[lr1][lc]) = float4(0.0f);\n"
    "        }\n"
    "        float sc0 = (float)S[s_off + (kt + lr0) * blocks_per_row + tgid.x];\n"
    "        float sc1 = (float)S[s_off + (kt + lr1) * blocks_per_row + tgid.x];\n"
    "        char4 qv0 = *(device const char4 *)(Q + q_off + (kt + lr0) * N + col_base + lc);\n"
    "        char4 qv1 = *(device const char4 *)(Q + q_off + (kt + lr1) * N + col_base + lc);\n"
    "        *(threadgroup float4 *)(&Bs[lr0][lc]) = float4(qv0) * sc0;\n"
    "        *(threadgroup float4 *)(&Bs[lr1][lc]) = float4(qv1) * sc1;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36);\n"
    "            simdgroup_load(a1, &As[sg_r + 8u][kk], 36);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (row_base + 32u <= M) {\n"
    "        simdgroup_store(c00, C + c_off + (row_base + sg_r) * N + (col_base + sg_c), N);\n"
    "        simdgroup_store(c01, C + c_off + (row_base + sg_r) * N + (col_base + sg_c + 8u), N);\n"
    "        simdgroup_store(c10, C + c_off + (row_base + sg_r + 8u) * N + (col_base + sg_c), N);\n"
    "        simdgroup_store(c11, C + c_off + (row_base + sg_r + 8u) * N + (col_base + sg_c + 8u), N);\n"
    "    } else {\n"
    "        simdgroup_store(c00, &As[sg_r][sg_c], 36);\n"
    "        simdgroup_store(c01, &As[sg_r][sg_c + 8u], 36);\n"
    "        simdgroup_store(c10, &As[sg_r + 8u][sg_c], 36);\n"
    "        simdgroup_store(c11, &As[sg_r + 8u][sg_c + 8u], 36);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (row_base + lr0 < M) *(device float4 *)(C + c_off + (row_base + lr0) * N + col_base + lc) = *(threadgroup float4 *)(&As[lr0][lc]);\n"
    "        if (row_base + lr1 < M) *(device float4 *)(C + c_off + (row_base + lr1) * N + col_base + lc) = *(threadgroup float4 *)(&As[lr1][lc]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_simdgroup_gemm_q4_32(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const uchar *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    // Hardware simdgroup_float8x8 Q4_0 Prefill GEMM: 1 uchar4 load/thread cooperative SRAM dequantization!\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint row_base = tgid.y * 32u;\n"
    "    uint col_base = tgid.x * 32u;\n"
    "    uint half_N = N >> 1;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint sg_r = (sg_id >> 1) * 16u;\n"
    "    uint sg_c = (sg_id & 1u) * 16u;\n"
    "    threadgroup float As[32][36];\n"
    "    threadgroup float Bs[32][36];\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;\n"
    "    uint lr0 = tid >> 3;\n"
    "    uint lc  = (tid & 7u) << 2;\n"
    "    uint lr1 = lr0 + 16u;\n"
    "    uint qr  = tid >> 2;\n"
    "    uint qc4 = tid & 3u;\n"
    "    uint qc8 = qc4 << 3;\n"
    "    for (uint kt = 0u; kt < K; kt += 32u) {\n"
    "        if (row_base + lr0 < M) {\n"
    "            device const half *ap = A + a_off + (row_base + lr0) * K + kt + lc;\n"
    "            *(threadgroup float4 *)(&As[lr0][lc]) = float4((float)ap[0], (float)ap[1], (float)ap[2], (float)ap[3]);\n"
    "        } else {\n"
    "            *(threadgroup float4 *)(&As[lr0][lc]) = float4(0.0f);\n"
    "        }\n"
    "        if (row_base + lr1 < M) {\n"
    "            device const half *ap = A + a_off + (row_base + lr1) * K + kt + lc;\n"
    "            *(threadgroup float4 *)(&As[lr1][lc]) = float4((float)ap[0], (float)ap[1], (float)ap[2], (float)ap[3]);\n"
    "        } else {\n"
    "            *(threadgroup float4 *)(&As[lr1][lc]) = float4(0.0f);\n"
    "        }\n"
    "        float sc = (float)S[s_off + (kt + qr) * blocks_per_row + tgid.x];\n"
    "        uchar4 qv = *(device const uchar4 *)(Q + q_off + (kt + qr) * half_N + (col_base >> 1) + (qc4 << 2));\n"
    "        *(threadgroup float4 *)(&Bs[qr][qc8])      = (float4(qv.x & 0x0Fu, qv.x >> 4, qv.y & 0x0Fu, qv.y >> 4) - 8.0f) * sc;\n"
    "        *(threadgroup float4 *)(&Bs[qr][qc8 + 4u]) = (float4(qv.z & 0x0Fu, qv.z >> 4, qv.w & 0x0Fu, qv.w >> 4) - 8.0f) * sc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        #pragma unroll\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36);\n"
    "            simdgroup_load(a1, &As[sg_r + 8u][kk], 36);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (row_base + 32u <= M) {\n"
    "        simdgroup_store(c00, C + c_off + (row_base + sg_r) * N + (col_base + sg_c), N);\n"
    "        simdgroup_store(c01, C + c_off + (row_base + sg_r) * N + (col_base + sg_c + 8u), N);\n"
    "        simdgroup_store(c10, C + c_off + (row_base + sg_r + 8u) * N + (col_base + sg_c), N);\n"
    "        simdgroup_store(c11, C + c_off + (row_base + sg_r + 8u) * N + (col_base + sg_c + 8u), N);\n"
    "    } else {\n"
    "        simdgroup_store(c00, &As[sg_r][sg_c], 36);\n"
    "        simdgroup_store(c01, &As[sg_r][sg_c + 8u], 36);\n"
    "        simdgroup_store(c10, &As[sg_r + 8u][sg_c], 36);\n"
    "        simdgroup_store(c11, &As[sg_r + 8u][sg_c + 8u], 36);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (row_base + lr0 < M) *(device float4 *)(C + c_off + (row_base + lr0) * N + col_base + lc) = *(threadgroup float4 *)(&As[lr0][lc]);\n"
    "        if (row_base + lr1 < M) *(device float4 *)(C + c_off + (row_base + lr1) * N + col_base + lc) = *(threadgroup float4 *)(&As[lr1][lc]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_f16_sk32(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const half *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // High-occupancy Split-K=32 GEMV for narrow/medium N <= 4096 (8 warps/32-col block -> 16x warp latency hiding!)\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], b_off = d[5];\n"
    "    uint col_lane = lane & 7u;\n"
    "    uint k_sub = lane >> 3;\n"
    "    uint k_idx = sg_id * 4u + k_sub;\n"
    "    uint col = tgid * 32u + col_lane * 4u;\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (col + 3u < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const half *b = B + b_off + col;\n"
    "        uint k = k_idx;\n"
    "        for (; k + 96u < K; k += 128u) {\n"
    "            acc = fma(float4(*(device const half4 *)(b + k * N)),         (float)a[k],        acc);\n"
    "            acc = fma(float4(*(device const half4 *)(b + (k + 32u) * N)), (float)a[k + 32u],  acc);\n"
    "            acc = fma(float4(*(device const half4 *)(b + (k + 64u) * N)), (float)a[k + 64u],  acc);\n"
    "            acc = fma(float4(*(device const half4 *)(b + (k + 96u) * N)), (float)a[k + 96u],  acc);\n"
    "        }\n"
    "        for (; k < K; k += 32u) {\n"
    "            acc = fma(float4(*(device const half4 *)(b + k * N)), (float)a[k], acc);\n"
    "        }\n"
    "    }\n"
    "    acc += simd_shuffle_down(acc, 16);\n"
    "    acc += simd_shuffle_down(acc, 8);\n"
    "    threadgroup float4 sh[8][8];\n"
    "    if (k_sub == 0u) sh[sg_id][col_lane] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u && k_sub == 0u && col + 3u < N) {\n"
    "        *(device float4 *)(C + c_off + col) = (sh[0][col_lane] + sh[1][col_lane])\n"
    "                                            + (sh[2][col_lane] + sh[3][col_lane])\n"
    "                                            + (sh[4][col_lane] + sh[5][col_lane])\n"
    "                                            + (sh[6][col_lane] + sh[7][col_lane]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q8_sk32(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const char *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint col_lane = lane & 7u;\n"
    "    uint k_sub = lane >> 3;\n"
    "    uint k_idx = sg_id * 4u + k_sub;\n"
    "    uint col = tgid * 32u + col_lane * 4u;\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (col + 3u < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const char *q = Q + q_off + col;\n"
    "        device const half *s = S + s_off + tgid;\n"
    "        uint k = k_idx;\n"
    "        for (; k + 96u < K; k += 128u) {\n"
    "            float av0 = (float)a[k]        * (float)s[k * blocks_per_row];\n"
    "            float av1 = (float)a[k + 32u]  * (float)s[(k + 32u) * blocks_per_row];\n"
    "            float av2 = (float)a[k + 64u]  * (float)s[(k + 64u) * blocks_per_row];\n"
    "            float av3 = (float)a[k + 96u]  * (float)s[(k + 96u) * blocks_per_row];\n"
    "            acc = fma(float4(*(device const char4 *)(q + k * N)),         av0, acc);\n"
    "            acc = fma(float4(*(device const char4 *)(q + (k + 32u) * N)), av1, acc);\n"
    "            acc = fma(float4(*(device const char4 *)(q + (k + 64u) * N)), av2, acc);\n"
    "            acc = fma(float4(*(device const char4 *)(q + (k + 96u) * N)), av3, acc);\n"
    "        }\n"
    "        for (; k < K; k += 32u) {\n"
    "            float av_s = (float)a[k] * (float)s[k * blocks_per_row];\n"
    "            acc = fma(float4(*(device const char4 *)(q + k * N)), av_s, acc);\n"
    "        }\n"
    "    }\n"
    "    acc += simd_shuffle_down(acc, 16);\n"
    "    acc += simd_shuffle_down(acc, 8);\n"
    "    threadgroup float4 sh[8][8];\n"
    "    if (k_sub == 0u) sh[sg_id][col_lane] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u && k_sub == 0u && col + 3u < N) {\n"
    "        *(device float4 *)(C + c_off + col) = (sh[0][col_lane] + sh[1][col_lane])\n"
    "                                            + (sh[2][col_lane] + sh[3][col_lane])\n"
    "                                            + (sh[4][col_lane] + sh[5][col_lane])\n"
    "                                            + (sh[6][col_lane] + sh[7][col_lane]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q4_sk32(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const uchar *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 64 cols/TG (8 lanes x uchar4 = 32B burst), Split-K=32 across 8 simdgroups!\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint half_N = N >> 1;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint col_lane = lane & 7u;\n"
    "    uint k_sub = lane >> 3;\n"
    "    uint k_idx = sg_id * 4u + k_sub;\n"
    "    uint col8 = tgid * 64u + col_lane * 8u;\n"
    "    uint blk = col8 >> 5;\n"
    "    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);\n"
    "    if (col8 + 7u < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const uchar *q = Q + q_off + (col8 >> 1);\n"
    "        device const half *s = S + s_off + blk;\n"
    "        uint k = k_idx;\n"
    "        for (; k + 96u < K; k += 128u) {\n"
    "            float av0 = (float)a[k]        * (float)s[k * blocks_per_row];\n"
    "            float av1 = (float)a[k + 32u]  * (float)s[(k + 32u) * blocks_per_row];\n"
    "            float av2 = (float)a[k + 64u]  * (float)s[(k + 64u) * blocks_per_row];\n"
    "            float av3 = (float)a[k + 96u]  * (float)s[(k + 96u) * blocks_per_row];\n"
    "            uchar4 q0 = *(device const uchar4 *)(q + k * half_N);\n"
    "            uchar4 q1 = *(device const uchar4 *)(q + (k + 32u) * half_N);\n"
    "            uchar4 q2 = *(device const uchar4 *)(q + (k + 64u) * half_N);\n"
    "            uchar4 q3 = *(device const uchar4 *)(q + (k + 96u) * half_N);\n"
    "            acc0 = fma(float4(q0.x & 0x0Fu, q0.x >> 4, q0.y & 0x0Fu, q0.y >> 4) - 8.0f, av0, acc0);\n"
    "            acc1 = fma(float4(q0.z & 0x0Fu, q0.z >> 4, q0.w & 0x0Fu, q0.w >> 4) - 8.0f, av0, acc1);\n"
    "            acc0 = fma(float4(q1.x & 0x0Fu, q1.x >> 4, q1.y & 0x0Fu, q1.y >> 4) - 8.0f, av1, acc0);\n"
    "            acc1 = fma(float4(q1.z & 0x0Fu, q1.z >> 4, q1.w & 0x0Fu, q1.w >> 4) - 8.0f, av1, acc1);\n"
    "            acc0 = fma(float4(q2.x & 0x0Fu, q2.x >> 4, q2.y & 0x0Fu, q2.y >> 4) - 8.0f, av2, acc0);\n"
    "            acc1 = fma(float4(q2.z & 0x0Fu, q2.z >> 4, q2.w & 0x0Fu, q2.w >> 4) - 8.0f, av2, acc1);\n"
    "            acc0 = fma(float4(q3.x & 0x0Fu, q3.x >> 4, q3.y & 0x0Fu, q3.y >> 4) - 8.0f, av3, acc0);\n"
    "            acc1 = fma(float4(q3.z & 0x0Fu, q3.z >> 4, q3.w & 0x0Fu, q3.w >> 4) - 8.0f, av3, acc1);\n"
    "        }\n"
    "        for (; k < K; k += 32u) {\n"
    "            float av_s = (float)a[k] * (float)s[k * blocks_per_row];\n"
    "            uchar4 qv = *(device const uchar4 *)(q + k * half_N);\n"
    "            acc0 = fma(float4(qv.x & 0x0Fu, qv.x >> 4, qv.y & 0x0Fu, qv.y >> 4) - 8.0f, av_s, acc0);\n"
    "            acc1 = fma(float4(qv.z & 0x0Fu, qv.z >> 4, qv.w & 0x0Fu, qv.w >> 4) - 8.0f, av_s, acc1);\n"
    "        }\n"
    "    }\n"
    "    acc0 += simd_shuffle_down(acc0, 16); acc1 += simd_shuffle_down(acc1, 16);\n"
    "    acc0 += simd_shuffle_down(acc0, 8);  acc1 += simd_shuffle_down(acc1, 8);\n"
    "    threadgroup float4 sh0[8][8];\n"
    "    threadgroup float4 sh1[8][8];\n"
    "    if (k_sub == 0u) { sh0[sg_id][col_lane] = acc0; sh1[sg_id][col_lane] = acc1; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u && k_sub == 0u && col8 + 7u < N) {\n"
    "        *(device float4 *)(C + c_off + col8)      = (sh0[0][col_lane] + sh0[1][col_lane])\n"
    "                                                  + (sh0[2][col_lane] + sh0[3][col_lane])\n"
    "                                                  + (sh0[4][col_lane] + sh0[5][col_lane])\n"
    "                                                  + (sh0[6][col_lane] + sh0[7][col_lane]);\n"
    "        *(device float4 *)(C + c_off + col8 + 4u) = (sh1[0][col_lane] + sh1[1][col_lane])\n"
    "                                                  + (sh1[2][col_lane] + sh1[3][col_lane])\n"
    "                                                  + (sh1[4][col_lane] + sh1[5][col_lane])\n"
    "                                                  + (sh1[6][col_lane] + sh1[7][col_lane]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_f16_vec4(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const half *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 256-thread SRAM-cached wide GEMV: 8 simdgroups/TG (256 cols/TG), Split-K=4 in-register simd_shuffle_down!\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], b_off = d[5];\n"
    "    threadgroup float a_sh[2048];\n"
    "    bool use_ash = (K <= 2048u);\n"
    "    if (use_ash) {\n"
    "        device const half *ag = A + a_off;\n"
    "        for (uint i = tid; i < K; i += 256u) a_sh[i] = (float)ag[i];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint col_lane = lane & 7u;\n"
    "    uint k_lane = lane >> 3;\n"
    "    uint col = (tgid * 8u + sg_id) * 32u + col_lane * 4u;\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (col + 3u < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const half *b = B + b_off + col;\n"
    "        uint k = k_lane;\n"
    "        for (; k + 12u < K; k += 16u) {\n"
    "            float av0 = use_ash ? a_sh[k]       : (float)a[k];\n"
    "            float av1 = use_ash ? a_sh[k + 4u]  : (float)a[k + 4u];\n"
    "            float av2 = use_ash ? a_sh[k + 8u]  : (float)a[k + 8u];\n"
    "            float av3 = use_ash ? a_sh[k + 12u] : (float)a[k + 12u];\n"
    "            acc = fma(float4(*(device const half4 *)(b + k * N)),         av0, acc);\n"
    "            acc = fma(float4(*(device const half4 *)(b + (k + 4u) * N)),  av1, acc);\n"
    "            acc = fma(float4(*(device const half4 *)(b + (k + 8u) * N)),  av2, acc);\n"
    "            acc = fma(float4(*(device const half4 *)(b + (k + 12u) * N)), av3, acc);\n"
    "        }\n"
    "        for (; k < K; k += 4u) {\n"
    "            float av_s = use_ash ? a_sh[k] : (float)a[k];\n"
    "            acc = fma(float4(*(device const half4 *)(b + k * N)), av_s, acc);\n"
    "        }\n"
    "    }\n"
    "    acc += simd_shuffle_down(acc, 16);\n"
    "    acc += simd_shuffle_down(acc, 8);\n"
    "    if (k_lane == 0u && col + 3u < N) {\n"
    "        *(device float4 *)(C + c_off + col) = acc;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q8_vec4(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const char *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 256-thread SRAM-cached wide Q8_0 GEMV: 8 simdgroups/TG (256 cols/TG), Split-K=4 in-register simd_shuffle_down!\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    threadgroup float a_sh[2048];\n"
    "    bool use_ash = (K <= 2048u);\n"
    "    if (use_ash) {\n"
    "        device const half *ag = A + a_off;\n"
    "        for (uint i = tid; i < K; i += 256u) a_sh[i] = (float)ag[i];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint blk = tgid * 8u + sg_id;\n"
    "    uint col_lane = lane & 7u;\n"
    "    uint k_lane = lane >> 3;\n"
    "    uint col = blk * 32u + col_lane * 4u;\n"
    "    float4 acc = float4(0.0f);\n"
    "    if (col + 3u < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const char *q = Q + q_off + col;\n"
    "        device const half *s = S + s_off + blk;\n"
    "        uint k = k_lane;\n"
    "        for (; k + 12u < K; k += 16u) {\n"
    "            float av0 = (use_ash ? a_sh[k]       : (float)a[k])       * (float)s[k * blocks_per_row];\n"
    "            float av1 = (use_ash ? a_sh[k + 4u]  : (float)a[k + 4u])  * (float)s[(k + 4u) * blocks_per_row];\n"
    "            float av2 = (use_ash ? a_sh[k + 8u]  : (float)a[k + 8u])  * (float)s[(k + 8u) * blocks_per_row];\n"
    "            float av3 = (use_ash ? a_sh[k + 12u] : (float)a[k + 12u]) * (float)s[(k + 12u) * blocks_per_row];\n"
    "            acc = fma(float4(*(device const char4 *)(q + k * N)),        av0, acc);\n"
    "            acc = fma(float4(*(device const char4 *)(q + (k + 4u) * N)), av1, acc);\n"
    "            acc = fma(float4(*(device const char4 *)(q + (k + 8u) * N)), av2, acc);\n"
    "            acc = fma(float4(*(device const char4 *)(q + (k + 12u) * N)),av3, acc);\n"
    "        }\n"
    "        for (; k < K; k += 4u) {\n"
    "            float av_s = (use_ash ? a_sh[k] : (float)a[k]) * (float)s[k * blocks_per_row];\n"
    "            acc = fma(float4(*(device const char4 *)(q + k * N)), av_s, acc);\n"
    "        }\n"
    "    }\n"
    "    acc += simd_shuffle_down(acc, 16);\n"
    "    acc += simd_shuffle_down(acc, 8);\n"
    "    if (k_lane == 0u && col + 3u < N) {\n"
    "        *(device float4 *)(C + c_off + col) = acc;\n"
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
    "    // 4-row register-tiled Q8_0 GEMM (amortizes weight & scale DRAM reads 4x across M during prefill!)\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint m0 = gid.y * 4u;\n"
    "    uint col = gid.x * 4u;\n"
    "    if (m0 >= M || col + 3u >= N) return;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint blk = col >> 5;\n"
    "    device const half *a0 = A + a_off + m0 * K;\n"
    "    device const half *a1 = (m0 + 1u < M) ? (a0 + K) : a0;\n"
    "    device const half *a2 = (m0 + 2u < M) ? (a0 + 2u * K) : a0;\n"
    "    device const half *a3 = (m0 + 3u < M) ? (a0 + 3u * K) : a0;\n"
    "    device const char *q = Q + q_off + col;\n"
    "    device const half *s = S + s_off + blk;\n"
    "    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);\n"
    "    for (uint k = 0; k < K; k++) {\n"
    "        float sc = (float)s[k * blocks_per_row];\n"
    "        float4 qf = float4(*(device const char4 *)(q + k * N));\n"
    "        acc0 = fma(qf, (float)a0[k] * sc, acc0);\n"
    "        acc1 = fma(qf, (float)a1[k] * sc, acc1);\n"
    "        acc2 = fma(qf, (float)a2[k] * sc, acc2);\n"
    "        acc3 = fma(qf, (float)a3[k] * sc, acc3);\n"
    "    }\n"
    "    *(device float4 *)(C + c_off + m0 * N + col) = acc0;\n"
    "    if (m0 + 1u < M) *(device float4 *)(C + c_off + (m0 + 1u) * N + col) = acc1;\n"
    "    if (m0 + 2u < M) *(device float4 *)(C + c_off + (m0 + 2u) * N + col) = acc2;\n"
    "    if (m0 + 3u < M) *(device float4 *)(C + c_off + (m0 + 3u) * N + col) = acc3;\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q4_vec8(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const uchar *Q [[buffer(1)]],\n"
    "    device const half *S [[buffer(2)]],\n"
    "    device float *C [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 256-thread SRAM-cached wide Q4_0 GEMV: 8 simdgroups/TG (512 cols/TG), Split-K=4 4x-unrolled!\n"
    "    uint N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    threadgroup float a_sh[2048];\n"
    "    bool use_ash = (K <= 2048u);\n"
    "    if (use_ash) {\n"
    "        device const half *ag = A + a_off;\n"
    "        for (uint i = tid; i < K; i += 256u) a_sh[i] = (float)ag[i];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint half_N = N >> 1;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint col_lane = lane & 7u;\n"
    "    uint k_lane = lane >> 3;\n"
    "    uint col8 = (tgid * 8u + sg_id) * 64u + col_lane * 8u;\n"
    "    uint blk = col8 >> 5;\n"
    "    float4 acc0 = float4(0.0f);\n"
    "    float4 acc1 = float4(0.0f);\n"
    "    if (col8 + 7u < N) {\n"
    "        device const half *a = A + a_off;\n"
    "        device const uchar *q = Q + q_off + (col8 >> 1);\n"
    "        device const half *s = S + s_off + blk;\n"
    "        uint k = k_lane;\n"
    "        for (; k + 12u < K; k += 16u) {\n"
    "            float av0 = (use_ash ? a_sh[k]       : (float)a[k])       * (float)s[k * blocks_per_row];\n"
    "            float av1 = (use_ash ? a_sh[k + 4u]  : (float)a[k + 4u])  * (float)s[(k + 4u) * blocks_per_row];\n"
    "            float av2 = (use_ash ? a_sh[k + 8u]  : (float)a[k + 8u])  * (float)s[(k + 8u) * blocks_per_row];\n"
    "            float av3 = (use_ash ? a_sh[k + 12u] : (float)a[k + 12u]) * (float)s[(k + 12u) * blocks_per_row];\n"
    "            uchar4 q0 = *(device const uchar4 *)(q + k * half_N);\n"
    "            uchar4 q1 = *(device const uchar4 *)(q + (k + 4u) * half_N);\n"
    "            uchar4 q2 = *(device const uchar4 *)(q + (k + 8u) * half_N);\n"
    "            uchar4 q3 = *(device const uchar4 *)(q + (k + 12u) * half_N);\n"
    "            acc0 = fma(float4(q0.x & 0x0Fu, q0.x >> 4, q0.y & 0x0Fu, q0.y >> 4) - 8.0f, av0, acc0);\n"
    "            acc1 = fma(float4(q0.z & 0x0Fu, q0.z >> 4, q0.w & 0x0Fu, q0.w >> 4) - 8.0f, av0, acc1);\n"
    "            acc0 = fma(float4(q1.x & 0x0Fu, q1.x >> 4, q1.y & 0x0Fu, q1.y >> 4) - 8.0f, av1, acc0);\n"
    "            acc1 = fma(float4(q1.z & 0x0Fu, q1.z >> 4, q1.w & 0x0Fu, q1.w >> 4) - 8.0f, av1, acc1);\n"
    "            acc0 = fma(float4(q2.x & 0x0Fu, q2.x >> 4, q2.y & 0x0Fu, q2.y >> 4) - 8.0f, av2, acc0);\n"
    "            acc1 = fma(float4(q2.z & 0x0Fu, q2.z >> 4, q2.w & 0x0Fu, q2.w >> 4) - 8.0f, av2, acc1);\n"
    "            acc0 = fma(float4(q3.x & 0x0Fu, q3.x >> 4, q3.y & 0x0Fu, q3.y >> 4) - 8.0f, av3, acc0);\n"
    "            acc1 = fma(float4(q3.z & 0x0Fu, q3.z >> 4, q3.w & 0x0Fu, q3.w >> 4) - 8.0f, av3, acc1);\n"
    "        }\n"
    "        for (; k < K; k += 4u) {\n"
    "            float av_s = (use_ash ? a_sh[k] : (float)a[k]) * (float)s[k * blocks_per_row];\n"
    "            uchar4 qv = *(device const uchar4 *)(q + k * half_N);\n"
    "            acc0 = fma(float4(qv.x & 0x0Fu, qv.x >> 4, qv.y & 0x0Fu, qv.y >> 4) - 8.0f, av_s, acc0);\n"
    "            acc1 = fma(float4(qv.z & 0x0Fu, qv.z >> 4, qv.w & 0x0Fu, qv.w >> 4) - 8.0f, av_s, acc1);\n"
    "        }\n"
    "    }\n"
    "    acc0 += simd_shuffle_down(acc0, 16); acc1 += simd_shuffle_down(acc1, 16);\n"
    "    acc0 += simd_shuffle_down(acc0, 8);  acc1 += simd_shuffle_down(acc1, 8);\n"
    "    if (k_lane == 0u && col8 + 7u < N) {\n"
    "        *(device float4 *)(C + c_off + col8)      = acc0;\n"
    "        *(device float4 *)(C + c_off + col8 + 4u) = acc1;\n"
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
    "    // 4-row register-tiled Q4_0 GEMM (amortizes weight & nibble unpack 4x across M during prefill!)\n"
    "    uint M = d[0], N = d[1], K = d[2], c_off = d[3], a_off = d[4], q_off = d[5], s_off = d[6];\n"
    "    uint m0 = gid.y * 4u;\n"
    "    uint col8 = gid.x * 8u;\n"
    "    if (m0 >= M || col8 + 7u >= N) return;\n"
    "    uint half_N = N >> 1;\n"
    "    uint blocks_per_row = N >> 5;\n"
    "    uint blk = col8 >> 5;\n"
    "    device const half *a0 = A + a_off + m0 * K;\n"
    "    device const half *a1 = (m0 + 1u < M) ? (a0 + K) : a0;\n"
    "    device const half *a2 = (m0 + 2u < M) ? (a0 + 2u * K) : a0;\n"
    "    device const half *a3 = (m0 + 3u < M) ? (a0 + 3u * K) : a0;\n"
    "    device const uchar *q = Q + q_off + (col8 >> 1);\n"
    "    device const half *s = S + s_off + blk;\n"
    "    float4 acc00 = float4(0.0f), acc01 = float4(0.0f);\n"
    "    float4 acc10 = float4(0.0f), acc11 = float4(0.0f);\n"
    "    float4 acc20 = float4(0.0f), acc21 = float4(0.0f);\n"
    "    float4 acc30 = float4(0.0f), acc31 = float4(0.0f);\n"
    "    for (uint k = 0; k < K; k++) {\n"
    "        float sc = (float)s[k * blocks_per_row];\n"
    "        uchar4 qv = *(device const uchar4 *)(q + k * half_N);\n"
    "        float4 w0 = float4(qv.x & 0x0Fu, qv.x >> 4, qv.y & 0x0Fu, qv.y >> 4) - 8.0f;\n"
    "        float4 w1 = float4(qv.z & 0x0Fu, qv.z >> 4, qv.w & 0x0Fu, qv.w >> 4) - 8.0f;\n"
    "        float av0 = (float)a0[k] * sc;\n"
    "        float av1 = (float)a1[k] * sc;\n"
    "        float av2 = (float)a2[k] * sc;\n"
    "        float av3 = (float)a3[k] * sc;\n"
    "        acc00 = fma(w0, av0, acc00); acc01 = fma(w1, av0, acc01);\n"
    "        acc10 = fma(w0, av1, acc10); acc11 = fma(w1, av1, acc11);\n"
    "        acc20 = fma(w0, av2, acc20); acc21 = fma(w1, av2, acc21);\n"
    "        acc30 = fma(w0, av3, acc30); acc31 = fma(w1, av3, acc31);\n"
    "    }\n"
    "    *(device float4 *)(C + c_off + m0 * N + col8)      = acc00;\n"
    "    *(device float4 *)(C + c_off + m0 * N + col8 + 4u) = acc01;\n"
    "    if (m0 + 1u < M) {\n"
    "        *(device float4 *)(C + c_off + (m0 + 1u) * N + col8)      = acc10;\n"
    "        *(device float4 *)(C + c_off + (m0 + 1u) * N + col8 + 4u) = acc11;\n"
    "    }\n"
    "    if (m0 + 2u < M) {\n"
    "        *(device float4 *)(C + c_off + (m0 + 2u) * N + col8)      = acc20;\n"
    "        *(device float4 *)(C + c_off + (m0 + 2u) * N + col8 + 4u) = acc21;\n"
    "    }\n"
    "    if (m0 + 3u < M) {\n"
    "        *(device float4 *)(C + c_off + (m0 + 3u) * N + col8)      = acc30;\n"
    "        *(device float4 *)(C + c_off + (m0 + 3u) * N + col8 + 4u) = acc31;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_q8_to_f16(\n"
    "    device const char *Q [[buffer(0)]],\n"
    "    device const half *S [[buffer(1)]],\n"
    "    device half *B [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint N = d[1], K = d[2], q_off = d[5], s_off = d[6];\n"
    "    uint col = gid.x << 3;\n"
    "    uint row = gid.y;\n"
    "    if (col >= N || row >= K) return;\n"
    "    uint vec_idx = row * N + col;\n"
    "    float sc = (float)S[s_off + row * (N >> 5) + (col >> 5)];\n"
    "    device const char *qp = Q + q_off + vec_idx;\n"
    "    char4 q0 = *(device const char4 *)qp;\n"
    "    char4 q1 = *(device const char4 *)(qp + 4u);\n"
    "    device half *bp = B + vec_idx;\n"
    "    *(device half4 *)bp        = half4(float4(q0) * sc);\n"
    "    *(device half4 *)(bp + 4u) = half4(float4(q1) * sc);\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_q4_to_f16(\n"
    "    device const uchar *Q [[buffer(0)]],\n"
    "    device const half *S [[buffer(1)]],\n"
    "    device half *B [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint N = d[1], K = d[2], q_off = d[5], s_off = d[6];\n"
    "    uint col = gid.x << 3;\n"
    "    uint row = gid.y;\n"
    "    if (col >= N || row >= K) return;\n"
    "    uint vec_idx = row * N + col;\n"
    "    float sc = (float)S[s_off + row * (N >> 5) + (col >> 5)];\n"
    "    uchar4 qv = *(device const uchar4 *)(Q + q_off + (vec_idx >> 1));\n"
    "    device half *bp = B + vec_idx;\n"
    "    *(device half4 *)bp        = half4((float4(qv.x & 0x0Fu, qv.x >> 4, qv.y & 0x0Fu, qv.y >> 4) - 8.0f) * sc);\n"
    "    *(device half4 *)(bp + 4u) = half4((float4(qv.z & 0x0Fu, qv.z >> 4, qv.w & 0x0Fu, qv.w >> 4) - 8.0f) * sc);\n"
    "}\n"
    "\n"
    "kernel void zl_gemm_f16_nt_general(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device const half *B [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint M = d[0], N_full = d[1], K = d[2], c_off = d[3], a_off = d[4], b_off = d[5], n0 = d[6], N_chunk = d[7];\n"
    "    if (gid.y >= M || gid.x >= N_chunk) return;\n"
    "    device const half *a = A + a_off + (ulong)gid.y * K;\n"
    "    device const half *b = B + b_off + (ulong)gid.x * K;\n"
    "    float acc = 0.0f;\n"
    "    for (uint k = 0; k < K; k++) {\n"
    "        acc = fma((float)a[k], (float)b[k], acc);\n"
    "    }\n"
    "    C[c_off + (ulong)gid.y * N_full + n0 + gid.x] = acc;\n"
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
    "}\n"
    "kernel void zl_mpp_gemm_f16_nt_128(\n"
    "    device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + d[4], dextents<int32_t, 2>(d[2], d[0]));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + d[5], dextents<int32_t, 2>(d[2], d[7]));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + d[3], dextents<int32_t, 2>(d[1], d[0]));\n"
    "    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<8>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 128);\n"
    "    auto sB = tB.slice(0, (int)tgid.x * 128);\n"
    "    auto sC = tC.slice((int)d[6] + (int)tgid.x * 128, (int)tgid.y * 128);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n"
    "kernel void zl_mpp_gemm_f16_nt_64x128(\n"
    "    device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + d[4], dextents<int32_t, 2>(d[2], d[0]));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + d[5], dextents<int32_t, 2>(d[2], d[7]));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + d[3], dextents<int32_t, 2>(d[1], d[0]));\n"
    "    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<8>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 64);\n"
    "    auto sB = tB.slice(0, (int)tgid.x * 128);\n"
    "    auto sC = tC.slice((int)d[6] + (int)tgid.x * 128, (int)tgid.y * 64);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n"
    "kernel void zl_mpp_gemm_f16_nt_64(\n"
    "    device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + d[4], dextents<int32_t, 2>(d[2], d[0]));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + d[5], dextents<int32_t, 2>(d[2], d[7]));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + d[3], dextents<int32_t, 2>(d[1], d[0]));\n"
    "    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 64);\n"
    "    auto sB = tB.slice(0, (int)tgid.x * 64);\n"
    "    auto sC = tC.slice((int)d[6] + (int)tgid.x * 64, (int)tgid.y * 64);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n"
    "kernel void zl_mpp_gemm_f16_nt_32x64(\n"
    "    device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant uint *d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + d[4], dextents<int32_t, 2>(d[2], d[0]));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + d[5], dextents<int32_t, 2>(d[2], d[7]));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + d[3], dextents<int32_t, 2>(d[1], d[0]));\n"
    "    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    auto sA = tA.slice(0, (int)tgid.y * 32);\n"
    "    auto sB = tB.slice(0, (int)tgid.x * 64);\n"
    "    auto sC = tC.slice((int)d[6] + (int)tgid.x * 64, (int)tgid.y * 32);\n"
    "    op.run(sA, sB, sC);\n"
    "}\n";

/// Metal 4 Fused On-Chip Threadgroup-SRAM Dequant + `mpp::matmul2d` `cooperative_tensor` Prefill Kernels.
/// Eliminates the global-memory `bufB16` round-trip for all 9 quantized/BF16 GGUF types when M >= 8 && (K & 63) == 0.
/// CRITICAL ALIGNMENT RULE: all reads from GGUF blocks use <= 2-byte alignment (half/ushort/uchar/packed_*4).
static const char *ZELO_FUSED_MPP_GGUF_MSL =
    "#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "\n"
    "struct GgufParams {\n"
    "    ulong w_byte_off;\n"
    "    uint K;\n"
    "    uint bpr;\n"
    "    uint N;\n"
    "    uint c_off;\n"
    "    uint a_off;\n"
    "    uint row_bytes;\n"
    "};\n"
    "\n"
    "struct GgufMulti3Params {\n"
    "    ulong w_off[3];\n"
    "    uint row_bytes[3];\n"
    "    uint n_end[3];\n"
    "    uint type[3];\n"
    "    uint bpr[3];\n"
    "    uint K;\n"
    "    uint c_off;\n"
    "    uint a_off;\n"
    "};\n"
    "\n"
    "static inline void zl_fmpp_get_scale_min_k4(uint j, device const uchar *q, thread uchar &d, thread uchar &m) {\n"
    "    if (j < 4u) {\n"
    "        d = q[j] & 63u;\n"
    "        m = q[j + 4u] & 63u;\n"
    "    } else {\n"
    "        d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);\n"
    "        m = (q[j + 4u] >> 4)    | ((q[j]      >> 6) << 4);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float zl_fmpp_bf16_to_f32(ushort b) {\n"
    "    return as_type<float>((uint)b << 16);\n"
    "}\n"
    "\n"
    "static inline uchar4 zl_fmpp_ld_u8x4_a2(device const uchar *p) {\n"
    "    device const ushort *u = (device const ushort *)p;\n"
    "    return as_type<uchar4>((uint)u[0] | ((uint)u[1] << 16));\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_bf16(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    device const ushort *src = (device const ushort *)row_ptr + kt + half_k * 32u;\n"
    "    for (uint j = 0u; j < 32u; j += 4u) {\n"
    "        packed_ushort4 v = *(device const packed_ushort4 *)(src + j);\n"
    "        dst32[j + 0u] = (half)zl_fmpp_bf16_to_f32(v.x);\n"
    "        dst32[j + 1u] = (half)zl_fmpp_bf16_to_f32(v.y);\n"
    "        dst32[j + 2u] = (half)zl_fmpp_bf16_to_f32(v.z);\n"
    "        dst32[j + 3u] = (half)zl_fmpp_bf16_to_f32(v.w);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q4_0(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    device const uchar *bp = row_ptr + (ulong)((kt >> 5) + half_k) * 18u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    device const uchar *qs = bp + 2u;\n"
    "    for (uint j = 0u; j < 16u; j += 4u) {\n"
    "        uchar4 qv = zl_fmpp_ld_u8x4_a2(qs + j);\n"
    "        *(threadgroup half4 *)(dst32 + j)       = half4((float4(qv.x & 0x0Fu, qv.y & 0x0Fu, qv.z & 0x0Fu, qv.w & 0x0Fu) - 8.0f) * d);\n"
    "        *(threadgroup half4 *)(dst32 + j + 16u) = half4((float4(qv.x >> 4,    qv.y >> 4,    qv.z >> 4,    qv.w >> 4)    - 8.0f) * d);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q4_1(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    device const uchar *bp = row_ptr + (ulong)((kt >> 5) + half_k) * 20u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float m = (float)(*(device const half *)(bp + 2u));\n"
    "    device const uchar *qs = bp + 4u;\n"
    "    for (uint j = 0u; j < 16u; j += 4u) {\n"
    "        packed_uchar4 qv = *(device const packed_uchar4 *)(qs + j);\n"
    "        dst32[j + 0u]  = (half)(d * (float)(qv.x & 0x0Fu) + m);\n"
    "        dst32[j + 1u]  = (half)(d * (float)(qv.y & 0x0Fu) + m);\n"
    "        dst32[j + 2u]  = (half)(d * (float)(qv.z & 0x0Fu) + m);\n"
    "        dst32[j + 3u]  = (half)(d * (float)(qv.w & 0x0Fu) + m);\n"
    "        dst32[j + 16u] = (half)(d * (float)(qv.x >> 4)    + m);\n"
    "        dst32[j + 17u] = (half)(d * (float)(qv.y >> 4)    + m);\n"
    "        dst32[j + 18u] = (half)(d * (float)(qv.z >> 4)    + m);\n"
    "        dst32[j + 19u] = (half)(d * (float)(qv.w >> 4)    + m);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q5_0(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    device const uchar *bp = row_ptr + (ulong)((kt >> 5) + half_k) * 22u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    uint qh = (uint)(*(device const ushort *)(bp + 2u)) | ((uint)(*(device const ushort *)(bp + 4u)) << 16);\n"
    "    device const uchar *qs = bp + 6u;\n"
    "    for (uint j = 0u; j < 16u; j += 4u) {\n"
    "        packed_uchar4 qv = *(device const packed_uchar4 *)(qs + j);\n"
    "        dst32[j + 0u]  = (half)(d * (float)((int)((qv.x & 0x0Fu) | (((qh >> (j + 0u)) << 4) & 0x10u)) - 16));\n"
    "        dst32[j + 1u]  = (half)(d * (float)((int)((qv.y & 0x0Fu) | (((qh >> (j + 1u)) << 4) & 0x10u)) - 16));\n"
    "        dst32[j + 2u]  = (half)(d * (float)((int)((qv.z & 0x0Fu) | (((qh >> (j + 2u)) << 4) & 0x10u)) - 16));\n"
    "        dst32[j + 3u]  = (half)(d * (float)((int)((qv.w & 0x0Fu) | (((qh >> (j + 3u)) << 4) & 0x10u)) - 16));\n"
    "        dst32[j + 16u] = (half)(d * (float)((int)((qv.x >> 4)    | ((qh >> (j + 12u)) & 0x10u)) - 16));\n"
    "        dst32[j + 17u] = (half)(d * (float)((int)((qv.y >> 4)    | ((qh >> (j + 13u)) & 0x10u)) - 16));\n"
    "        dst32[j + 18u] = (half)(d * (float)((int)((qv.z >> 4)    | ((qh >> (j + 14u)) & 0x10u)) - 16));\n"
    "        dst32[j + 19u] = (half)(d * (float)((int)((qv.w >> 4)    | ((qh >> (j + 15u)) & 0x10u)) - 16));\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q5_1(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    device const uchar *bp = row_ptr + (ulong)((kt >> 5) + half_k) * 24u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float m = (float)(*(device const half *)(bp + 2u));\n"
    "    uint qh = (uint)(*(device const ushort *)(bp + 4u)) | ((uint)(*(device const ushort *)(bp + 6u)) << 16);\n"
    "    device const uchar *qs = bp + 8u;\n"
    "    for (uint j = 0u; j < 16u; j += 4u) {\n"
    "        packed_uchar4 qv = *(device const packed_uchar4 *)(qs + j);\n"
    "        dst32[j + 0u]  = (half)(d * (float)((qv.x & 0x0Fu) | (((qh >> (j + 0u)) << 4) & 0x10u)) + m);\n"
    "        dst32[j + 1u]  = (half)(d * (float)((qv.y & 0x0Fu) | (((qh >> (j + 1u)) << 4) & 0x10u)) + m);\n"
    "        dst32[j + 2u]  = (half)(d * (float)((qv.z & 0x0Fu) | (((qh >> (j + 2u)) << 4) & 0x10u)) + m);\n"
    "        dst32[j + 3u]  = (half)(d * (float)((qv.w & 0x0Fu) | (((qh >> (j + 3u)) << 4) & 0x10u)) + m);\n"
    "        dst32[j + 16u] = (half)(d * (float)((qv.x >> 4)    | ((qh >> (j + 12u)) & 0x10u)) + m);\n"
    "        dst32[j + 17u] = (half)(d * (float)((qv.y >> 4)    | ((qh >> (j + 13u)) & 0x10u)) + m);\n"
    "        dst32[j + 18u] = (half)(d * (float)((qv.z >> 4)    | ((qh >> (j + 14u)) & 0x10u)) + m);\n"
    "        dst32[j + 19u] = (half)(d * (float)((qv.w >> 4)    | ((qh >> (j + 15u)) & 0x10u)) + m);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q8_0(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    device const uchar *bp = row_ptr + (ulong)((kt >> 5) + half_k) * 34u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    device const char *qs = (device const char *)(bp + 2u);\n"
    "    for (uint j = 0u; j < 32u; j += 4u) {\n"
    "        packed_char4 qv = *(device const packed_char4 *)(qs + j);\n"
    "        *(threadgroup half4 *)(dst32 + j) = half4(float4(qv.x, qv.y, qv.z, qv.w) * d);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q4_k(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    uint b = kt >> 8;\n"
    "    uint il = (kt >> 6) & 3u;\n"
    "    device const uchar *bp = row_ptr + (ulong)b * 144u;\n"
    "    half2 d2 = *(device const half2 *)bp;\n"
    "    float d = (float)d2.x;\n"
    "    float dmin = (float)d2.y;\n"
    "    uchar sc, mn;\n"
    "    zl_fmpp_get_scale_min_k4(il * 2u + half_k, bp + 4u, sc, mn);\n"
    "    float ds = d * (float)sc, mm = dmin * (float)mn;\n"
    "    device const uchar *q = bp + 16u + il * 32u;\n"
    "    uint4 q0 = *(device const uint4 *)q;\n"
    "    uint4 q1 = *(device const uint4 *)(q + 16u);\n"
    "    if (half_k == 0u) {\n"
    "        uchar4 v0 = as_type<uchar4>(q0.x), v1 = as_type<uchar4>(q0.y), v2 = as_type<uchar4>(q0.z), v3 = as_type<uchar4>(q0.w);\n"
    "        uchar4 v4 = as_type<uchar4>(q1.x), v5 = as_type<uchar4>(q1.y), v6 = as_type<uchar4>(q1.z), v7 = as_type<uchar4>(q1.w);\n"
    "        *(threadgroup half4 *)(dst32 +  0u) = half4(ds * float4(v0 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 +  4u) = half4(ds * float4(v1 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 +  8u) = half4(ds * float4(v2 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 12u) = half4(ds * float4(v3 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 16u) = half4(ds * float4(v4 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 20u) = half4(ds * float4(v5 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 24u) = half4(ds * float4(v6 & 0x0Fu) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 28u) = half4(ds * float4(v7 & 0x0Fu) - mm);\n"
    "    } else {\n"
    "        uchar4 v0 = as_type<uchar4>(q0.x), v1 = as_type<uchar4>(q0.y), v2 = as_type<uchar4>(q0.z), v3 = as_type<uchar4>(q0.w);\n"
    "        uchar4 v4 = as_type<uchar4>(q1.x), v5 = as_type<uchar4>(q1.y), v6 = as_type<uchar4>(q1.z), v7 = as_type<uchar4>(q1.w);\n"
    "        *(threadgroup half4 *)(dst32 +  0u) = half4(ds * float4(v0 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 +  4u) = half4(ds * float4(v1 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 +  8u) = half4(ds * float4(v2 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 12u) = half4(ds * float4(v3 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 16u) = half4(ds * float4(v4 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 20u) = half4(ds * float4(v5 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 24u) = half4(ds * float4(v6 >> 4) - mm);\n"
    "        *(threadgroup half4 *)(dst32 + 28u) = half4(ds * float4(v7 >> 4) - mm);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q5_k(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    uint b = kt >> 8;\n"
    "    uint il = (kt >> 6) & 3u;\n"
    "    device const uchar *bp = row_ptr + (ulong)b * 176u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float dmin = (float)(*(device const half *)(bp + 2u));\n"
    "    uchar sc, mn;\n"
    "    zl_fmpp_get_scale_min_k4(il * 2u + half_k, bp + 4u, sc, mn);\n"
    "    float ds = d * (float)sc, mm = dmin * (float)mn;\n"
    "    device const uchar *qh = bp + 16u;\n"
    "    device const uchar *q = bp + 48u + il * 32u;\n"
    "    if (half_k == 0u) {\n"
    "        uchar u1 = (uchar)(1u << (il * 2u));\n"
    "        for (uint l = 0u; l < 32u; l += 4u) {\n"
    "            packed_uchar4 qv = *(device const packed_uchar4 *)(q + l);\n"
    "            packed_uchar4 hb = *(device const packed_uchar4 *)(qh + l);\n"
    "            dst32[l + 0u] = (half)(ds * (float)((qv.x & 0x0Fu) + ((hb.x & u1) ? 16u : 0u)) - mm);\n"
    "            dst32[l + 1u] = (half)(ds * (float)((qv.y & 0x0Fu) + ((hb.y & u1) ? 16u : 0u)) - mm);\n"
    "            dst32[l + 2u] = (half)(ds * (float)((qv.z & 0x0Fu) + ((hb.z & u1) ? 16u : 0u)) - mm);\n"
    "            dst32[l + 3u] = (half)(ds * (float)((qv.w & 0x0Fu) + ((hb.w & u1) ? 16u : 0u)) - mm);\n"
    "        }\n"
    "    } else {\n"
    "        uchar u2 = (uchar)(2u << (il * 2u));\n"
    "        for (uint l = 0u; l < 32u; l += 4u) {\n"
    "            packed_uchar4 qv = *(device const packed_uchar4 *)(q + l);\n"
    "            packed_uchar4 hb = *(device const packed_uchar4 *)(qh + l);\n"
    "            dst32[l + 0u] = (half)(ds * (float)((qv.x >> 4) + ((hb.x & u2) ? 16u : 0u)) - mm);\n"
    "            dst32[l + 1u] = (half)(ds * (float)((qv.y >> 4) + ((hb.y & u2) ? 16u : 0u)) - mm);\n"
    "            dst32[l + 2u] = (half)(ds * (float)((qv.z >> 4) + ((hb.z & u2) ? 16u : 0u)) - mm);\n"
    "            dst32[l + 3u] = (half)(ds * (float)((qv.w >> 4) + ((hb.w & u2) ? 16u : 0u)) - mm);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_dq64_q6_k(device const uchar *row_ptr, uint kt, uint half_k, threadgroup half *dst32) {\n"
    "    uint b = kt >> 8;\n"
    "    uint sub64 = (kt >> 6) & 3u;\n"
    "    uint n = sub64 >> 1;\n"
    "    uint hi_half = sub64 & 1u;\n"
    "    device const uchar *bp = row_ptr + (ulong)b * 210u;\n"
    "    device const uchar *qlp = bp + n * 64u + half_k * 32u;\n"
    "    device const uchar *qhp = bp + 128u + n * 32u;\n"
    "    device const char *scp = (device const char *)(bp + 192u + n * 8u);\n"
    "    float d = (float)(*(device const half *)(bp + 208u));\n"
    "    uint sc_idx = hi_half * 4u + half_k * 2u;\n"
    "    uint ql_sh = hi_half * 4u;\n"
    "    uint qh_sh = hi_half * 4u + half_k * 2u;\n"
    "    float ds0 = d * (float)scp[sc_idx];\n"
    "    float ds1 = d * (float)scp[sc_idx + 1u];\n"
    "    for (uint l = 0u; l < 16u; l += 4u) {\n"
    "        uchar4 qv = zl_fmpp_ld_u8x4_a2(qlp + l);\n"
    "        uchar4 hv = zl_fmpp_ld_u8x4_a2(qhp + l);\n"
    "        float4 q = float4(\n"
    "            (float)(((qv.x >> ql_sh) & 0x0Fu) | (((hv.x >> qh_sh) & 3u) << 4)) - 32.0f,\n"
    "            (float)(((qv.y >> ql_sh) & 0x0Fu) | (((hv.y >> qh_sh) & 3u) << 4)) - 32.0f,\n"
    "            (float)(((qv.z >> ql_sh) & 0x0Fu) | (((hv.z >> qh_sh) & 3u) << 4)) - 32.0f,\n"
    "            (float)(((qv.w >> ql_sh) & 0x0Fu) | (((hv.w >> qh_sh) & 3u) << 4)) - 32.0f);\n"
    "        *(threadgroup half4 *)(dst32 + l) = half4(q * ds0);\n"
    "    }\n"
    "    for (uint l = 16u; l < 32u; l += 4u) {\n"
    "        uchar4 qv = zl_fmpp_ld_u8x4_a2(qlp + l);\n"
    "        uchar4 hv = zl_fmpp_ld_u8x4_a2(qhp + l);\n"
    "        float4 q = float4(\n"
    "            (float)(((qv.x >> ql_sh) & 0x0Fu) | (((hv.x >> qh_sh) & 3u) << 4)) - 32.0f,\n"
    "            (float)(((qv.y >> ql_sh) & 0x0Fu) | (((hv.y >> qh_sh) & 3u) << 4)) - 32.0f,\n"
    "            (float)(((qv.z >> ql_sh) & 0x0Fu) | (((hv.z >> qh_sh) & 3u) << 4)) - 32.0f,\n"
    "            (float)(((qv.w >> ql_sh) & 0x0Fu) | (((hv.w >> qh_sh) & 3u) << 4)) - 32.0f);\n"
    "        *(threadgroup half4 *)(dst32 + l) = half4(q * ds1);\n"
    "    }\n"
    "}\n"
    "\n"
    "#define ZL_DEFINE_FUSED_MPP_KERNEL_128(SUFFIX, DQ_FN, TILE_M, TILE_N, N_SG) \\\n"
    "kernel void zl_fused_mpp_##SUFFIX##_##TILE_M##x##TILE_N( \\\n"
    "    device half *A [[buffer(0)]], \\\n"
    "    device const uchar *W [[buffer(1)]], \\\n"
    "    device float *C [[buffer(2)]], \\\n"
    "    constant GgufParams &p [[buffer(3)]], \\\n"
    "    constant uint &M_dim [[buffer(4)]], \\\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], \\\n"
    "    uint tid [[thread_index_in_threadgroup]]) \\\n"
    "{ \\\n"
    "    uint m_base = tgid.y * (TILE_M##u); \\\n"
    "    uint n_base = tgid.x * (TILE_N##u); \\\n"
    "    threadgroup half Bs[(TILE_N) * 64]; \\\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + p.a_off, dextents<int32_t, 2>((int32_t)p.K, (int32_t)M_dim)); \\\n"
    "    auto tBs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(64, (TILE_N))); \\\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + p.c_off, dextents<int32_t, 2>((int32_t)p.N, (int32_t)M_dim)); \\\n"
    "    constexpr auto desc = matmul2d_descriptor((TILE_M), (TILE_N), 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \\\n"
    "    matmul2d<desc, execution_simdgroups<N_SG>> op; \\\n"
    "    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice<64, dynamic_length_v<int>>(0, 0)), decltype(tBs), float>(); \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \\\n"
    "        if (cT.is_valid_element(i)) cT[i] = 0.0f; \\\n"
    "    } \\\n"
    "    uint tn = tid >> 1; \\\n"
    "    uint half_k = tid & 1u; \\\n"
    "    uint row = n_base + tn; \\\n"
    "    bool valid_row = (row < p.N); \\\n"
    "    device const uchar *row_ptr = valid_row ? (W + p.w_byte_off + (ulong)row * p.row_bytes) : (W + p.w_byte_off); \\\n"
    "    threadgroup half *dst32 = Bs + tn * 64u + half_k * 32u; \\\n"
    "    for (uint kt = 0u; kt < p.K; kt += 64u) { \\\n"
    "        if (valid_row) { \\\n"
    "            DQ_FN(row_ptr, kt, half_k, dst32); \\\n"
    "        } else { \\\n"
    "            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(dst32 + j) = half4(0.0h); \\\n"
    "        } \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        auto sA = tA.slice<64, dynamic_length_v<int>>((int)kt, (int)m_base); \\\n"
    "        op.run(sA, tBs, cT); \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    } \\\n"
    "    auto mC = tC.slice((int)n_base, (int)m_base); \\\n"
    "    cT.store(mC); \\\n"
    "}\n"
    "\n"
    "#define ZL_DEFINE_FUSED_MPP_KERNEL_DB64(SUFFIX, DQ_FN, TILE_M) \\\n"
    "kernel void zl_fused_mpp_##SUFFIX##_##TILE_M##x64( \\\n"
    "    device half *A [[buffer(0)]], \\\n"
    "    device const uchar *W [[buffer(1)]], \\\n"
    "    device float *C [[buffer(2)]], \\\n"
    "    constant GgufParams &p [[buffer(3)]], \\\n"
    "    constant uint &M_dim [[buffer(4)]], \\\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], \\\n"
    "    uint tid [[thread_index_in_threadgroup]]) \\\n"
    "{ \\\n"
    "    uint m_base = tgid.y * (TILE_M##u); \\\n"
    "    uint n_base = tgid.x * 64u; \\\n"
    "    threadgroup half Bs[2][64 * 64]; \\\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + p.a_off, dextents<int32_t, 2>((int32_t)p.K, (int32_t)M_dim)); \\\n"
    "    auto tBs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs[0], dextents<int32_t, 2>(64, 64)); \\\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + p.c_off, dextents<int32_t, 2>((int32_t)p.N, (int32_t)M_dim)); \\\n"
    "    constexpr auto desc = matmul2d_descriptor((TILE_M), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \\\n"
    "    matmul2d<desc, execution_simdgroups<4>> op; \\\n"
    "    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice<64, dynamic_length_v<int>>(0, 0)), decltype(tBs0), float>(); \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \\\n"
    "        if (cT.is_valid_element(i)) cT[i] = 0.0f; \\\n"
    "    } \\\n"
    "    uint tn = tid >> 1; \\\n"
    "    uint half_k = tid & 1u; \\\n"
    "    uint row = n_base + tn; \\\n"
    "    bool valid_row = (row < p.N); \\\n"
    "    device const uchar *row_ptr = valid_row ? (W + p.w_byte_off + (ulong)row * p.row_bytes) : (W + p.w_byte_off); \\\n"
    "    uint buf = 0u; \\\n"
    "    uint dst_off = tn * 64u + half_k * 32u; \\\n"
    "    if (valid_row) { \\\n"
    "        DQ_FN(row_ptr, 0u, half_k, Bs[0] + dst_off); \\\n"
    "    } else { \\\n"
    "        threadgroup half *z0 = Bs[0] + dst_off; \\\n"
    "        for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(z0 + j) = half4(0.0h); \\\n"
    "    } \\\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    for (uint kt = 0u; kt < p.K; kt += 64u) { \\\n"
    "        uint next_kt = kt + 64u; \\\n"
    "        if (next_kt < p.K) { \\\n"
    "            threadgroup half *ndst = Bs[buf ^ 1u] + dst_off; \\\n"
    "            if (valid_row) { \\\n"
    "                DQ_FN(row_ptr, next_kt, half_k, ndst); \\\n"
    "            } else { \\\n"
    "                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(ndst + j) = half4(0.0h); \\\n"
    "            } \\\n"
    "        } \\\n"
    "        auto tBs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs[buf], dextents<int32_t, 2>(64, 64)); \\\n"
    "        auto sA = tA.slice<64, dynamic_length_v<int>>((int)kt, (int)m_base); \\\n"
    "        op.run(sA, tBs, cT); \\\n"
    "        if (next_kt < p.K) { \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        } \\\n"
    "        buf ^= 1u; \\\n"
    "    } \\\n"
    "    auto mC = tC.slice((int)n_base, (int)m_base); \\\n"
    "    cT.store(mC); \\\n"
    "}\n"
    "\n"
    "#define ZL_DEFINE_FUSED_MPP_MULTI3_128x64(SUFFIX, DQ_FN) \\\n"
    "kernel void zl_fused_mpp_multi3_##SUFFIX##_128x64( \\\n"
    "    device half *A [[buffer(0)]], \\\n"
    "    device const uchar *W [[buffer(1)]], \\\n"
    "    device float *C [[buffer(2)]], \\\n"
    "    constant GgufMulti3Params &p [[buffer(3)]], \\\n"
    "    constant uint &M_dim [[buffer(4)]], \\\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], \\\n"
    "    uint tid [[thread_index_in_threadgroup]]) \\\n"
    "{ \\\n"
    "    uint m_base = tgid.y * 128u; \\\n"
    "    uint n_base = tgid.x * 64u; \\\n"
    "    uint total_n = p.n_end[2]; \\\n"
    "    uint seg = (n_base < p.n_end[0]) ? 0u : ((n_base < p.n_end[1]) ? 1u : 2u); \\\n"
    "    uint n_start = (seg == 0u) ? 0u : p.n_end[seg - 1u]; \\\n"
    "    uint n_lim = p.n_end[seg]; \\\n"
    "    ulong w_base = p.w_off[seg]; \\\n"
    "    ulong rb = (ulong)p.row_bytes[seg]; \\\n"
    "    threadgroup half Bs[2][64 * 64]; \\\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + p.a_off, dextents<int32_t, 2>((int32_t)p.K, (int32_t)M_dim)); \\\n"
    "    auto tBs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs[0], dextents<int32_t, 2>(64, 64)); \\\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + p.c_off, dextents<int32_t, 2>((int32_t)total_n, (int32_t)M_dim)); \\\n"
    "    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \\\n"
    "    matmul2d<desc, execution_simdgroups<4>> op; \\\n"
    "    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice<64, dynamic_length_v<int>>(0, 0)), decltype(tBs0), float>(); \\\n"
    "    _Pragma(\"unroll\") \\\n"
    "    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \\\n"
    "        if (cT.is_valid_element(i)) cT[i] = 0.0f; \\\n"
    "    } \\\n"
    "    uint tn = tid >> 1; \\\n"
    "    uint half_k = tid & 1u; \\\n"
    "    uint row = n_base + tn; \\\n"
    "    bool valid_row = (row < n_lim); \\\n"
    "    device const uchar *row_ptr = valid_row ? (W + w_base + (ulong)(row - n_start) * rb) : (W + w_base); \\\n"
    "    uint buf = 0u; \\\n"
    "    uint dst_off = tn * 64u + half_k * 32u; \\\n"
    "    if (valid_row) { \\\n"
    "        DQ_FN(row_ptr, 0u, half_k, Bs[0] + dst_off); \\\n"
    "    } else { \\\n"
    "        threadgroup half *z0 = Bs[0] + dst_off; \\\n"
    "        for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(z0 + j) = half4(0.0h); \\\n"
    "    } \\\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    for (uint kt = 0u; kt < p.K; kt += 64u) { \\\n"
    "        uint next_kt = kt + 64u; \\\n"
    "        if (next_kt < p.K) { \\\n"
    "            threadgroup half *ndst = Bs[buf ^ 1u] + dst_off; \\\n"
    "            if (valid_row) { \\\n"
    "                DQ_FN(row_ptr, next_kt, half_k, ndst); \\\n"
    "            } else { \\\n"
    "                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(ndst + j) = half4(0.0h); \\\n"
    "            } \\\n"
    "        } \\\n"
    "        auto tBs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs[buf], dextents<int32_t, 2>(64, 64)); \\\n"
    "        auto sA = tA.slice<64, dynamic_length_v<int>>((int)kt, (int)m_base); \\\n"
    "        op.run(sA, tBs, cT); \\\n"
    "        if (next_kt < p.K) { \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        } \\\n"
    "        buf ^= 1u; \\\n"
    "    } \\\n"
    "    auto mC = tC.slice((int)n_base, (int)m_base); \\\n"
    "    cT.store(mC); \\\n"
    "}\n"
    "\n"
    "kernel void zl_fused_mpp_multi3_kquant_128x64(\n"
    "    device half *A [[buffer(0)]],\n"
    "    device const uchar *W [[buffer(1)]],\n"
    "    device float *C [[buffer(2)]],\n"
    "    constant GgufMulti3Params &p [[buffer(3)]],\n"
    "    constant uint &M_dim [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    uint m_base = tgid.y * 128u;\n"
    "    uint n_base = tgid.x * 64u;\n"
    "    uint total_n = p.n_end[2];\n"
    "    uint seg = (n_base < p.n_end[0]) ? 0u : ((n_base < p.n_end[1]) ? 1u : 2u);\n"
    "    uint n_start = (seg == 0u) ? 0u : p.n_end[seg - 1u];\n"
    "    uint n_lim = p.n_end[seg];\n"
    "    uint ty = p.type[seg];\n"
    "    ulong w_base = p.w_off[seg];\n"
    "    ulong rb = (ulong)p.row_bytes[seg];\n"
    "    threadgroup half Bs[2][64 * 64];\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + p.a_off, dextents<int32_t, 2>((int32_t)p.K, (int32_t)M_dim));\n"
    "    auto tBs0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs[0], dextents<int32_t, 2>(64, 64));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + p.c_off, dextents<int32_t, 2>((int32_t)total_n, (int32_t)M_dim));\n"
    "    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice<64, dynamic_length_v<int>>(0, 0)), decltype(tBs0), float>();\n"
    "    _Pragma(\"unroll\")\n"
    "    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {\n"
    "        if (cT.is_valid_element(i)) cT[i] = 0.0f;\n"
    "    }\n"
    "    uint tn = tid >> 1;\n"
    "    uint half_k = tid & 1u;\n"
    "    uint row = n_base + tn;\n"
    "    bool valid_row = (row < n_lim);\n"
    "    device const uchar *row_ptr = valid_row ? (W + w_base + (ulong)(row - n_start) * rb) : (W + w_base);\n"
    "    uint buf = 0u;\n"
    "    uint dst_off = tn * 64u + half_k * 32u;\n"
    "    if (valid_row) {\n"
    "        if (ty == 12u) zl_dq64_q4_k(row_ptr, 0u, half_k, Bs[0] + dst_off);\n"
    "        else if (ty == 14u) zl_dq64_q6_k(row_ptr, 0u, half_k, Bs[0] + dst_off);\n"
    "        else if (ty == 6u)  zl_dq64_q5_0(row_ptr, 0u, half_k, Bs[0] + dst_off);\n"
    "        else                zl_dq64_q8_0(row_ptr, 0u, half_k, Bs[0] + dst_off);\n"
    "    } else {\n"
    "        threadgroup half *z0 = Bs[0] + dst_off;\n"
    "        for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(z0 + j) = half4(0.0h);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint kt = 0u; kt < p.K; kt += 64u) {\n"
    "        uint next_kt = kt + 64u;\n"
    "        if (next_kt < p.K) {\n"
    "            threadgroup half *ndst = Bs[buf ^ 1u] + dst_off;\n"
    "            if (valid_row) {\n"
    "                if (ty == 12u) zl_dq64_q4_k(row_ptr, next_kt, half_k, ndst);\n"
    "                else if (ty == 14u) zl_dq64_q6_k(row_ptr, next_kt, half_k, ndst);\n"
    "                else if (ty == 6u)  zl_dq64_q5_0(row_ptr, next_kt, half_k, ndst);\n"
    "                else                zl_dq64_q8_0(row_ptr, next_kt, half_k, ndst);\n"
    "            } else {\n"
    "                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(ndst + j) = half4(0.0h);\n"
    "            }\n"
    "        }\n"
    "        auto tBs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs[buf], dextents<int32_t, 2>(64, 64));\n"
    "        auto sA = tA.slice<64, dynamic_length_v<int>>((int)kt, (int)m_base);\n"
    "        op.run(sA, tBs, cT);\n"
    "        if (next_kt < p.K) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        buf ^= 1u;\n"
    "    }\n"
    "    auto mC = tC.slice((int)n_base, (int)m_base);\n"
    "    cT.store(mC);\n"
    "}\n"
    "\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(bf16, zl_dq64_bf16, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(bf16, zl_dq64_bf16, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(bf16, zl_dq64_bf16, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(bf16, zl_dq64_bf16, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q4_0, zl_dq64_q4_0, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q4_0, zl_dq64_q4_0, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q4_0, zl_dq64_q4_0, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q4_0, zl_dq64_q4_0, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q4_1, zl_dq64_q4_1, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q4_1, zl_dq64_q4_1, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q4_1, zl_dq64_q4_1, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q4_1, zl_dq64_q4_1, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q5_0, zl_dq64_q5_0, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q5_0, zl_dq64_q5_0, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q5_0, zl_dq64_q5_0, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q5_0, zl_dq64_q5_0, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q5_1, zl_dq64_q5_1, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q5_1, zl_dq64_q5_1, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q5_1, zl_dq64_q5_1, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q5_1, zl_dq64_q5_1, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q8_0, zl_dq64_q8_0, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q8_0, zl_dq64_q8_0, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q8_0, zl_dq64_q8_0, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q8_0, zl_dq64_q8_0, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q4_k, zl_dq64_q4_k, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q4_k, zl_dq64_q4_k, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q4_k, zl_dq64_q4_k, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q4_k, zl_dq64_q4_k, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q5_k, zl_dq64_q5_k, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q5_k, zl_dq64_q5_k, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q5_k, zl_dq64_q5_k, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q5_k, zl_dq64_q5_k, 32)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q6_k, zl_dq64_q6_k, 128, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q6_k, zl_dq64_q6_k, 128)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_128(q6_k, zl_dq64_q6_k, 64, 128, 8)\n"
    "ZL_DEFINE_FUSED_MPP_KERNEL_DB64(q6_k, zl_dq64_q6_k, 32)\n"
    "ZL_DEFINE_FUSED_MPP_MULTI3_128x64(q4_0, zl_dq64_q4_0)\n"
    "ZL_DEFINE_FUSED_MPP_MULTI3_128x64(q8_0, zl_dq64_q8_0)\n"
    "ZL_DEFINE_FUSED_MPP_MULTI3_128x64(q4_k, zl_dq64_q4_k)\n";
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
    zelo_invalidate_q8_1_cache_locked();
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
                zelo_enc_set_pso_locked(pso);
                uint32_t dims[4] = { (uint32_t)M, (uint32_t)N, (uint32_t)K, 0 };
                zelo_enc_set_buf_locked(bufA, 0);
                zelo_enc_set_buf_locked(bufB, 1);
                zelo_enc_set_buf_locked(bufC, 2);
                zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);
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
        zelo_enc_set_pso_locked(pso);
        uint32_t dims[4] = { (uint32_t)M, (uint32_t)N, (uint32_t)K, 0 };

        zelo_enc_set_buf_locked(bufA, 0);
        zelo_enc_set_buf_locked(bufB, 1);
        zelo_enc_set_buf_locked(bufC, 2);
        zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);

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
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[3] = { a_f16_ptr, b_f16_ptr, c_f32_ptr };
    size_t batch_lens[3] = { a_bytes, b_bytes, c_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);

    // Barrier-free coalesced half4 simdgroup GEMV fast path for single-token autoregressive LLM Decode (M == 1)!
    if (M == 1 && (N & 3) == 0 && ((c_off & 3) == 0) && ((b_off & 3) == 0)) {
        BOOL use_sk32 = (N <= 4096) && (K >= 256);
        const char *kname = use_sk32 ? "zl_gemv_f16_sk32" : "zl_gemv_f16_vec4";
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, kname);
        @autoreleasepool {
            id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
            id<MTLBuffer> bufB = zelo_wrap_buffer_locked(b_f16_ptr, b_bytes, 0);
            id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
            zelo_ensure_encoder_locked();
            zelo_enc_set_pso_locked(pso);
            zelo_enc_set_buf_locked(bufA, 0);
            zelo_enc_set_buf_locked(bufB, 1);
            zelo_enc_set_buf_locked(bufC, 2);
            zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);
            if (use_sk32) {
                NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 32 + 1);
                [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 256 + 1);
                [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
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
                zelo_enc_set_pso_locked(pso);
                zelo_enc_set_buf_locked(bufA, 0);
                zelo_enc_set_buf_locked(bufB, 1);
                zelo_enc_set_buf_locked(bufC, 2);
                zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);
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
        zelo_enc_set_pso_locked(pso);
        zelo_enc_set_buf_locked(bufA, 0);
        zelo_enc_set_buf_locked(bufB, 1);
        zelo_enc_set_buf_locked(bufC, 2);
        zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);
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
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[4] = { a_f16_ptr, q_i8_ptr, s_f16_ptr, c_f32_ptr };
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
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            if (M >= 16 && (uint64_t)K * (uint64_t)N <= 64ULL * 1024ULL * 1024ULL) {
                id<MTLBuffer> bufB16 = zelo_get_dequant_f16_buf_locked((size_t)K * (size_t)N * sizeof(uint16_t));
                if (bufB16 != nil) {
                    BOOL use128 = (M >= 128) && (N >= 128);
                    const char *mpp_name = use128 ? "zl_mpp_gemm_f16_128" : "zl_mpp_gemm_f16_64";
                    id<MTLComputePipelineState> dq_pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_dequant_q8_to_f16");
                    id<MTLComputePipelineState> mpp_pso = zelo_get_pipeline_ex(ZELO_MPP_GEMM_MSL, mpp_name, YES);
                    zelo_ensure_encoder_locked();
                    zelo_enc_set_pso_locked(dq_pso);
                    zelo_enc_set_buf_locked(bufQ, 0);
                    zelo_enc_set_buf_locked(bufS, 1);
                    zelo_enc_set_buf_locked(bufB16, 2);
                    zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);
                    NSUInteger cols8 = (NSUInteger)((uint64_t)N >> 3);
                    NSUInteger tgx = cols8 >= 32 ? 32 : (cols8 >= 16 ? 16 : (cols8 >= 8 ? 8 : 4));
                    NSUInteger tgy = 256 / tgx;
                    MTLSize dq_groups = MTLSizeMake((cols8 + tgx - 1) / tgx, ((NSUInteger)K + tgy - 1) / tgy, 1);
                    [g_active_enc dispatchThreadgroups:dq_groups
                                 threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
                    uint32_t mpp_dims[8] = {
                        (uint32_t)M, (uint32_t)N, (uint32_t)K,
                        (uint32_t)c_off, (uint32_t)a_off, 0, 0, 0
                    };
                    zelo_enc_set_pso_locked(mpp_pso);
                    zelo_enc_set_buf_locked(bufA, 0);
                    zelo_enc_set_buf_locked(bufB16, 1);
                    zelo_enc_set_buf_locked(bufC, 2);
                    zelo_enc_set_bytes_locked(mpp_dims, sizeof(mpp_dims), 3);
                    if (use128) {
                        MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                        [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                        [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    pthread_mutex_unlock(&g_metal_mu);
                    return;
                }
            }
        }
#endif
        BOOL use_sk32 = (M == 1) && (N <= 4096) && (K >= 256);
        BOOL use_sg32 = (M >= 8) && ((K & 31) == 0);
        const char *kname = (M == 1)
            ? (use_sk32 ? "zl_gemv_q8_sk32" : "zl_gemv_q8_vec4")
            : (use_sg32 ? "zl_simdgroup_gemm_q8_32" : "zl_gemm_q8_vec4");
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, kname);
        zelo_ensure_encoder_locked();
        zelo_enc_set_pso_locked(pso);
        zelo_enc_set_buf_locked(bufA, 0);
        zelo_enc_set_buf_locked(bufQ, 1);
        zelo_enc_set_buf_locked(bufS, 2);
        zelo_enc_set_buf_locked(bufC, 3);
        zelo_enc_set_bytes_locked(dims, sizeof(dims), 4);

        if (M == 1) {
            if (use_sk32) {
                NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 32 + 1);
                [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 256 + 1);
                [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (use_sg32) {
            MTLSize groups = MTLSizeMake((NSUInteger)(N / 32), (NSUInteger)(((uint64_t)M - 1) / 32 + 1), 1);
            [g_active_enc dispatchThreadgroups:groups
                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            NSUInteger cols4 = (NSUInteger)(N / 4);
            NSUInteger rows4 = (NSUInteger)(((uint64_t)M - 1) / 4 + 1);
            NSUInteger tgx = cols4 < 8 ? cols4 : 8;
            NSUInteger tgy = rows4 < 8 ? rows4 : 8;
            [g_active_enc dispatchThreads:MTLSizeMake(cols4, rows4, 1)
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
    zelo_invalidate_q8_1_cache_locked();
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
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            if (M >= 16 && (uint64_t)K * (uint64_t)N <= 64ULL * 1024ULL * 1024ULL) {
                id<MTLBuffer> bufB16 = zelo_get_dequant_f16_buf_locked((size_t)K * (size_t)N * sizeof(uint16_t));
                if (bufB16 != nil) {
                    BOOL use128 = (M >= 128) && (N >= 128);
                    const char *mpp_name = use128 ? "zl_mpp_gemm_f16_128" : "zl_mpp_gemm_f16_64";
                    id<MTLComputePipelineState> dq_pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_dequant_q4_to_f16");
                    id<MTLComputePipelineState> mpp_pso = zelo_get_pipeline_ex(ZELO_MPP_GEMM_MSL, mpp_name, YES);
                    zelo_ensure_encoder_locked();
                    zelo_enc_set_pso_locked(dq_pso);
                    zelo_enc_set_buf_locked(bufQ, 0);
                    zelo_enc_set_buf_locked(bufS, 1);
                    zelo_enc_set_buf_locked(bufB16, 2);
                    zelo_enc_set_bytes_locked(dims, sizeof(dims), 3);
                    NSUInteger cols8 = (NSUInteger)((uint64_t)N >> 3);
                    NSUInteger tgx = cols8 >= 32 ? 32 : (cols8 >= 16 ? 16 : (cols8 >= 8 ? 8 : 4));
                    NSUInteger tgy = 256 / tgx;
                    MTLSize dq_groups = MTLSizeMake((cols8 + tgx - 1) / tgx, ((NSUInteger)K + tgy - 1) / tgy, 1);
                    [g_active_enc dispatchThreadgroups:dq_groups
                                 threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
                    uint32_t mpp_dims[8] = {
                        (uint32_t)M, (uint32_t)N, (uint32_t)K,
                        (uint32_t)c_off, (uint32_t)a_off, 0, 0, 0
                    };
                    zelo_enc_set_pso_locked(mpp_pso);
                    zelo_enc_set_buf_locked(bufA, 0);
                    zelo_enc_set_buf_locked(bufB16, 1);
                    zelo_enc_set_buf_locked(bufC, 2);
                    zelo_enc_set_bytes_locked(mpp_dims, sizeof(mpp_dims), 3);
                    if (use128) {
                        MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                        [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                        [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    pthread_mutex_unlock(&g_metal_mu);
                    return;
                }
            }
        }
#endif
        BOOL use_sk32 = (M == 1) && (N <= 4096) && (K >= 256);
        BOOL use_sg32 = (M >= 8) && ((K & 31) == 0);
        const char *kname = (M == 1)
            ? (use_sk32 ? "zl_gemv_q4_sk32" : "zl_gemv_q4_vec8")
            : (use_sg32 ? "zl_simdgroup_gemm_q4_32" : "zl_gemm_q4_vec8");
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GEMM_MSL, kname);
        zelo_ensure_encoder_locked();
        zelo_enc_set_pso_locked(pso);
        zelo_enc_set_buf_locked(bufA, 0);
        zelo_enc_set_buf_locked(bufQ, 1);
        zelo_enc_set_buf_locked(bufS, 2);
        zelo_enc_set_buf_locked(bufC, 3);
        zelo_enc_set_bytes_locked(dims, sizeof(dims), 4);

        if (M == 1) {
            if (use_sk32) {
                NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 64 + 1);
                [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / 512 + 1);
                [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (use_sg32) {
            MTLSize groups = MTLSizeMake((NSUInteger)(N / 32), (NSUInteger)(((uint64_t)M - 1) / 32 + 1), 1);
            [g_active_enc dispatchThreadgroups:groups
                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            NSUInteger cols8 = (NSUInteger)(N / 8);
            NSUInteger rows4 = (NSUInteger)(((uint64_t)M - 1) / 4 + 1);
            NSUInteger tgx = cols8 < 8 ? cols8 : 8;
            NSUInteger tgy = rows4 < 8 ? rows4 : 8;
            [g_active_enc dispatchThreads:MTLSizeMake(cols8, rows4, 1)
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
    zelo_invalidate_q8_1_cache_locked();
    id<MTLComputePipelineState> pso = zelo_get_pipeline(msl_src, kernel_name);

    @autoreleasepool {
        if (n_ptrs > 0) {
            size_t lens[METAL_MAX_BUFFER_SLOTS];
            __unsafe_unretained id<MTLBuffer> wrapped[METAL_MAX_BUFFER_SLOTS];
            for (int32_t i = 0; i < n_ptrs; i++) lens[i] = (size_t)byte_lens[i];
            zelo_prepare_batch_locked((void *const *)ptrs, lens, (size_t)n_ptrs);
            for (int32_t i = 0; i < n_ptrs; i++) {
                for (int32_t j = i + 1; j < n_ptrs; j++) {
                    if (ptrs[j] == ptrs[i] && lens[j] > lens[i]) lens[i] = lens[j];
                }
            }
            for (int32_t i = 0; i < n_ptrs; i++) {
                wrapped[i] = zelo_wrap_buffer_locked(ptrs[i], lens[i], 0);
            }
            zelo_ensure_encoder_locked();
            zelo_enc_set_pso_locked(pso);
            int64_t range[2] = { start, end };
            zelo_enc_set_bytes_locked(range, sizeof(range), 0);
            zelo_enc_set_buf_locked(g_reduce_out_buf, 1);
            for (int32_t i = 0; i < n_ptrs; i++) {
                zelo_enc_set_buf_locked(wrapped[i], (NSUInteger)(2 + i));
            }
        } else {
            zelo_ensure_encoder_locked();
            zelo_enc_set_pso_locked(pso);
            int64_t range[2] = { start, end };
            zelo_enc_set_bytes_locked(range, sizeof(range), 0);
            zelo_enc_set_buf_locked(g_reduce_out_buf, 1);
        }
        if (n_scalars > 0) {
            zelo_enc_set_bytes_locked(scalars,
                                      (NSUInteger)n_scalars * sizeof(uint64_t),
                                      (NSUInteger)(2 + n_ptrs));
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

// ---------------------------------------------------------------------------
// Fused Online-Softmax Causal GQA FlashAttention (Metal 4, 8 Simdgroups x 32 Lanes)
// ---------------------------------------------------------------------------
static const char *ZELO_FLASH_ATTN_MSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "static inline float4 zl_fa_ld4(device const half *p)  { return float4(*(device const half4 *)p); }\n"
    "static inline float4 zl_fa_ld4(device const float *p) { return *(device const float4 *)p; }\n"
    "\n"
    "template <typename KV>\n"
    "static inline void zl_flash_attn_gqa_impl_128(\n"
    "    device const float *Q,\n"
    "    device const KV *K,\n"
    "    device const KV *V,\n"
    "    device half *Out,\n"
    "    constant uint *d,\n"
    "    uint tgid,\n"
    "    uint sg_id,\n"
    "    uint lane,\n"
    "    threadgroup float *sg_m,\n"
    "    threadgroup float *sg_l,\n"
    "    threadgroup float (*sg_o)[128])\n"
    "{\n"
    "    uint seq_len = d[0], kv_len = d[1], pos_off = d[2];\n"
    "    uint n_heads = d[3], n_kv_heads = d[4], head_dim = d[5];\n"
    "    uint out_off = d[6], q_off = d[7], kv_layer_off = d[8];\n"
    "    uint q_pos = tgid / n_heads;\n"
    "    uint head = tgid - q_pos * n_heads;\n"
    "    if (q_pos >= seq_len) return;\n"
    "    uint kv_group = n_heads / n_kv_heads;\n"
    "    uint kv_head = head / kv_group;\n"
    "    uint d_model = n_heads * head_dim;\n"
    "    uint kv_dim = n_kv_heads * head_dim;\n"
    "    int max_k = min((int)kv_len - 1, (int)pos_off + (int)q_pos);\n"
    "    device half *o_dst = Out + out_off + (ulong)q_pos * d_model + head * head_dim;\n"
    "    if (max_k < 0) {\n"
    "        for (uint c = lane; c < head_dim; c += 32u) o_dst[c] = (half)0.0f;\n"
    "        return;\n"
    "    }\n"
    "    float scale = rsqrt((float)head_dim);\n"
    "    device const float *q_ptr = Q + q_off + (ulong)q_pos * d_model + head * head_dim;\n"
    "    device const KV *k_base = K + kv_layer_off + kv_head * head_dim;\n"
    "    device const KV *v_base = V + kv_layer_off + kv_head * head_dim;\n"
    "    if (head_dim == 64u) {\n"
    "        uint c0 = lane << 1;\n"
    "        float q0 = q_ptr[c0], q1 = q_ptr[c0 + 1u];\n"
    "        float o0 = 0.0f, o1 = 0.0f;\n"
    "        float m_run = -INFINITY;\n"
    "        float l_run = 0.0f;\n"
    "        for (int kp = (int)sg_id; kp <= max_k; kp += 8) {\n"
    "            ulong row_off = (ulong)kp * kv_dim;\n"
    "            float k0 = (float)k_base[row_off + c0];\n"
    "            float k1 = (float)k_base[row_off + c0 + 1u];\n"
    "            float dot = simd_sum(fma(q0, k0, q1 * k1)) * scale;\n"
    "            float m_new = max(m_run, dot);\n"
    "            float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);\n"
    "            float p = exp(dot - m_new);\n"
    "            l_run = l_run * alpha + p;\n"
    "            o0 = fma(o0, alpha, p * (float)v_base[row_off + c0]);\n"
    "            o1 = fma(o1, alpha, p * (float)v_base[row_off + c0 + 1u]);\n"
    "            m_run = m_new;\n"
    "        }\n"
    "        if (lane == 0u) {\n"
    "            sg_m[sg_id] = m_run;\n"
    "            sg_l[sg_id] = l_run;\n"
    "        }\n"
    "        float keep = (l_run > 0.0f) ? 1.0f : 0.0f;\n"
    "        sg_o[sg_id][c0] = o0 * keep;\n"
    "        sg_o[sg_id][c0 + 1u] = o1 * keep;\n"
    "    } else if (head_dim == 128u) {\n"
    "        uint c0 = lane << 2;\n"
    "        float4 qv = *(device const float4 *)(q_ptr + c0);\n"
    "        float4 ov = float4(0.0f);\n"
    "        float m_run = -INFINITY;\n"
    "        float l_run = 0.0f;\n"
    "        for (int kp = (int)sg_id; kp <= max_k; kp += 8) {\n"
    "            ulong row_off = (ulong)kp * kv_dim;\n"
    "            float4 kv = zl_fa_ld4(k_base + row_off + c0);\n"
    "            float dv = simd_sum(dot(qv, kv)) * scale;\n"
    "            float m_new = max(m_run, dv);\n"
    "            float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);\n"
    "            float p = exp(dv - m_new);\n"
    "            l_run = l_run * alpha + p;\n"
    "            ov = fma(ov, alpha, p * zl_fa_ld4(v_base + row_off + c0));\n"
    "            m_run = m_new;\n"
    "        }\n"
    "        if (lane == 0u) {\n"
    "            sg_m[sg_id] = m_run;\n"
    "            sg_l[sg_id] = l_run;\n"
    "        }\n"
    "        float keep = (l_run > 0.0f) ? 1.0f : 0.0f;\n"
    "        *(threadgroup float4 *)(&sg_o[sg_id][c0]) = ov * keep;\n"
    "    } else {\n"
    "        uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;\n"
    "        float q0 = (d0 < head_dim) ? q_ptr[d0] : 0.0f;\n"
    "        float q1 = (d1 < head_dim) ? q_ptr[d1] : 0.0f;\n"
    "        float q2 = (d2 < head_dim) ? q_ptr[d2] : 0.0f;\n"
    "        float q3 = (d3 < head_dim) ? q_ptr[d3] : 0.0f;\n"
    "        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
    "        float m_run = -INFINITY;\n"
    "        float l_run = 0.0f;\n"
    "        for (int kp = (int)sg_id; kp <= max_k; kp += 8) {\n"
    "            ulong row_off = (ulong)kp * kv_dim;\n"
    "            float k0 = (d0 < head_dim) ? (float)k_base[row_off + d0] : 0.0f;\n"
    "            float k1 = (d1 < head_dim) ? (float)k_base[row_off + d1] : 0.0f;\n"
    "            float k2 = (d2 < head_dim) ? (float)k_base[row_off + d2] : 0.0f;\n"
    "            float k3 = (d3 < head_dim) ? (float)k_base[row_off + d3] : 0.0f;\n"
    "            float partial = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));\n"
    "            float dot = simd_sum(partial) * scale;\n"
    "            float m_new = max(m_run, dot);\n"
    "            float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);\n"
    "            float p = exp(dot - m_new);\n"
    "            l_run = l_run * alpha + p;\n"
    "            if (d0 < head_dim) o0 = fma(o0, alpha, p * (float)v_base[row_off + d0]);\n"
    "            if (d1 < head_dim) o1 = fma(o1, alpha, p * (float)v_base[row_off + d1]);\n"
    "            if (d2 < head_dim) o2 = fma(o2, alpha, p * (float)v_base[row_off + d2]);\n"
    "            if (d3 < head_dim) o3 = fma(o3, alpha, p * (float)v_base[row_off + d3]);\n"
    "            m_run = m_new;\n"
    "        }\n"
    "        if (lane == 0u) {\n"
    "            sg_m[sg_id] = m_run;\n"
    "            sg_l[sg_id] = l_run;\n"
    "        }\n"
    "        float keep = (l_run > 0.0f) ? 1.0f : 0.0f;\n"
    "        if (d0 < head_dim) sg_o[sg_id][d0] = o0 * keep;\n"
    "        if (d1 < head_dim) sg_o[sg_id][d1] = o1 * keep;\n"
    "        if (d2 < head_dim) sg_o[sg_id][d2] = o2 * keep;\n"
    "        if (d3 < head_dim) sg_o[sg_id][d3] = o3 * keep;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m_glob = -INFINITY;\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            if (sg_l[s] > 0.0f) m_glob = max(m_glob, sg_m[s]);\n"
    "        }\n"
    "        float w[8];\n"
    "        float denom = 0.0f;\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            float ws = (sg_l[s] > 0.0f) ? exp(sg_m[s] - m_glob) : 0.0f;\n"
    "            w[s] = ws;\n"
    "            denom += sg_l[s] * ws;\n"
    "        }\n"
    "        float inv_den = (denom > 0.0f) ? (1.0f / denom) : 0.0f;\n"
    "        for (uint c = lane; c < head_dim; c += 32u) {\n"
    "            float acc = 0.0f;\n"
    "            for (uint s = 0u; s < 8u; s++) {\n"
    "                acc = fma(sg_o[s][c], w[s], acc);\n"
    "            }\n"
    "            o_dst[c] = (half)(acc * inv_den);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "template <typename KV>\n"
    "static inline void zl_flash_attn_gqa_impl_gen(\n"
    "    device const float *Q,\n"
    "    device const KV *K,\n"
    "    device const KV *V,\n"
    "    device half *Out,\n"
    "    constant uint *d,\n"
    "    uint tgid,\n"
    "    uint sg_id,\n"
    "    uint lane)\n"
    "{\n"
    "    uint seq_len = d[0], kv_len = d[1], pos_off = d[2];\n"
    "    uint n_heads = d[3], n_kv_heads = d[4], head_dim = d[5];\n"
    "    uint out_off = d[6], q_off = d[7], kv_layer_off = d[8];\n"
    "    uint q_pos = tgid / n_heads;\n"
    "    uint head = tgid - q_pos * n_heads;\n"
    "    if (q_pos >= seq_len || sg_id != 0u) return;\n"
    "    uint kv_group = n_heads / n_kv_heads;\n"
    "    uint kv_head = head / kv_group;\n"
    "    uint d_model = n_heads * head_dim;\n"
    "    uint kv_dim = n_kv_heads * head_dim;\n"
    "    int max_k = min((int)kv_len - 1, (int)pos_off + (int)q_pos);\n"
    "    device half *o_dst = Out + out_off + (ulong)q_pos * d_model + head * head_dim;\n"
    "    if (max_k < 0) {\n"
    "        for (uint c = lane; c < head_dim; c += 32u) o_dst[c] = (half)0.0f;\n"
    "        return;\n"
    "    }\n"
    "    float scale = rsqrt((float)head_dim);\n"
    "    device const float *q_ptr = Q + q_off + (ulong)q_pos * d_model + head * head_dim;\n"
    "    device const KV *k_base = K + kv_layer_off + kv_head * head_dim;\n"
    "    device const KV *v_base = V + kv_layer_off + kv_head * head_dim;\n"
    "    float m_run = -INFINITY;\n"
    "    float l_run = 0.0f;\n"
    "    for (int kp = 0; kp <= max_k; kp++) {\n"
    "        ulong row_off = (ulong)kp * kv_dim;\n"
    "        float partial = 0.0f;\n"
    "        for (uint c = lane; c < head_dim; c += 32u) {\n"
    "            partial = fma(q_ptr[c], (float)k_base[row_off + c], partial);\n"
    "        }\n"
    "        float dot = simd_sum(partial) * scale;\n"
    "        float m_new = max(m_run, dot);\n"
    "        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);\n"
    "        float p = exp(dot - m_new);\n"
    "        l_run = l_run * alpha + p;\n"
    "        m_run = m_new;\n"
    "    }\n"
    "    float inv_den = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;\n"
    "    for (uint c = lane; c < head_dim; c += 32u) {\n"
    "        float acc = 0.0f;\n"
    "        for (int kp = 0; kp <= max_k; kp++) {\n"
    "            ulong row_off = (ulong)kp * kv_dim;\n"
    "            float partial = 0.0f;\n"
    "            for (uint j = lane; j < head_dim; j += 32u) {\n"
    "                partial = fma(q_ptr[j], (float)k_base[row_off + j], partial);\n"
    "            }\n"
    "            float dot = simd_sum(partial) * scale;\n"
    "            acc = fma(exp(dot - m_run), (float)v_base[row_off + c], acc);\n"
    "        }\n"
    "        o_dst[c] = (half)(acc * inv_den);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_flash_attn_gqa_f32kv(\n"
    "    device const float *Q [[buffer(0)]],\n"
    "    device const float *K [[buffer(1)]],\n"
    "    device const float *V [[buffer(2)]],\n"
    "    device half *Out [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float sg_m[8];\n"
    "    threadgroup float sg_l[8];\n"
    "    threadgroup float sg_o[8][128];\n"
    "    zl_flash_attn_gqa_impl_128(Q, K, V, Out, d, tgid, sg_id, lane, sg_m, sg_l, sg_o);\n"
    "}\n"
    "\n"
    "kernel void zl_flash_attn_gqa_f16kv(\n"
    "    device const float *Q [[buffer(0)]],\n"
    "    device const half *K [[buffer(1)]],\n"
    "    device const half *V [[buffer(2)]],\n"
    "    device half *Out [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float sg_m[8];\n"
    "    threadgroup float sg_l[8];\n"
    "    threadgroup float sg_o[8][128];\n"
    "    zl_flash_attn_gqa_impl_128(Q, K, V, Out, d, tgid, sg_id, lane, sg_m, sg_l, sg_o);\n"
    "}\n"
    "\n"
    "kernel void zl_flash_attn_gqa_f32kv_gen(\n"
    "    device const float *Q [[buffer(0)]],\n"
    "    device const float *K [[buffer(1)]],\n"
    "    device const float *V [[buffer(2)]],\n"
    "    device half *Out [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]) {\n"
    "    zl_flash_attn_gqa_impl_gen(Q, K, V, Out, d, tgid, sg_id, lane);\n"
    "}\n"
    "\n"
    "kernel void zl_flash_attn_gqa_f16kv_gen(\n"
    "    device const float *Q [[buffer(0)]],\n"
    "    device const half *K [[buffer(1)]],\n"
    "    device const half *V [[buffer(2)]],\n"
    "    device half *Out [[buffer(3)]],\n"
    "    constant uint *d [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]]) {\n"
    "    zl_flash_attn_gqa_impl_gen(Q, K, V, Out, d, tgid, sg_id, lane);\n"
    "}\n";

static void zelo_gpu_flash_attn_dispatch(
    const char *op_name,
    int kv_is_f16,
    void *out_f16_ptr, int64_t out_len, int64_t out_off,
    void *q_f32_ptr,   int64_t q_len,   int64_t q_off,
    void *k_ptr,       int64_t k_len,
    void *v_ptr,       int64_t v_len,
    int64_t kv_layer_off,
    int64_t seq_len,
    int64_t kv_len,
    int64_t pos_offset,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim
) {
    if (seq_len <= 0 || kv_len <= 0 || pos_offset < 0 ||
        n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || head_dim <= 0) {
        zelo_gpu_bounds_trap(op_name, seq_len, kv_len);
    }
    if (seq_len > kv_len || pos_offset > kv_len - seq_len) {
        zelo_gpu_bounds_trap(op_name, pos_offset + seq_len, kv_len);
    }
    if (n_heads > INT32_MAX / head_dim || n_kv_heads > INT32_MAX / head_dim) {
        zelo_gpu_bounds_trap(op_name, n_heads, head_dim);
    }
    int64_t d_model = n_heads * head_dim;
    int64_t kv_dim = n_kv_heads * head_dim;
    if (seq_len > UINT32_MAX / n_heads) {
        zelo_gpu_bounds_trap(op_name, seq_len, n_heads);
    }
    size_t kv_elem_bytes = kv_is_f16 ? 2u : 4u;
    (void)zelo_check_gpu_slice(op_name, out_f16_ptr, out_len, out_off, seq_len, d_model, 2, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice(op_name, q_f32_ptr,   q_len,   q_off,   seq_len, d_model, 4, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice(op_name, k_ptr,       k_len,   kv_layer_off, kv_len, kv_dim, kv_elem_bytes, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice(op_name, v_ptr,       v_len,   kv_layer_off, kv_len, kv_dim, kv_elem_bytes, UINT32_MAX, INT32_MAX);
    size_t out_bytes = (size_t)out_len * 2u;
    size_t q_bytes   = (size_t)q_len * 4u;
    size_t k_bytes   = (size_t)k_len * kv_elem_bytes;
    size_t v_bytes   = (size_t)v_len * kv_elem_bytes;

    uint32_t dims[9] = {
        (uint32_t)seq_len, (uint32_t)kv_len, (uint32_t)pos_offset,
        (uint32_t)n_heads, (uint32_t)n_kv_heads, (uint32_t)head_dim,
        (uint32_t)out_off, (uint32_t)q_off, (uint32_t)kv_layer_off
    };

    const char *kname = (head_dim <= 128)
        ? (kv_is_f16 ? "zl_flash_attn_gqa_f16kv" : "zl_flash_attn_gqa_f32kv")
        : (kv_is_f16 ? "zl_flash_attn_gqa_f16kv_gen" : "zl_flash_attn_gqa_f32kv_gen");

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[4] = { q_f32_ptr, k_ptr, v_ptr, out_f16_ptr };
    size_t batch_lens[4] = { q_bytes, k_bytes, v_bytes, out_bytes };
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (batch_ptrs[j] == batch_ptrs[i] && batch_lens[j] > batch_lens[i]) {
                batch_lens[i] = batch_lens[j];
            }
        }
    }
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 4);

    id<MTLBuffer> bufQ = zelo_wrap_buffer_locked(batch_ptrs[0], batch_lens[0], 0);
    id<MTLBuffer> bufK = zelo_wrap_buffer_locked(batch_ptrs[1], batch_lens[1], 0);
    id<MTLBuffer> bufV = zelo_wrap_buffer_locked(batch_ptrs[2], batch_lens[2], 0);
    id<MTLBuffer> bufO = zelo_wrap_buffer_locked(batch_ptrs[3], batch_lens[3], 1);
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_FLASH_ATTN_MSL, kname);
    zelo_ensure_encoder_locked();
    zelo_enc_set_pso_locked(pso);
    zelo_enc_set_buf_locked(bufQ, 0);
    zelo_enc_set_buf_locked(bufK, 1);
    zelo_enc_set_buf_locked(bufV, 2);
    zelo_enc_set_buf_locked(bufO, 3);
    zelo_enc_set_bytes_locked(dims, sizeof(dims), 4);
    NSUInteger groups = (NSUInteger)((uint64_t)seq_len * (uint64_t)n_heads);
    [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_flash_attn_f16kv(
    void *out_f16_ptr, int64_t out_len, int64_t out_off,
    void *q_f32_ptr,   int64_t q_len,   int64_t q_off,
    void *k_f16_ptr,   int64_t k_len,
    void *v_f16_ptr,   int64_t v_len,
    int64_t kv_layer_off, int64_t seq_len, int64_t kv_len, int64_t pos_offset,
    int64_t n_heads, int64_t n_kv_heads, int64_t head_dim
) {
    zelo_gpu_flash_attn_dispatch(
        "gpu_flash_attn_f16kv", 1,
        out_f16_ptr, out_len, out_off,
        q_f32_ptr, q_len, q_off,
        k_f16_ptr, k_len,
        v_f16_ptr, v_len,
        kv_layer_off, seq_len, kv_len, pos_offset, n_heads, n_kv_heads, head_dim
    );
}

void zelo_gpu_flash_attn_f32kv(
    void *out_f16_ptr, int64_t out_len, int64_t out_off,
    void *q_f32_ptr,   int64_t q_len,   int64_t q_off,
    void *k_f32_ptr,   int64_t k_len,
    void *v_f32_ptr,   int64_t v_len,
    int64_t kv_layer_off, int64_t seq_len, int64_t kv_len, int64_t pos_offset,
    int64_t n_heads, int64_t n_kv_heads, int64_t head_dim
) {
    zelo_gpu_flash_attn_dispatch(
        "gpu_flash_attn_f32kv", 0,
        out_f16_ptr, out_len, out_off,
        q_f32_ptr, q_len, q_off,
        k_f32_ptr, k_len,
        v_f32_ptr, v_len,
        kv_layer_off, seq_len, kv_len, pos_offset, n_heads, n_kv_heads, head_dim
    );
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

// ---------------------------------------------------------------------------
// Zero-Requantization Native GGUF Dequant-to-FP16 & High-Occupancy GEMV (M==1)
// ---------------------------------------------------------------------------
// CRITICAL ALIGNMENT RULE:
// Q4_0 (18B), Q5_0 (22B), Q8_0 (34B), and Q6_K (210B) are only 2-byte aligned.
// Never cast non-4B-aligned block offsets to uchar4*, char4*, or uint*.
// Use byte loads, packed_uchar4/packed_char4, or ushort/half (alignof == 2).
static const char *ZELO_GGUF_MSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct GgufParams {\n"
    "    ulong w_byte_off;\n"
    "    uint K;\n"
    "    uint bpr;\n"
    "    uint N;\n"
    "    uint c_off;\n"
    "    uint a_off;\n"
    "    uint row_bytes;\n"
    "};\n"
    "\n"
    "struct GgufMulti3Params {\n"
    "    ulong w_off[3];\n"
    "    uint row_bytes[3];\n"
    "    uint n_end[3];\n"
    "    uint type[3];\n"
    "    uint bpr[3];\n"
    "    uint K;\n"
    "    uint c_off;\n"
    "    uint a_off;\n"
    "};\n"
    "\n"
    "static inline void zl_get_scale_min_k4(uint j, device const uchar *q, thread uchar &d, thread uchar &m) {\n"
    "    if (j < 4u) {\n"
    "        d = q[j] & 63u;\n"
    "        m = q[j + 4u] & 63u;\n"
    "    } else {\n"
    "        d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);\n"
    "        m = (q[j + 4u] >> 4)    | ((q[j]      >> 6) << 4);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void zl_get_scale_min_k4_pair(uint il, device const uchar *q, thread uchar &sl, thread uchar &ml, thread uchar &sh, thread uchar &mh) {\n"
    "    device const ushort *qs = (device const ushort *)q;\n"
    "    if (il < 2u) {\n"
    "        ushort sv = qs[il];\n"
    "        ushort mv = qs[il + 2u];\n"
    "        sl = (uchar)(sv & 63u);       sh = (uchar)((sv >> 8) & 63u);\n"
    "        ml = (uchar)(mv & 63u);       mh = (uchar)((mv >> 8) & 63u);\n"
    "    } else {\n"
    "        uint i2 = il - 2u;\n"
    "        ushort hi = qs[i2 + 4u];\n"
    "        ushort s0 = qs[i2];\n"
    "        ushort m0 = qs[i2 + 2u];\n"
    "        sl = (uchar)((hi & 0x0Fu) | (((s0 >> 6) & 3u) << 4));\n"
    "        ml = (uchar)(((hi >> 4) & 0x0Fu) | (((m0 >> 6) & 3u) << 4));\n"
    "        sh = (uchar)(((hi >> 8) & 0x0Fu) | (((s0 >> 14) & 3u) << 4));\n"
    "        mh = (uchar)(((hi >> 12) & 0x0Fu) | (((m0 >> 14) & 3u) << 4));\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float zl_bf16_to_f32(ushort b) {\n"
    "    return as_type<float>((uint)b << 16);\n"
    "}\n"
    "\n"
    "static inline uchar4 zl_ld_u8x4_align2(device const uchar *p) {\n"
    "    device const ushort *u = (device const ushort *)p;\n"
    "    return as_type<uchar4>((uint)u[0] | ((uint)u[1] << 16));\n"
    "}\n"
    "\n"
    "static inline char4 zl_ld_s8x4_align2(device const char *p) {\n"
    "    device const ushort *u = (device const ushort *)p;\n"
    "    return as_type<char4>((uint)u[0] | ((uint)u[1] << 16));\n"
    "}\n"
    "\n"
    "// --- Alignment-safe zero-division 2D dequant-to-FP16 kernels: grid=(bpr, nc) ---\n"
    "kernel void zl_dequant_gguf_bf16_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const ushort *src = (device const ushort *)(W + p.w_byte_off + (ulong)gid.y * p.row_bytes);\n"
    "    B[(ulong)gid.y * p.K + gid.x] = (half)zl_bf16_to_f32(src[gid.x]);\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q4_0_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 18u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    device const uchar *qs = bp + 2u;\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 32u;\n"
    "    for (uint j = 0u; j < 16u; j++) {\n"
    "        uchar qv = qs[j];\n"
    "        dst[j]       = (half)(d * ((float)(qv & 0x0Fu) - 8.0f));\n"
    "        dst[j + 16u] = (half)(d * ((float)(qv >> 4)    - 8.0f));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q4_1_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 20u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float m = (float)(*(device const half *)(bp + 2u));\n"
    "    device const uchar *qs = bp + 4u;\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 32u;\n"
    "    for (uint j = 0u; j < 16u; j++) {\n"
    "        uchar qv = qs[j];\n"
    "        dst[j]       = (half)(d * (float)(qv & 0x0Fu) + m);\n"
    "        dst[j + 16u] = (half)(d * (float)(qv >> 4)    + m);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q5_0_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 22u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    uint qh = (uint)(*(device const ushort *)(bp + 2u)) | ((uint)(*(device const ushort *)(bp + 4u)) << 16);\n"
    "    device const uchar *qs = bp + 6u;\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 32u;\n"
    "    for (uint j = 0u; j < 16u; j++) {\n"
    "        uchar qv = qs[j];\n"
    "        uint xh0 = ((qh >> j) << 4) & 0x10u;\n"
    "        uint xh1 = (qh >> (j + 12u)) & 0x10u;\n"
    "        int x0 = (int)((qv & 0x0Fu) | xh0) - 16;\n"
    "        int x1 = (int)((qv >> 4)    | xh1) - 16;\n"
    "        dst[j]       = (half)(d * (float)x0);\n"
    "        dst[j + 16u] = (half)(d * (float)x1);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q5_1_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 24u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float m = (float)(*(device const half *)(bp + 2u));\n"
    "    uint qh = (uint)(*(device const ushort *)(bp + 4u)) | ((uint)(*(device const ushort *)(bp + 6u)) << 16);\n"
    "    device const uchar *qs = bp + 8u;\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 32u;\n"
    "    for (uint j = 0u; j < 16u; j++) {\n"
    "        uchar qv = qs[j];\n"
    "        uint xh0 = ((qh >> j) << 4) & 0x10u;\n"
    "        uint xh1 = (qh >> (j + 12u)) & 0x10u;\n"
    "        uint x0 = (qv & 0x0Fu) | xh0;\n"
    "        uint x1 = (qv >> 4)    | xh1;\n"
    "        dst[j]       = (half)(d * (float)x0 + m);\n"
    "        dst[j + 16u] = (half)(d * (float)x1 + m);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q8_0_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 34u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    device const char *qs = (device const char *)(bp + 2u);\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 32u;\n"
    "    for (uint j = 0u; j < 32u; j += 4u) {\n"
    "        packed_char4 qv = *(device const packed_char4 *)(qs + j);\n"
    "        dst[j + 0u] = (half)((float)qv.x * d);\n"
    "        dst[j + 1u] = (half)((float)qv.y * d);\n"
    "        dst[j + 2u] = (half)((float)qv.z * d);\n"
    "        dst[j + 3u] = (half)((float)qv.w * d);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q4_k_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 144u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float dmin = (float)(*(device const half *)(bp + 2u));\n"
    "    device const uchar *scales = bp + 4u;\n"
    "    device const uchar *qs = bp + 16u;\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 256u;\n"
    "    for (uint il = 0u; il < 4u; il++) {\n"
    "        uchar sc0, m0, sc1, m1;\n"
    "        zl_get_scale_min_k4(il * 2u, scales, sc0, m0);\n"
    "        zl_get_scale_min_k4(il * 2u + 1u, scales, sc1, m1);\n"
    "        float d1 = d * (float)sc0, mm1 = dmin * (float)m0;\n"
    "        float d2 = d * (float)sc1, mm2 = dmin * (float)m1;\n"
    "        device const uchar *q = qs + il * 32u;\n"
    "        device half *y = dst + il * 64u;\n"
    "        for (uint l = 0u; l < 32u; l++) {\n"
    "            uchar qv = q[l];\n"
    "            y[l]       = (half)(d1 * (float)(qv & 0x0Fu) - mm1);\n"
    "            y[l + 32u] = (half)(d2 * (float)(qv >> 4)    - mm2);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q5_k_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 176u;\n"
    "    float d = (float)(*(device const half *)bp);\n"
    "    float dmin = (float)(*(device const half *)(bp + 2u));\n"
    "    device const uchar *scales = bp + 4u;\n"
    "    device const uchar *qh = bp + 16u;\n"
    "    device const uchar *qs = bp + 48u;\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 256u;\n"
    "    for (uint il = 0u; il < 4u; il++) {\n"
    "        uchar sc0, m0, sc1, m1;\n"
    "        zl_get_scale_min_k4(il * 2u, scales, sc0, m0);\n"
    "        zl_get_scale_min_k4(il * 2u + 1u, scales, sc1, m1);\n"
    "        float d1 = d * (float)sc0, mm1 = dmin * (float)m0;\n"
    "        float d2 = d * (float)sc1, mm2 = dmin * (float)m1;\n"
    "        uchar u1 = (uchar)(1u << (il * 2u));\n"
    "        uchar u2 = (uchar)(2u << (il * 2u));\n"
    "        device const uchar *q = qs + il * 32u;\n"
    "        device half *y = dst + il * 64u;\n"
    "        for (uint l = 0u; l < 32u; l++) {\n"
    "            uchar qv = q[l];\n"
    "            uchar hb = qh[l];\n"
    "            float q0 = (float)((qv & 0x0Fu) + ((hb & u1) ? 16u : 0u));\n"
    "            float q1 = (float)((qv >> 4)    + ((hb & u2) ? 16u : 0u));\n"
    "            y[l]       = (half)(d1 * q0 - mm1);\n"
    "            y[l + 32u] = (half)(d2 * q1 - mm2);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_dequant_gguf_q6_k_to_f16(\n"
    "    device const uchar *W [[buffer(0)]],\n"
    "    device half *B [[buffer(1)]],\n"
    "    constant GgufParams &p [[buffer(2)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.x >= p.bpr || gid.y >= p.N) return;\n"
    "    device const uchar *bp = W + p.w_byte_off + (ulong)gid.y * p.row_bytes + (ulong)gid.x * 210u;\n"
    "    device const uchar *ql = bp;\n"
    "    device const uchar *qh = bp + 128u;\n"
    "    device const char *sc = (device const char *)(bp + 192u);\n"
    "    float d = (float)(*(device const half *)(bp + 208u));\n"
    "    device half *dst = B + (ulong)gid.y * p.K + (ulong)gid.x * 256u;\n"
    "    for (uint n = 0u; n < 2u; n++) {\n"
    "        device const uchar *qlp = ql + n * 64u;\n"
    "        device const uchar *qhp = qh + n * 32u;\n"
    "        device const char *scp = sc + n * 8u;\n"
    "        device half *y = dst + n * 128u;\n"
    "        for (uint l = 0u; l < 32u; l++) {\n"
    "            uint is = l >> 4;\n"
    "            uchar h = qhp[l];\n"
    "            uchar l0 = qlp[l];\n"
    "            uchar l1 = qlp[l + 32u];\n"
    "            int q1 = (int)((l0 & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;\n"
    "            int q2 = (int)((l1 & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;\n"
    "            int q3 = (int)((l0 >> 4)    | (((h >> 4) & 3u) << 4)) - 32;\n"
    "            int q4 = (int)((l1 >> 4)    | (((h >> 6) & 3u) << 4)) - 32;\n"
    "            y[l +  0u] = (half)(d * (float)scp[is + 0u] * (float)q1);\n"
    "            y[l + 32u] = (half)(d * (float)scp[is + 2u] * (float)q2);\n"
    "            y[l + 64u] = (half)(d * (float)scp[is + 4u] * (float)q3);\n"
    "            y[l + 96u] = (half)(d * (float)scp[is + 6u] * (float)q4);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// --- Zero-TG-SRAM, barrier-free, coalesced L1-cached GEMV (M==1) ---\n"
    "#define ZL_GGUF_GEMV_NR2_PROLOGUE \\\n"
    "    device const half *ag = A + p.a_off; \\\n"
    "    uint row0 = (tgid * 4u + sg_id) * 2u; \\\n"
    "    if (row0 >= p.N) return; \\\n"
    "    bool has_r1 = (row0 + 1u < p.N); \\\n"
    "    device const uchar *w0 = W + p.w_byte_off + (ulong)row0 * p.row_bytes; \\\n"
    "    device const uchar *w1 = has_r1 ? (w0 + p.row_bytes) : w0; \\\n"
    "    float acc0 = 0.0f, acc1 = 0.0f;\n"
    "\n"
    "#define ZL_GGUF_GEMV_NR2_EPILOGUE \\\n"
    "    acc0 = simd_sum(acc0); \\\n"
    "    acc1 = simd_sum(acc1); \\\n"
    "    if (lane == 0u) { \\\n"
    "        C[p.c_off + row0] = acc0; \\\n"
    "        if (has_r1) C[p.c_off + row0 + 1u] = acc1; \\\n"
    "    }\n"
    "\n"
    "kernel void zl_gemv_gguf_f16(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    device const half *ag = A + p.a_off;\n"
    "    uint row0 = (tgid * 4u + sg_id) * 4u;\n"
    "    if (row0 >= p.N) return;\n"
    "    bool h1 = (row0 + 1u < p.N), h2 = (row0 + 2u < p.N), h3 = (row0 + 3u < p.N);\n"
    "    device const half *r0 = (device const half *)(W + p.w_byte_off + (ulong)row0 * p.row_bytes);\n"
    "    device const half *r1 = h1 ? (r0 + p.K) : r0;\n"
    "    device const half *r2 = h2 ? (r1 + p.K) : r0;\n"
    "    device const half *r3 = h3 ? (r2 + p.K) : r0;\n"
    "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "    uint k4 = p.K & ~3u;\n"
    "    for (uint k = lane * 4u; k < k4; k += 128u) {\n"
    "        float4 av = float4(*(device const packed_half4 *)(ag + k));\n"
    "        acc0 += dot(av, float4(*(device const packed_half4 *)(r0 + k)));\n"
    "        if (h1) acc1 += dot(av, float4(*(device const packed_half4 *)(r1 + k)));\n"
    "        if (h2) acc2 += dot(av, float4(*(device const packed_half4 *)(r2 + k)));\n"
    "        if (h3) acc3 += dot(av, float4(*(device const packed_half4 *)(r3 + k)));\n"
    "    }\n"
    "    for (uint k = k4 + lane; k < p.K; k += 32u) {\n"
    "        float av = (float)ag[k];\n"
    "        acc0 = fma(av, (float)r0[k], acc0);\n"
    "        if (h1) acc1 = fma(av, (float)r1[k], acc1);\n"
    "        if (h2) acc2 = fma(av, (float)r2[k], acc2);\n"
    "        if (h3) acc3 = fma(av, (float)r3[k], acc3);\n"
    "    }\n"
    "    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);\n"
    "    if (lane == 0u) {\n"
    "        C[p.c_off + row0] = acc0;\n"
    "        if (h1) C[p.c_off + row0 + 1u] = acc1;\n"
    "        if (h2) C[p.c_off + row0 + 2u] = acc2;\n"
    "        if (h3) C[p.c_off + row0 + 3u] = acc3;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_bf16(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    device const half *ag = A + p.a_off;\n"
    "    uint row0 = (tgid * 4u + sg_id) * 4u;\n"
    "    if (row0 >= p.N) return;\n"
    "    bool h1 = (row0 + 1u < p.N), h2 = (row0 + 2u < p.N), h3 = (row0 + 3u < p.N);\n"
    "    device const ushort *r0 = (device const ushort *)(W + p.w_byte_off + (ulong)row0 * p.row_bytes);\n"
    "    device const ushort *r1 = h1 ? (r0 + p.K) : r0;\n"
    "    device const ushort *r2 = h2 ? (r1 + p.K) : r0;\n"
    "    device const ushort *r3 = h3 ? (r2 + p.K) : r0;\n"
    "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "    uint k4 = p.K & ~3u;\n"
    "    for (uint k = lane * 4u; k < k4; k += 128u) {\n"
    "        float4 av = float4(*(device const packed_half4 *)(ag + k));\n"
    "        packed_ushort4 b0 = *(device const packed_ushort4 *)(r0 + k);\n"
    "        acc0 += dot(av, float4(zl_bf16_to_f32(b0.x), zl_bf16_to_f32(b0.y), zl_bf16_to_f32(b0.z), zl_bf16_to_f32(b0.w)));\n"
    "        if (h1) { packed_ushort4 b1 = *(device const packed_ushort4 *)(r1 + k); acc1 += dot(av, float4(zl_bf16_to_f32(b1.x), zl_bf16_to_f32(b1.y), zl_bf16_to_f32(b1.z), zl_bf16_to_f32(b1.w))); }\n"
    "        if (h2) { packed_ushort4 b2 = *(device const packed_ushort4 *)(r2 + k); acc2 += dot(av, float4(zl_bf16_to_f32(b2.x), zl_bf16_to_f32(b2.y), zl_bf16_to_f32(b2.z), zl_bf16_to_f32(b2.w))); }\n"
    "        if (h3) { packed_ushort4 b3 = *(device const packed_ushort4 *)(r3 + k); acc3 += dot(av, float4(zl_bf16_to_f32(b3.x), zl_bf16_to_f32(b3.y), zl_bf16_to_f32(b3.z), zl_bf16_to_f32(b3.w))); }\n"
    "    }\n"
    "    for (uint k = k4 + lane; k < p.K; k += 32u) {\n"
    "        float av = (float)ag[k];\n"
    "        acc0 = fma(av, zl_bf16_to_f32(r0[k]), acc0);\n"
    "        if (h1) acc1 = fma(av, zl_bf16_to_f32(r1[k]), acc1);\n"
    "        if (h2) acc2 = fma(av, zl_bf16_to_f32(r2[k]), acc2);\n"
    "        if (h3) acc3 = fma(av, zl_bf16_to_f32(r3[k]), acc3);\n"
    "    }\n"
    "    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);\n"
    "    if (lane == 0u) {\n"
    "        C[p.c_off + row0] = acc0;\n"
    "        if (h1) C[p.c_off + row0 + 1u] = acc1;\n"
    "        if (h2) C[p.c_off + row0 + 2u] = acc2;\n"
    "        if (h3) C[p.c_off + row0 + 3u] = acc3;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q4_0(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 4 lanes/block (8 blocks/warp iter), coalesced packed_uchar4 + packed_half4, zero TG SRAM!\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 16u));\n"
    "        float asum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);\n"
    "        device const uchar *p0 = w0 + (ulong)b * 18u;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        uchar4 q0 = zl_ld_u8x4_align2(p0 + 2u + l0);\n"
    "        float4 lo0 = float4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu);\n"
    "        float4 hi0 = float4(q0.x >> 4,    q0.y >> 4,    q0.z >> 4,    q0.w >> 4);\n"
    "        acc0 = fma(d0, fma(-8.0f, asum, dot(a0, lo0) + dot(a1, hi0)), acc0);\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + (ulong)b * 18u;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            uchar4 q1 = zl_ld_u8x4_align2(p1 + 2u + l0);\n"
    "            float4 lo1 = float4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu);\n"
    "            float4 hi1 = float4(q1.x >> 4,    q1.y >> 4,    q1.z >> 4,    q1.w >> 4);\n"
    "            acc1 = fma(d1, fma(-8.0f, asum, dot(a0, lo1) + dot(a1, hi1)), acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q4_1(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 16u));\n"
    "        float asum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);\n"
    "        device const uchar *p0 = w0 + (ulong)b * 20u;\n"
    "        float d0 = (float)(*(device const half *)p0), m0 = (float)(*(device const half *)(p0 + 2u));\n"
    "        packed_uchar4 q0 = *(device const packed_uchar4 *)(p0 + 4u + l0);\n"
    "        float4 lo0 = float4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu);\n"
    "        float4 hi0 = float4(q0.x >> 4,    q0.y >> 4,    q0.z >> 4,    q0.w >> 4);\n"
    "        acc0 = fma(d0, dot(a0, lo0) + dot(a1, hi0), fma(m0, asum, acc0));\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + (ulong)b * 20u;\n"
    "            float d1 = (float)(*(device const half *)p1), m1 = (float)(*(device const half *)(p1 + 2u));\n"
    "            packed_uchar4 q1 = *(device const packed_uchar4 *)(p1 + 4u + l0);\n"
    "            float4 lo1 = float4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu);\n"
    "            float4 hi1 = float4(q1.x >> 4,    q1.y >> 4,    q1.z >> 4,    q1.w >> 4);\n"
    "            acc1 = fma(d1, dot(a0, lo1) + dot(a1, hi1), fma(m1, asum, acc1));\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q5_0(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 16u));\n"
    "        device const uchar *p0 = w0 + (ulong)b * 22u;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        uint qh0 = (uint)(*(device const ushort *)(p0 + 2u)) | ((uint)(*(device const ushort *)(p0 + 4u)) << 16);\n"
    "        packed_uchar4 q0 = *(device const packed_uchar4 *)(p0 + 6u + l0);\n"
    "        float4 lo0 = float4(\n"
    "            (int)((q0.x & 0x0Fu) | (((qh0 >> (l0 + 0u)) << 4) & 0x10u)) - 16,\n"
    "            (int)((q0.y & 0x0Fu) | (((qh0 >> (l0 + 1u)) << 4) & 0x10u)) - 16,\n"
    "            (int)((q0.z & 0x0Fu) | (((qh0 >> (l0 + 2u)) << 4) & 0x10u)) - 16,\n"
    "            (int)((q0.w & 0x0Fu) | (((qh0 >> (l0 + 3u)) << 4) & 0x10u)) - 16);\n"
    "        float4 hi0 = float4(\n"
    "            (int)((q0.x >> 4) | ((qh0 >> (l0 + 12u)) & 0x10u)) - 16,\n"
    "            (int)((q0.y >> 4) | ((qh0 >> (l0 + 13u)) & 0x10u)) - 16,\n"
    "            (int)((q0.z >> 4) | ((qh0 >> (l0 + 14u)) & 0x10u)) - 16,\n"
    "            (int)((q0.w >> 4) | ((qh0 >> (l0 + 15u)) & 0x10u)) - 16);\n"
    "        acc0 = fma(d0, dot(a0, lo0) + dot(a1, hi0), acc0);\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + (ulong)b * 22u;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            uint qh1 = (uint)(*(device const ushort *)(p1 + 2u)) | ((uint)(*(device const ushort *)(p1 + 4u)) << 16);\n"
    "            packed_uchar4 q1 = *(device const packed_uchar4 *)(p1 + 6u + l0);\n"
    "            float4 lo1 = float4(\n"
    "                (int)((q1.x & 0x0Fu) | (((qh1 >> (l0 + 0u)) << 4) & 0x10u)) - 16,\n"
    "                (int)((q1.y & 0x0Fu) | (((qh1 >> (l0 + 1u)) << 4) & 0x10u)) - 16,\n"
    "                (int)((q1.z & 0x0Fu) | (((qh1 >> (l0 + 2u)) << 4) & 0x10u)) - 16,\n"
    "                (int)((q1.w & 0x0Fu) | (((qh1 >> (l0 + 3u)) << 4) & 0x10u)) - 16);\n"
    "            float4 hi1 = float4(\n"
    "                (int)((q1.x >> 4) | ((qh1 >> (l0 + 12u)) & 0x10u)) - 16,\n"
    "                (int)((q1.y >> 4) | ((qh1 >> (l0 + 13u)) & 0x10u)) - 16,\n"
    "                (int)((q1.z >> 4) | ((qh1 >> (l0 + 14u)) & 0x10u)) - 16,\n"
    "                (int)((q1.w >> 4) | ((qh1 >> (l0 + 15u)) & 0x10u)) - 16);\n"
    "            acc1 = fma(d1, dot(a0, lo1) + dot(a1, hi1), acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q5_1(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 16u));\n"
    "        float asum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);\n"
    "        device const uchar *p0 = w0 + (ulong)b * 24u;\n"
    "        float d0 = (float)(*(device const half *)p0), m0 = (float)(*(device const half *)(p0 + 2u));\n"
    "        uint qh0 = (uint)(*(device const ushort *)(p0 + 4u)) | ((uint)(*(device const ushort *)(p0 + 6u)) << 16);\n"
    "        packed_uchar4 q0 = *(device const packed_uchar4 *)(p0 + 8u + l0);\n"
    "        float4 lo0 = float4(\n"
    "            (q0.x & 0x0Fu) | (((qh0 >> (l0 + 0u)) << 4) & 0x10u),\n"
    "            (q0.y & 0x0Fu) | (((qh0 >> (l0 + 1u)) << 4) & 0x10u),\n"
    "            (q0.z & 0x0Fu) | (((qh0 >> (l0 + 2u)) << 4) & 0x10u),\n"
    "            (q0.w & 0x0Fu) | (((qh0 >> (l0 + 3u)) << 4) & 0x10u));\n"
    "        float4 hi0 = float4(\n"
    "            (q0.x >> 4) | ((qh0 >> (l0 + 12u)) & 0x10u),\n"
    "            (q0.y >> 4) | ((qh0 >> (l0 + 13u)) & 0x10u),\n"
    "            (q0.z >> 4) | ((qh0 >> (l0 + 14u)) & 0x10u),\n"
    "            (q0.w >> 4) | ((qh0 >> (l0 + 15u)) & 0x10u));\n"
    "        acc0 = fma(d0, dot(a0, lo0) + dot(a1, hi0), fma(m0, asum, acc0));\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + (ulong)b * 24u;\n"
    "            float d1 = (float)(*(device const half *)p1), m1 = (float)(*(device const half *)(p1 + 2u));\n"
    "            uint qh1 = (uint)(*(device const ushort *)(p1 + 4u)) | ((uint)(*(device const ushort *)(p1 + 6u)) << 16);\n"
    "            packed_uchar4 q1 = *(device const packed_uchar4 *)(p1 + 8u + l0);\n"
    "            float4 lo1 = float4(\n"
    "                (q1.x & 0x0Fu) | (((qh1 >> (l0 + 0u)) << 4) & 0x10u),\n"
    "                (q1.y & 0x0Fu) | (((qh1 >> (l0 + 1u)) << 4) & 0x10u),\n"
    "                (q1.z & 0x0Fu) | (((qh1 >> (l0 + 2u)) << 4) & 0x10u),\n"
    "                (q1.w & 0x0Fu) | (((qh1 >> (l0 + 3u)) << 4) & 0x10u));\n"
    "            float4 hi1 = float4(\n"
    "                (q1.x >> 4) | ((qh1 >> (l0 + 12u)) & 0x10u),\n"
    "                (q1.y >> 4) | ((qh1 >> (l0 + 13u)) & 0x10u),\n"
    "                (q1.z >> 4) | ((qh1 >> (l0 + 14u)) & 0x10u),\n"
    "                (q1.w >> 4) | ((qh1 >> (l0 + 15u)) & 0x10u));\n"
    "            acc1 = fma(d1, dot(a0, lo1) + dot(a1, hi1), fma(m1, asum, acc1));\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q8_0(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 4 lanes/block (8 blocks/warp iter), 8 int8/lane via packed_char4 x 2, zero TG SRAM!\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 8u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 4u));\n"
    "        device const uchar *p0 = w0 + (ulong)b * 34u;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        packed_char4 q0a = *(device const packed_char4 *)(p0 + 2u + l0);\n"
    "        packed_char4 q0b = *(device const packed_char4 *)(p0 + 6u + l0);\n"
    "        acc0 = fma(d0, dot(a0, float4(q0a)) + dot(a1, float4(q0b)), acc0);\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + (ulong)b * 34u;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            packed_char4 q1a = *(device const packed_char4 *)(p1 + 2u + l0);\n"
    "            packed_char4 q1b = *(device const packed_char4 *)(p1 + 6u + l0);\n"
    "            acc1 = fma(d1, dot(a0, float4(q1a)) + dot(a1, float4(q1b)), acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q4_k(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint sub = lane & 15u;\n"
    "    uint il = sub >> 2;\n"
    "    uint l_start = (sub & 3u) * 8u;\n"
    "    for (uint b = lane >> 4; b < p.bpr; b += 2u) {\n"
    "        uint k_base = b * 256u + il * 64u + l_start;\n"
    "        device const uchar *bp0 = w0 + (ulong)b * 144u;\n"
    "        device const uchar *bp1 = w1 + (ulong)b * 144u;\n"
    "        float d0 = (float)(*(device const half *)bp0), dm0 = (float)(*(device const half *)(bp0 + 2u));\n"
    "        uchar s0l, m0l, s0h, m0h;\n"
    "        zl_get_scale_min_k4(il * 2u, bp0 + 4u, s0l, m0l);\n"
    "        zl_get_scale_min_k4(il * 2u + 1u, bp0 + 4u, s0h, m0h);\n"
    "        float d0l = d0 * (float)s0l, mm0l = dm0 * (float)m0l;\n"
    "        float d0h = d0 * (float)s0h, mm0h = dm0 * (float)m0h;\n"
    "        float d1l = 0.0f, mm1l = 0.0f, d1h = 0.0f, mm1h = 0.0f;\n"
    "        if (has_r1) {\n"
    "            half2 d1_2 = *(device const half2 *)bp1;\n"
    "            float d1 = (float)d1_2.x, dm1 = (float)d1_2.y;\n"
    "            uchar s1l, m1l, s1h, m1h;\n"
    "            zl_get_scale_min_k4(il * 2u, bp1 + 4u, s1l, m1l);\n"
    "            zl_get_scale_min_k4(il * 2u + 1u, bp1 + 4u, s1h, m1h);\n"
    "            d1l = d1 * (float)s1l; mm1l = dm1 * (float)m1l;\n"
    "            d1h = d1 * (float)s1h; mm1h = dm1 * (float)m1h;\n"
    "        }\n"
    "        device const uchar *qp0 = bp0 + 16u + il * 32u + l_start;\n"
    "        device const uchar *qp1 = bp1 + 16u + il * 32u + l_start;\n"
    "        float4 a0a = float4(*(device const packed_half4 *)(ag + k_base));\n"
    "        float4 a0b = float4(*(device const packed_half4 *)(ag + k_base + 4u));\n"
    "        float4 a1a = float4(*(device const packed_half4 *)(ag + k_base + 32u));\n"
    "        float4 a1b = float4(*(device const packed_half4 *)(ag + k_base + 36u));\n"
    "        float al = (a0a.x + a0a.y + a0a.z + a0a.w) + (a0b.x + a0b.y + a0b.z + a0b.w);\n"
    "        float ah = (a1a.x + a1a.y + a1a.z + a1a.w) + (a1b.x + a1b.y + a1b.z + a1b.w);\n"
    "        uint2 q0v = *(device const uint2 *)qp0;\n"
    "        uchar4 q0a = as_type<uchar4>(q0v.x), q0b = as_type<uchar4>(q0v.y);\n"
    "        float sl0 = dot(a0a, float4(q0a & 0x0Fu)) + dot(a0b, float4(q0b & 0x0Fu));\n"
    "        float sh0 = dot(a1a, float4(q0a >> 4))    + dot(a1b, float4(q0b >> 4));\n"
    "        acc0 = fma(d0l, sl0, fma(d0h, sh0, acc0)) - (mm0l * al + mm0h * ah);\n"
    "        if (has_r1) {\n"
    "            uint2 q1v = *(device const uint2 *)qp1;\n"
    "            uchar4 q1a = as_type<uchar4>(q1v.x), q1b = as_type<uchar4>(q1v.y);\n"
    "            float sl1 = dot(a0a, float4(q1a & 0x0Fu)) + dot(a0b, float4(q1b & 0x0Fu));\n"
    "            float sh1 = dot(a1a, float4(q1a >> 4))    + dot(a1b, float4(q1b >> 4));\n"
    "            acc1 = fma(d1l, sl1, fma(d1h, sh1, acc1)) - (mm1l * al + mm1h * ah);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q5_k(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint sub = lane & 7u;\n"
    "    uint il = sub >> 1;\n"
    "    uint l_start = (sub & 1u) * 16u;\n"
    "    uchar u1 = (uchar)(1u << (il * 2u));\n"
    "    uchar u2 = (uchar)(2u << (il * 2u));\n"
    "    for (uint b = lane >> 3; b < p.bpr; b += 4u) {\n"
    "        uint k_base = b * 256u + il * 64u + l_start;\n"
    "        device const uchar *bp0 = w0 + (ulong)b * 176u;\n"
    "        device const uchar *bp1 = w1 + (ulong)b * 176u;\n"
    "        float d0 = (float)(*(device const half *)bp0), dm0 = (float)(*(device const half *)(bp0 + 2u));\n"
    "        uchar s0l, m0l, s0h, m0h;\n"
    "        zl_get_scale_min_k4(il * 2u, bp0 + 4u, s0l, m0l);\n"
    "        zl_get_scale_min_k4(il * 2u + 1u, bp0 + 4u, s0h, m0h);\n"
    "        float d0l = d0 * (float)s0l, mm0l = dm0 * (float)m0l;\n"
    "        float d0h = d0 * (float)s0h, mm0h = dm0 * (float)m0h;\n"
    "        float d1l = 0.0f, mm1l = 0.0f, d1h = 0.0f, mm1h = 0.0f;\n"
    "        if (has_r1) {\n"
    "            float d1 = (float)(*(device const half *)bp1), dm1 = (float)(*(device const half *)(bp1 + 2u));\n"
    "            uchar s1l, m1l, s1h, m1h;\n"
    "            zl_get_scale_min_k4(il * 2u, bp1 + 4u, s1l, m1l);\n"
    "            zl_get_scale_min_k4(il * 2u + 1u, bp1 + 4u, s1h, m1h);\n"
    "            d1l = d1 * (float)s1l; mm1l = dm1 * (float)m1l;\n"
    "            d1h = d1 * (float)s1h; mm1h = dm1 * (float)m1h;\n"
    "        }\n"
    "        device const uchar *qh0 = bp0 + 16u + l_start;\n"
    "        device const uchar *qp0 = bp0 + 48u + il * 32u + l_start;\n"
    "        device const uchar *qh1 = bp1 + 16u + l_start;\n"
    "        device const uchar *qp1 = bp1 + 48u + il * 32u + l_start;\n"
    "        float sl0 = 0.0f, sh0 = 0.0f, sl1 = 0.0f, sh1 = 0.0f, al = 0.0f, ah = 0.0f;\n"
    "        for (uint l = 0u; l < 16u; l += 4u) {\n"
    "            float4 a0 = float4(*(device const packed_half4 *)(ag + k_base + l));\n"
    "            float4 a1 = float4(*(device const packed_half4 *)(ag + k_base + l + 32u));\n"
    "            al += a0.x + a0.y + a0.z + a0.w;\n"
    "            ah += a1.x + a1.y + a1.z + a1.w;\n"
    "            packed_uchar4 q0 = *(device const packed_uchar4 *)(qp0 + l);\n"
    "            uchar4 h0 = zl_ld_u8x4_align2(qh0 + l);\n"
    "            sl0 += dot(a0, float4((q0.x & 0x0Fu) + ((h0.x & u1) ? 16u : 0u), (q0.y & 0x0Fu) + ((h0.y & u1) ? 16u : 0u), (q0.z & 0x0Fu) + ((h0.z & u1) ? 16u : 0u), (q0.w & 0x0Fu) + ((h0.w & u1) ? 16u : 0u)));\n"
    "            sh0 += dot(a1, float4((q0.x >> 4) + ((h0.x & u2) ? 16u : 0u), (q0.y >> 4) + ((h0.y & u2) ? 16u : 0u), (q0.z >> 4) + ((h0.z & u2) ? 16u : 0u), (q0.w >> 4) + ((h0.w & u2) ? 16u : 0u)));\n"
    "            if (has_r1) {\n"
    "                packed_uchar4 q1 = *(device const packed_uchar4 *)(qp1 + l);\n"
    "                uchar4 h1 = zl_ld_u8x4_align2(qh1 + l);\n"
    "                sl1 += dot(a0, float4((q1.x & 0x0Fu) + ((h1.x & u1) ? 16u : 0u), (q1.y & 0x0Fu) + ((h1.y & u1) ? 16u : 0u), (q1.z & 0x0Fu) + ((h1.z & u1) ? 16u : 0u), (q1.w & 0x0Fu) + ((h1.w & u1) ? 16u : 0u)));\n"
    "                sh1 += dot(a1, float4((q1.x >> 4) + ((h1.x & u2) ? 16u : 0u), (q1.y >> 4) + ((h1.y & u2) ? 16u : 0u), (q1.z >> 4) + ((h1.z & u2) ? 16u : 0u), (q1.w >> 4) + ((h1.w & u2) ? 16u : 0u)));\n"
    "            }\n"
    "        }\n"
    "        acc0 = fma(d0l, sl0, fma(d0h, sh0, acc0)) - (mm0l * al + mm0h * ah);\n"
    "        if (has_r1) acc1 = fma(d1l, sl1, fma(d1h, sh1, acc1)) - (mm1l * al + mm1h * ah);\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q6_k(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR2_PROLOGUE\n"
    "    uint sub = lane & 15u;\n"
    "    uint n = sub >> 3;\n"
    "    uint l_start = (sub & 7u) * 4u;\n"
    "    uint is = l_start >> 4;\n"
    "    for (uint b = lane >> 4; b < p.bpr; b += 2u) {\n"
    "        uint k_base = b * 256u + n * 128u + l_start;\n"
    "        device const uchar *bp0 = w0 + (ulong)b * 210u;\n"
    "        device const uchar *bp1 = w1 + (ulong)b * 210u;\n"
    "        float d0 = (float)(*(device const half *)(bp0 + 208u));\n"
    "        float d1 = has_r1 ? (float)(*(device const half *)(bp1 + 208u)) : 0.0f;\n"
    "        device const uchar *ql0 = bp0 + n * 64u;\n"
    "        device const uchar *qh0 = bp0 + 128u + n * 32u;\n"
    "        device const char  *sc0 = (device const char *)(bp0 + 192u + n * 8u);\n"
    "        device const uchar *ql1 = bp1 + n * 64u;\n"
    "        device const uchar *qh1 = bp1 + 128u + n * 32u;\n"
    "        device const char  *sc1 = (device const char *)(bp1 + 192u + n * 8u);\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k_base +  0u));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k_base + 32u));\n"
    "        float4 a2 = float4(*(device const packed_half4 *)(ag + k_base + 64u));\n"
    "        float4 a3 = float4(*(device const packed_half4 *)(ag + k_base + 96u));\n"
    "        float asum0 = a0.x + a0.y + a0.z + a0.w;\n"
    "        float asum1 = a1.x + a1.y + a1.z + a1.w;\n"
    "        float asum2 = a2.x + a2.y + a2.z + a2.w;\n"
    "        float asum3 = a3.x + a3.y + a3.z + a3.w;\n"
    "        uint l = l_start;\n"
    "        uchar4 h0 = zl_ld_u8x4_align2(qh0 + l);\n"
    "        uchar4 l0a = zl_ld_u8x4_align2(ql0 + l);\n"
    "        uchar4 l0b = zl_ld_u8x4_align2(ql0 + l + 32u);\n"
    "        float s00 = fma(-32.0f, asum0, dot(a0, float4((l0a.x & 0x0Fu) | (((h0.x >> 0) & 3u) << 4), (l0a.y & 0x0Fu) | (((h0.y >> 0) & 3u) << 4), (l0a.z & 0x0Fu) | (((h0.z >> 0) & 3u) << 4), (l0a.w & 0x0Fu) | (((h0.w >> 0) & 3u) << 4))));\n"
    "        float s01 = fma(-32.0f, asum1, dot(a1, float4((l0b.x & 0x0Fu) | (((h0.x >> 2) & 3u) << 4), (l0b.y & 0x0Fu) | (((h0.y >> 2) & 3u) << 4), (l0b.z & 0x0Fu) | (((h0.z >> 2) & 3u) << 4), (l0b.w & 0x0Fu) | (((h0.w >> 2) & 3u) << 4))));\n"
    "        float s02 = fma(-32.0f, asum2, dot(a2, float4((l0a.x >> 4)    | (((h0.x >> 4) & 3u) << 4), (l0a.y >> 4)    | (((h0.y >> 4) & 3u) << 4), (l0a.z >> 4)    | (((h0.z >> 4) & 3u) << 4), (l0a.w >> 4)    | (((h0.w >> 4) & 3u) << 4))));\n"
    "        float s03 = fma(-32.0f, asum3, dot(a3, float4((l0b.x >> 4)    | (((h0.x >> 6) & 3u) << 4), (l0b.y >> 4)    | (((h0.y >> 6) & 3u) << 4), (l0b.z >> 4)    | (((h0.z >> 6) & 3u) << 4), (l0b.w >> 4)    | (((h0.w >> 6) & 3u) << 4))));\n"
    "        char4 sc0a = zl_ld_s8x4_align2(sc0);\n"
    "        char4 sc0b = zl_ld_s8x4_align2(sc0 + 4u);\n"
    "        float4 scv0 = is ? float4(sc0a.y, sc0a.w, sc0b.y, sc0b.w) : float4(sc0a.x, sc0a.z, sc0b.x, sc0b.z);\n"
    "        acc0 = fma(d0, dot(scv0, float4(s00, s01, s02, s03)), acc0);\n"
    "        if (has_r1) {\n"
    "            uchar4 h1 = zl_ld_u8x4_align2(qh1 + l);\n"
    "            uchar4 l1a = zl_ld_u8x4_align2(ql1 + l);\n"
    "            uchar4 l1b = zl_ld_u8x4_align2(ql1 + l + 32u);\n"
    "            float s10 = fma(-32.0f, asum0, dot(a0, float4((l1a.x & 0x0Fu) | (((h1.x >> 0) & 3u) << 4), (l1a.y & 0x0Fu) | (((h1.y >> 0) & 3u) << 4), (l1a.z & 0x0Fu) | (((h1.z >> 0) & 3u) << 4), (l1a.w & 0x0Fu) | (((h1.w >> 0) & 3u) << 4))));\n"
    "            float s11 = fma(-32.0f, asum1, dot(a1, float4((l1b.x & 0x0Fu) | (((h1.x >> 2) & 3u) << 4), (l1b.y & 0x0Fu) | (((h1.y >> 2) & 3u) << 4), (l1b.z & 0x0Fu) | (((h1.z >> 2) & 3u) << 4), (l1b.w & 0x0Fu) | (((h1.w >> 2) & 3u) << 4))));\n"
    "            float s12 = fma(-32.0f, asum2, dot(a2, float4((l1a.x >> 4)    | (((h1.x >> 4) & 3u) << 4), (l1a.y >> 4)    | (((h1.y >> 4) & 3u) << 4), (l1a.z >> 4)    | (((h1.z >> 4) & 3u) << 4), (l1a.w >> 4)    | (((h1.w >> 4) & 3u) << 4))));\n"
    "            float s13 = fma(-32.0f, asum3, dot(a3, float4((l1b.x >> 4)    | (((h1.x >> 6) & 3u) << 4), (l1b.y >> 4)    | (((h1.y >> 6) & 3u) << 4), (l1b.z >> 4)    | (((h1.z >> 6) & 3u) << 4), (l1b.w >> 4)    | (((h1.w >> 6) & 3u) << 4))));\n"
    "            char4 sc1a = zl_ld_s8x4_align2(sc1);\n"
    "            char4 sc1b = zl_ld_s8x4_align2(sc1 + 4u);\n"
    "            float4 scv1 = is ? float4(sc1a.y, sc1a.w, sc1b.y, sc1b.w) : float4(sc1a.x, sc1a.z, sc1b.x, sc1b.z);\n"
    "            acc1 = fma(d1, dot(scv1, float4(s10, s11, s12, s13)), acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "// --- NR=4 (8 rows/TG, 2 simdgroups = 64 threads/TG) Decode GEMV for wide projections ---\n"
    "#define ZL_GGUF_GEMV_NR4_PROLOGUE \\\n"
    "    device const half *ag = A + p.a_off; \\\n"
    "    uint row0 = (tgid * 2u + sg_id) * 4u; \\\n"
    "    if (row0 >= p.N) return; \\\n"
    "    bool h1 = (row0 + 1u < p.N), h2 = (row0 + 2u < p.N), h3 = (row0 + 3u < p.N); \\\n"
    "    device const uchar *w0 = W + p.w_byte_off + (ulong)row0 * p.row_bytes; \\\n"
    "    device const uchar *w1 = h1 ? (w0 + p.row_bytes) : w0; \\\n"
    "    device const uchar *w2 = h2 ? (w1 + p.row_bytes) : w0; \\\n"
    "    device const uchar *w3 = h3 ? (w2 + p.row_bytes) : w0; \\\n"
    "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "#define ZL_GGUF_GEMV_NR4_EPILOGUE \\\n"
    "    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3); \\\n"
    "    if (lane == 0u) { \\\n"
    "        C[p.c_off + row0] = acc0; \\\n"
    "        if (h1) C[p.c_off + row0 + 1u] = acc1; \\\n"
    "        if (h2) C[p.c_off + row0 + 2u] = acc2; \\\n"
    "        if (h3) C[p.c_off + row0 + 3u] = acc3; \\\n"
    "    }\n"
    "\n"
    "kernel void zl_gemv_gguf_q4_0_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR4_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 16u));\n"
    "        float asum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);\n"
    "        ulong bo = (ulong)b * 18u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        uchar4 q0 = zl_ld_u8x4_align2(p0 + 2u + l0);\n"
    "        acc0 = fma(d0, fma(-8.0f, asum, dot(a0, float4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu)) + dot(a1, float4(q0.x >> 4, q0.y >> 4, q0.z >> 4, q0.w >> 4))), acc0);\n"
    "        if (h1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            uchar4 q1 = zl_ld_u8x4_align2(p1 + 2u + l0);\n"
    "            acc1 = fma(d1, fma(-8.0f, asum, dot(a0, float4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu)) + dot(a1, float4(q1.x >> 4, q1.y >> 4, q1.z >> 4, q1.w >> 4))), acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            device const uchar *p2 = w2 + bo;\n"
    "            float d2 = (float)(*(device const half *)p2);\n"
    "            uchar4 q2 = zl_ld_u8x4_align2(p2 + 2u + l0);\n"
    "            acc2 = fma(d2, fma(-8.0f, asum, dot(a0, float4(q2.x & 0x0Fu, q2.y & 0x0Fu, q2.z & 0x0Fu, q2.w & 0x0Fu)) + dot(a1, float4(q2.x >> 4, q2.y >> 4, q2.z >> 4, q2.w >> 4))), acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            device const uchar *p3 = w3 + bo;\n"
    "            float d3 = (float)(*(device const half *)p3);\n"
    "            uchar4 q3 = zl_ld_u8x4_align2(p3 + 2u + l0);\n"
    "            acc3 = fma(d3, fma(-8.0f, asum, dot(a0, float4(q3.x & 0x0Fu, q3.y & 0x0Fu, q3.z & 0x0Fu, q3.w & 0x0Fu)) + dot(a1, float4(q3.x >> 4, q3.y >> 4, q3.z >> 4, q3.w >> 4))), acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q8_0_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR4_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 8u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 4u));\n"
    "        ulong bo = (ulong)b * 34u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        acc0 = fma(d0, dot(a0, float4(*(device const packed_char4 *)(p0 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p0 + 6u + l0))), acc0);\n"
    "        if (h1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            acc1 = fma(d1, dot(a0, float4(*(device const packed_char4 *)(p1 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p1 + 6u + l0))), acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            device const uchar *p2 = w2 + bo;\n"
    "            float d2 = (float)(*(device const half *)p2);\n"
    "            acc2 = fma(d2, dot(a0, float4(*(device const packed_char4 *)(p2 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p2 + 6u + l0))), acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            device const uchar *p3 = w3 + bo;\n"
    "            float d3 = (float)(*(device const half *)p3);\n"
    "            acc3 = fma(d3, dot(a0, float4(*(device const packed_char4 *)(p3 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p3 + 6u + l0))), acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q4_k_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_GEMV_NR4_PROLOGUE\n"
    "    uint sub = lane & 15u;\n"
    "    uint il = sub >> 2;\n"
    "    uint l_start = (sub & 3u) * 8u;\n"
    "    for (uint b = lane >> 4; b < p.bpr; b += 2u) {\n"
    "        uint k_base = b * 256u + il * 64u + l_start;\n"
    "        ulong bo = (ulong)b * 144u;\n"
    "        device const uchar *bp0 = w0 + bo;\n"
    "        device const uchar *bp1 = w1 + bo;\n"
    "        device const uchar *bp2 = w2 + bo;\n"
    "        device const uchar *bp3 = w3 + bo;\n"
    "        float d0l, mm0l, d0h, mm0h, d1l = 0.0f, mm1l = 0.0f, d1h = 0.0f, mm1h = 0.0f;\n"
    "        float d2l = 0.0f, mm2l = 0.0f, d2h = 0.0f, mm2h = 0.0f, d3l = 0.0f, mm3l = 0.0f, d3h = 0.0f, mm3h = 0.0f;\n"
    "        uchar sl, ml, sh, mh;\n"
    "        half2 d2 = *(device const half2 *)bp0;\n"
    "        float d = (float)d2.x, dm = (float)d2.y;\n"
    "        zl_get_scale_min_k4_pair(il, bp0 + 4u, sl, ml, sh, mh);\n"
    "        d0l = d * (float)sl; mm0l = dm * (float)ml; d0h = d * (float)sh; mm0h = dm * (float)mh;\n"
    "        if (h1) { d2 = *(device const half2 *)bp1; d = (float)d2.x; dm = (float)d2.y; zl_get_scale_min_k4_pair(il, bp1 + 4u, sl, ml, sh, mh); d1l = d * (float)sl; mm1l = dm * (float)ml; d1h = d * (float)sh; mm1h = dm * (float)mh; }\n"
    "        if (h2) { d2 = *(device const half2 *)bp2; d = (float)d2.x; dm = (float)d2.y; zl_get_scale_min_k4_pair(il, bp2 + 4u, sl, ml, sh, mh); d2l = d * (float)sl; mm2l = dm * (float)ml; d2h = d * (float)sh; mm2h = dm * (float)mh; }\n"
    "        if (h3) { d2 = *(device const half2 *)bp3; d = (float)d2.x; dm = (float)d2.y; zl_get_scale_min_k4_pair(il, bp3 + 4u, sl, ml, sh, mh); d3l = d * (float)sl; mm3l = dm * (float)ml; d3h = d * (float)sh; mm3h = dm * (float)mh; }\n"
    "        uint qo = 16u + il * 32u + l_start;\n"
    "        float4 a0a = float4(*(device const packed_half4 *)(ag + k_base));\n"
    "        float4 a0b = float4(*(device const packed_half4 *)(ag + k_base + 4u));\n"
    "        float4 a1a = float4(*(device const packed_half4 *)(ag + k_base + 32u));\n"
    "        float4 a1b = float4(*(device const packed_half4 *)(ag + k_base + 36u));\n"
    "        float al = (a0a.x + a0a.y + a0a.z + a0a.w) + (a0b.x + a0b.y + a0b.z + a0b.w);\n"
    "        float ah = (a1a.x + a1a.y + a1a.z + a1a.w) + (a1b.x + a1b.y + a1b.z + a1b.w);\n"
    "        uint2 q0v = *(device const uint2 *)(bp0 + qo);\n"
    "        uchar4 q0a = as_type<uchar4>(q0v.x), q0b = as_type<uchar4>(q0v.y);\n"
    "        float sl0 = dot(a0a, float4(q0a & 0x0Fu)) + dot(a0b, float4(q0b & 0x0Fu));\n"
    "        float sh0 = dot(a1a, float4(q0a >> 4))    + dot(a1b, float4(q0b >> 4));\n"
    "        acc0 = fma(d0l, sl0, fma(d0h, sh0, acc0)) - (mm0l * al + mm0h * ah);\n"
    "        if (h1) { uint2 q1v = *(device const uint2 *)(bp1 + qo); uchar4 q1a = as_type<uchar4>(q1v.x), q1b = as_type<uchar4>(q1v.y); float sl1 = dot(a0a, float4(q1a & 0x0Fu)) + dot(a0b, float4(q1b & 0x0Fu)); float sh1 = dot(a1a, float4(q1a >> 4)) + dot(a1b, float4(q1b >> 4)); acc1 = fma(d1l, sl1, fma(d1h, sh1, acc1)) - (mm1l * al + mm1h * ah); }\n"
    "        if (h2) { uint2 q2v = *(device const uint2 *)(bp2 + qo); uchar4 q2a = as_type<uchar4>(q2v.x), q2b = as_type<uchar4>(q2v.y); float sl2 = dot(a0a, float4(q2a & 0x0Fu)) + dot(a0b, float4(q2b & 0x0Fu)); float sh2 = dot(a1a, float4(q2a >> 4)) + dot(a1b, float4(q2b >> 4)); acc2 = fma(d2l, sl2, fma(d2h, sh2, acc2)) - (mm2l * al + mm2h * ah); }\n"
    "        if (h3) { uint2 q3v = *(device const uint2 *)(bp3 + qo); uchar4 q3a = as_type<uchar4>(q3v.x), q3b = as_type<uchar4>(q3v.y); float sl3 = dot(a0a, float4(q3a & 0x0Fu)) + dot(a0b, float4(q3b & 0x0Fu)); float sh3 = dot(a1a, float4(q3a >> 4)) + dot(a1b, float4(q3b >> 4)); acc3 = fma(d3l, sl3, fma(d3h, sh3, acc3)) - (mm3l * al + mm3h * ah); }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_q6_k_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    // 32 lanes per superblock (2 bytes/lane = 32B coalesced reads, 50% lower VGPR pressure!)\n"
    "    ZL_GGUF_GEMV_NR4_PROLOGUE\n"
    "    uint n = lane >> 4;\n"
    "    uint il = lane & 15u;\n"
    "    uint l = il * 2u;\n"
    "    uint is = il >> 3;\n"
    "    uint qlo = n * 64u + l, qho = 128u + n * 32u + l, sco = 192u + n * 8u;\n"
    "    for (uint b = 0u; b < p.bpr; b++) {\n"
    "        uint k_base = b * 256u + n * 128u + l;\n"
    "        ulong bo = (ulong)b * 210u;\n"
    "        device const uchar *bp0 = w0 + bo;\n"
    "        device const uchar *bp1 = w1 + bo;\n"
    "        device const uchar *bp2 = w2 + bo;\n"
    "        device const uchar *bp3 = w3 + bo;\n"
    "        float2 a0 = float2(*(device const packed_half2 *)(ag + k_base +  0u));\n"
    "        float2 a1 = float2(*(device const packed_half2 *)(ag + k_base + 32u));\n"
    "        float2 a2 = float2(*(device const packed_half2 *)(ag + k_base + 64u));\n"
    "        float2 a3 = float2(*(device const packed_half2 *)(ag + k_base + 96u));\n"
    "        float asum0 = a0.x + a0.y, asum1 = a1.x + a1.y, asum2 = a2.x + a2.y, asum3 = a3.x + a3.y;\n"
    "        ushort hvu = *(device const ushort *)(bp0 + qho);\n"
    "        ushort lau = *(device const ushort *)(bp0 + qlo);\n"
    "        ushort lbu = *(device const ushort *)(bp0 + qlo + 32u);\n"
    "        uchar2 hv = as_type<uchar2>(hvu), la = as_type<uchar2>(lau), lb = as_type<uchar2>(lbu);\n"
    "        float s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "        float s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "        float s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "        float s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "        char4 sca = zl_ld_s8x4_align2((device const char *)(bp0 + sco));\n"
    "        char4 scb = zl_ld_s8x4_align2((device const char *)(bp0 + sco + 4u));\n"
    "        float4 scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "        acc0 = fma((float)(*(device const half *)(bp0 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc0);\n"
    "        if (h1) {\n"
    "            hv = as_type<uchar2>(*(device const ushort *)(bp1 + qho));\n"
    "            la = as_type<uchar2>(*(device const ushort *)(bp1 + qlo));\n"
    "            lb = as_type<uchar2>(*(device const ushort *)(bp1 + qlo + 32u));\n"
    "            s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "            s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "            s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "            s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "            sca = zl_ld_s8x4_align2((device const char *)(bp1 + sco)); scb = zl_ld_s8x4_align2((device const char *)(bp1 + sco + 4u));\n"
    "            scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "            acc1 = fma((float)(*(device const half *)(bp1 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            hv = as_type<uchar2>(*(device const ushort *)(bp2 + qho));\n"
    "            la = as_type<uchar2>(*(device const ushort *)(bp2 + qlo));\n"
    "            lb = as_type<uchar2>(*(device const ushort *)(bp2 + qlo + 32u));\n"
    "            s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "            s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "            s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "            s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "            sca = zl_ld_s8x4_align2((device const char *)(bp2 + sco)); scb = zl_ld_s8x4_align2((device const char *)(bp2 + sco + 4u));\n"
    "            scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "            acc2 = fma((float)(*(device const half *)(bp2 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            hv = as_type<uchar2>(*(device const ushort *)(bp3 + qho));\n"
    "            la = as_type<uchar2>(*(device const ushort *)(bp3 + qlo));\n"
    "            lb = as_type<uchar2>(*(device const ushort *)(bp3 + qlo + 32u));\n"
    "            s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "            s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "            s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "            s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "            sca = zl_ld_s8x4_align2((device const char *)(bp3 + sco)); scb = zl_ld_s8x4_align2((device const char *)(bp3 + sco + 4u));\n"
    "            scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "            acc3 = fma((float)(*(device const half *)(bp3 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "// --- Fused Multi-Projection NR=4 (8 rows/TG, 64 threads/TG) Decode GEMV (zero WAW barriers) ---\n"
    "#define ZL_GGUF_MULTI3_NR4_PROLOGUE \\\n"
    "    device const half *ag = A + p.a_off; \\\n"
    "    uint row0 = (tgid * 2u + sg_id) * 4u; \\\n"
    "    if (row0 >= p.n_end[2]) return; \\\n"
    "    uint seg = (row0 < p.n_end[0]) ? 0u : ((row0 < p.n_end[1]) ? 1u : 2u); \\\n"
    "    uint n_start = (seg == 0u) ? 0u : p.n_end[seg - 1u]; \\\n"
    "    uint n_lim = p.n_end[seg]; \\\n"
    "    uint bpr = p.bpr[seg]; \\\n"
    "    ulong rb = (ulong)p.row_bytes[seg]; \\\n"
    "    bool h1 = (row0 + 1u < n_lim), h2 = (row0 + 2u < n_lim), h3 = (row0 + 3u < n_lim); \\\n"
    "    device const uchar *w0 = W + p.w_off[seg] + (ulong)(row0 - n_start) * rb; \\\n"
    "    device const uchar *w1 = h1 ? (w0 + rb) : w0; \\\n"
    "    device const uchar *w2 = h2 ? (w1 + rb) : w0; \\\n"
    "    device const uchar *w3 = h3 ? (w2 + rb) : w0; \\\n"
    "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "kernel void zl_gemv_gguf_multi3_q4_0_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufMulti3Params &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_MULTI3_NR4_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    for (uint b = lane >> 2; b < bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 16u));\n"
    "        float asum = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);\n"
    "        ulong bo = (ulong)b * 18u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        uchar4 q0 = zl_ld_u8x4_align2(p0 + 2u + l0);\n"
    "        acc0 = fma(d0, fma(-8.0f, asum, dot(a0, float4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu)) + dot(a1, float4(q0.x >> 4, q0.y >> 4, q0.z >> 4, q0.w >> 4))), acc0);\n"
    "        if (h1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            uchar4 q1 = zl_ld_u8x4_align2(p1 + 2u + l0);\n"
    "            acc1 = fma(d1, fma(-8.0f, asum, dot(a0, float4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu)) + dot(a1, float4(q1.x >> 4, q1.y >> 4, q1.z >> 4, q1.w >> 4))), acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            device const uchar *p2 = w2 + bo;\n"
    "            float d2 = (float)(*(device const half *)p2);\n"
    "            uchar4 q2 = zl_ld_u8x4_align2(p2 + 2u + l0);\n"
    "            acc2 = fma(d2, fma(-8.0f, asum, dot(a0, float4(q2.x & 0x0Fu, q2.y & 0x0Fu, q2.z & 0x0Fu, q2.w & 0x0Fu)) + dot(a1, float4(q2.x >> 4, q2.y >> 4, q2.z >> 4, q2.w >> 4))), acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            device const uchar *p3 = w3 + bo;\n"
    "            float d3 = (float)(*(device const half *)p3);\n"
    "            uchar4 q3 = zl_ld_u8x4_align2(p3 + 2u + l0);\n"
    "            acc3 = fma(d3, fma(-8.0f, asum, dot(a0, float4(q3.x & 0x0Fu, q3.y & 0x0Fu, q3.z & 0x0Fu, q3.w & 0x0Fu)) + dot(a1, float4(q3.x >> 4, q3.y >> 4, q3.z >> 4, q3.w >> 4))), acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_multi3_q8_0_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufMulti3Params &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_MULTI3_NR4_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 8u;\n"
    "    for (uint b = lane >> 2; b < bpr; b += 8u) {\n"
    "        uint k0 = b * 32u + l0;\n"
    "        float4 a0 = float4(*(device const packed_half4 *)(ag + k0));\n"
    "        float4 a1 = float4(*(device const packed_half4 *)(ag + k0 + 4u));\n"
    "        ulong bo = (ulong)b * 34u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0);\n"
    "        acc0 = fma(d0, dot(a0, float4(*(device const packed_char4 *)(p0 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p0 + 6u + l0))), acc0);\n"
    "        if (h1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1);\n"
    "            acc1 = fma(d1, dot(a0, float4(*(device const packed_char4 *)(p1 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p1 + 6u + l0))), acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            device const uchar *p2 = w2 + bo;\n"
    "            float d2 = (float)(*(device const half *)p2);\n"
    "            acc2 = fma(d2, dot(a0, float4(*(device const packed_char4 *)(p2 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p2 + 6u + l0))), acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            device const uchar *p3 = w3 + bo;\n"
    "            float d3 = (float)(*(device const half *)p3);\n"
    "            acc3 = fma(d3, dot(a0, float4(*(device const packed_char4 *)(p3 + 2u + l0))) + dot(a1, float4(*(device const packed_char4 *)(p3 + 6u + l0))), acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_gguf_multi3_kquant_nr4(\n"
    "    device const half *A [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufMulti3Params &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_GGUF_MULTI3_NR4_PROLOGUE\n"
    "    uint ty = p.type[seg];\n"
    "    if (ty == 12u) {\n"
    "        uint sub = lane & 15u;\n"
    "        uint il = sub >> 2;\n"
    "        uint l_start = (sub & 3u) * 8u;\n"
    "        for (uint b = lane >> 4; b < bpr; b += 2u) {\n"
    "            uint k_base = b * 256u + il * 64u + l_start;\n"
    "            ulong bo = (ulong)b * 144u;\n"
    "            device const uchar *bp0 = w0 + bo;\n"
    "            device const uchar *bp1 = w1 + bo;\n"
    "            device const uchar *bp2 = w2 + bo;\n"
    "            device const uchar *bp3 = w3 + bo;\n"
    "            float d0l, mm0l, d0h, mm0h, d1l = 0.0f, mm1l = 0.0f, d1h = 0.0f, mm1h = 0.0f;\n"
    "            float d2l = 0.0f, mm2l = 0.0f, d2h = 0.0f, mm2h = 0.0f, d3l = 0.0f, mm3l = 0.0f, d3h = 0.0f, mm3h = 0.0f;\n"
    "            uchar sl, ml, sh, mh;\n"
    "            half2 d2 = *(device const half2 *)bp0;\n"
    "            float d = (float)d2.x, dm = (float)d2.y;\n"
    "            zl_get_scale_min_k4_pair(il, bp0 + 4u, sl, ml, sh, mh);\n"
    "            d0l = d * (float)sl; mm0l = dm * (float)ml; d0h = d * (float)sh; mm0h = dm * (float)mh;\n"
    "            if (h1) { d2 = *(device const half2 *)bp1; d = (float)d2.x; dm = (float)d2.y; zl_get_scale_min_k4_pair(il, bp1 + 4u, sl, ml, sh, mh); d1l = d * (float)sl; mm1l = dm * (float)ml; d1h = d * (float)sh; mm1h = dm * (float)mh; }\n"
    "            if (h2) { d2 = *(device const half2 *)bp2; d = (float)d2.x; dm = (float)d2.y; zl_get_scale_min_k4_pair(il, bp2 + 4u, sl, ml, sh, mh); d2l = d * (float)sl; mm2l = dm * (float)ml; d2h = d * (float)sh; mm2h = dm * (float)mh; }\n"
    "            if (h3) { d2 = *(device const half2 *)bp3; d = (float)d2.x; dm = (float)d2.y; zl_get_scale_min_k4_pair(il, bp3 + 4u, sl, ml, sh, mh); d3l = d * (float)sl; mm3l = dm * (float)ml; d3h = d * (float)sh; mm3h = dm * (float)mh; }\n"
    "            uint qo = 16u + il * 32u + l_start;\n"
    "            float4 a0a = float4(*(device const packed_half4 *)(ag + k_base));\n"
    "            float4 a0b = float4(*(device const packed_half4 *)(ag + k_base + 4u));\n"
    "            float4 a1a = float4(*(device const packed_half4 *)(ag + k_base + 32u));\n"
    "            float4 a1b = float4(*(device const packed_half4 *)(ag + k_base + 36u));\n"
    "            float al = (a0a.x + a0a.y + a0a.z + a0a.w) + (a0b.x + a0b.y + a0b.z + a0b.w);\n"
    "            float ah = (a1a.x + a1a.y + a1a.z + a1a.w) + (a1b.x + a1b.y + a1b.z + a1b.w);\n"
    "            uint2 q0v = *(device const uint2 *)(bp0 + qo);\n"
    "            uchar4 q0a = as_type<uchar4>(q0v.x), q0b = as_type<uchar4>(q0v.y);\n"
    "            float sl0 = dot(a0a, float4(q0a & 0x0Fu)) + dot(a0b, float4(q0b & 0x0Fu));\n"
    "            float sh0 = dot(a1a, float4(q0a >> 4))    + dot(a1b, float4(q0b >> 4));\n"
    "            acc0 = fma(d0l, sl0, fma(d0h, sh0, acc0)) - (mm0l * al + mm0h * ah);\n"
    "            if (h1) { uint2 q1v = *(device const uint2 *)(bp1 + qo); uchar4 q1a = as_type<uchar4>(q1v.x), q1b = as_type<uchar4>(q1v.y); float sl1 = dot(a0a, float4(q1a & 0x0Fu)) + dot(a0b, float4(q1b & 0x0Fu)); float sh1 = dot(a1a, float4(q1a >> 4)) + dot(a1b, float4(q1b >> 4)); acc1 = fma(d1l, sl1, fma(d1h, sh1, acc1)) - (mm1l * al + mm1h * ah); }\n"
    "            if (h2) { uint2 q2v = *(device const uint2 *)(bp2 + qo); uchar4 q2a = as_type<uchar4>(q2v.x), q2b = as_type<uchar4>(q2v.y); float sl2 = dot(a0a, float4(q2a & 0x0Fu)) + dot(a0b, float4(q2b & 0x0Fu)); float sh2 = dot(a1a, float4(q2a >> 4)) + dot(a1b, float4(q2b >> 4)); acc2 = fma(d2l, sl2, fma(d2h, sh2, acc2)) - (mm2l * al + mm2h * ah); }\n"
    "            if (h3) { uint2 q3v = *(device const uint2 *)(bp3 + qo); uchar4 q3a = as_type<uchar4>(q3v.x), q3b = as_type<uchar4>(q3v.y); float sl3 = dot(a0a, float4(q3a & 0x0Fu)) + dot(a0b, float4(q3b & 0x0Fu)); float sh3 = dot(a1a, float4(q3a >> 4)) + dot(a1b, float4(q3b >> 4)); acc3 = fma(d3l, sl3, fma(d3h, sh3, acc3)) - (mm3l * al + mm3h * ah); }\n"
    "        }\n"
    "    } else {\n"
    "        // 32-lane full-warp coalesced Q6_K (2 bytes/lane = 32B coalesced reads; sizeof(block_q6_K) == 210, 2-byte aligned)\n"
    "        uint n = lane >> 4;\n"
    "        uint l = (lane & 15u) * 2u;\n"
    "        uint is = l >> 4;\n"
    "        uint qlo = n * 64u + l, qho = 128u + n * 32u + l, sco = 192u + n * 8u;\n"
    "        for (uint b = 0u; b < bpr; ++b) {\n"
    "            uint k_base = b * 256u + n * 128u + l;\n"
    "            ulong bo = (ulong)b * 210u;\n"
    "            device const uchar *bp0 = w0 + bo;\n"
    "            device const uchar *bp1 = w1 + bo;\n"
    "            device const uchar *bp2 = w2 + bo;\n"
    "            device const uchar *bp3 = w3 + bo;\n"
    "            float2 a0 = float2(*(device const packed_half2 *)(ag + k_base +  0u));\n"
    "            float2 a1 = float2(*(device const packed_half2 *)(ag + k_base + 32u));\n"
    "            float2 a2 = float2(*(device const packed_half2 *)(ag + k_base + 64u));\n"
    "            float2 a3 = float2(*(device const packed_half2 *)(ag + k_base + 96u));\n"
    "            float asum0 = a0.x + a0.y, asum1 = a1.x + a1.y, asum2 = a2.x + a2.y, asum3 = a3.x + a3.y;\n"
    "            ushort hvu = *(device const ushort *)(bp0 + qho);\n"
    "            ushort lau = *(device const ushort *)(bp0 + qlo);\n"
    "            ushort lbu = *(device const ushort *)(bp0 + qlo + 32u);\n"
    "            uchar2 hv = as_type<uchar2>(hvu), la = as_type<uchar2>(lau), lb = as_type<uchar2>(lbu);\n"
    "            float s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "            float s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "            float s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "            float s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "            char4 sca = zl_ld_s8x4_align2((device const char *)(bp0 + sco));\n"
    "            char4 scb = zl_ld_s8x4_align2((device const char *)(bp0 + sco + 4u));\n"
    "            float4 scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "            acc0 = fma((float)(*(device const half *)(bp0 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc0);\n"
    "            if (h1) {\n"
    "                hv = as_type<uchar2>(*(device const ushort *)(bp1 + qho));\n"
    "                la = as_type<uchar2>(*(device const ushort *)(bp1 + qlo));\n"
    "                lb = as_type<uchar2>(*(device const ushort *)(bp1 + qlo + 32u));\n"
    "                s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "                s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "                s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "                s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "                sca = zl_ld_s8x4_align2((device const char *)(bp1 + sco)); scb = zl_ld_s8x4_align2((device const char *)(bp1 + sco + 4u));\n"
    "                scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "                acc1 = fma((float)(*(device const half *)(bp1 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc1);\n"
    "            }\n"
    "            if (h2) {\n"
    "                hv = as_type<uchar2>(*(device const ushort *)(bp2 + qho));\n"
    "                la = as_type<uchar2>(*(device const ushort *)(bp2 + qlo));\n"
    "                lb = as_type<uchar2>(*(device const ushort *)(bp2 + qlo + 32u));\n"
    "                s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "                s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "                s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "                s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "                sca = zl_ld_s8x4_align2((device const char *)(bp2 + sco)); scb = zl_ld_s8x4_align2((device const char *)(bp2 + sco + 4u));\n"
    "                scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "                acc2 = fma((float)(*(device const half *)(bp2 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc2);\n"
    "            }\n"
    "            if (h3) {\n"
    "                hv = as_type<uchar2>(*(device const ushort *)(bp3 + qho));\n"
    "                la = as_type<uchar2>(*(device const ushort *)(bp3 + qlo));\n"
    "                lb = as_type<uchar2>(*(device const ushort *)(bp3 + qlo + 32u));\n"
    "                s00 = fma(-32.0f, asum0, dot(a0, float2((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4), (la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4))));\n"
    "                s01 = fma(-32.0f, asum1, dot(a1, float2((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4), (lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4))));\n"
    "                s02 = fma(-32.0f, asum2, dot(a2, float2((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4), (la.y >> 4)    | (((hv.y >> 4) & 3u) << 4))));\n"
    "                s03 = fma(-32.0f, asum3, dot(a3, float2((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4), (lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4))));\n"
    "                sca = zl_ld_s8x4_align2((device const char *)(bp3 + sco)); scb = zl_ld_s8x4_align2((device const char *)(bp3 + sco + 4u));\n"
    "                scv = is ? float4(sca.y, sca.w, scb.y, scb.w) : float4(sca.x, sca.z, scb.x, scb.z);\n"
    "                acc3 = fma((float)(*(device const half *)(bp3 + 208u)), dot(scv, float4(s00, s01, s02, s03)), acc3);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "// --- Q8_1 Integer-Dot Activation Quantization & Decode GEMV (NR=2 and NR=4) ---\n"
    "struct ZlBlockQ8_1 {\n"
    "    float d;\n"
    "    short bsums[2];\n"
    "    char qs[32];\n"
    "};\n"
    "\n"
    "static inline int zl_dp4_ss(packed_char4 a, packed_char4 b) {\n"
    "    return (int)a.x * (int)b.x + (int)a.y * (int)b.y + (int)a.z * (int)b.z + (int)a.w * (int)b.w;\n"
    "}\n"
    "\n"
    "static inline int zl_dp4_us(packed_uchar4 a, packed_char4 b) {\n"
    "    return (int)a.x * (int)b.x + (int)a.y * (int)b.y + (int)a.z * (int)b.z + (int)a.w * (int)b.w;\n"
    "}\n"
    "\n"
    "kernel void zl_quantize_f16_to_q8_1(\n"
    "    device const half *A [[buffer(0)]],\n"
    "    device ZlBlockQ8_1 *dst [[buffer(1)]],\n"
    "    constant uint2 &p [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint b = tgid * 4u + sg_id;\n"
    "    if (b >= p.y) return;\n"
    "    float xi = (float)A[p.x + b * 32u + lane];\n"
    "    float amax = simd_max(fabs(xi));\n"
    "    float d = amax / 127.0f;\n"
    "    float id = amax > 0.0f ? (127.0f / amax) : 0.0f;\n"
    "    int qi = (int)rint(xi * id);\n"
    "    int hs = qi;\n"
    "    hs += simd_shuffle_xor(hs, 1);\n"
    "    hs += simd_shuffle_xor(hs, 2);\n"
    "    hs += simd_shuffle_xor(hs, 4);\n"
    "    hs += simd_shuffle_xor(hs, 8);\n"
    "    if (lane == 0u) {\n"
    "        dst[b].d = d;\n"
    "        dst[b].bsums[0] = (short)hs;\n"
    "    } else if (lane == 16u) {\n"
    "        dst[b].bsums[1] = (short)hs;\n"
    "    }\n"
    "    dst[b].qs[lane] = (char)qi;\n"
    "}\n"
    "\n"
    "#define ZL_Q81_NR2_PROLOGUE \\\n"
    "    uint row0 = (tgid * 4u + sg_id) * 2u; \\\n"
    "    if (row0 >= p.N) return; \\\n"
    "    bool has_r1 = (row0 + 1u < p.N); \\\n"
    "    device const uchar *w0 = W + p.w_byte_off + (ulong)row0 * p.row_bytes; \\\n"
    "    device const uchar *w1 = has_r1 ? (w0 + p.row_bytes) : w0; \\\n"
    "    float acc0 = 0.0f, acc1 = 0.0f;\n"
    "\n"
    "#define ZL_Q81_NR4_PROLOGUE \\\n"
    "    uint row0 = (tgid * 4u + sg_id) * 4u; \\\n"
    "    if (row0 >= p.N) return; \\\n"
    "    bool h1 = (row0 + 1u < p.N), h2 = (row0 + 2u < p.N), h3 = (row0 + 3u < p.N); \\\n"
    "    device const uchar *w0 = W + p.w_byte_off + (ulong)row0 * p.row_bytes; \\\n"
    "    device const uchar *w1 = h1 ? (w0 + p.row_bytes) : w0; \\\n"
    "    device const uchar *w2 = h2 ? (w1 + p.row_bytes) : w0; \\\n"
    "    device const uchar *w3 = h3 ? (w2 + p.row_bytes) : w0; \\\n"
    "    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "\n"
    "kernel void zl_gemv_q4_0_q8_1_nr2(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    int bs_corr = ((lane & 3u) == 0u) ? 1 : 0;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        device const ZlBlockQ8_1 *ab = A8 + b;\n"
    "        float da = ab->d;\n"
    "        int bsum = bs_corr ? (-8 * ((int)ab->bsums[0] + (int)ab->bsums[1])) : 0;\n"
    "        packed_char4 a0 = *(device const packed_char4 *)(ab->qs + l0);\n"
    "        packed_char4 a1 = *(device const packed_char4 *)(ab->qs + l0 + 16u);\n"
    "        ulong bo = (ulong)b * 18u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0) * da;\n"
    "        packed_uchar4 q0 = *(device const packed_uchar4 *)(p0 + 2u + l0);\n"
    "        int s0 = zl_dp4_us(packed_uchar4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu), a0)\n"
    "               + zl_dp4_us(packed_uchar4(q0.x >> 4,    q0.y >> 4,    q0.z >> 4,    q0.w >> 4),    a1) + bsum;\n"
    "        acc0 = fma(d0, (float)s0, acc0);\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1) * da;\n"
    "            packed_uchar4 q1 = *(device const packed_uchar4 *)(p1 + 2u + l0);\n"
    "            int s1 = zl_dp4_us(packed_uchar4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu), a0)\n"
    "                   + zl_dp4_us(packed_uchar4(q1.x >> 4,    q1.y >> 4,    q1.z >> 4,    q1.w >> 4),    a1) + bsum;\n"
    "            acc1 = fma(d1, (float)s1, acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q4_0_q8_1_nr4(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR4_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 4u;\n"
    "    int bs_corr = ((lane & 3u) == 0u) ? 1 : 0;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        device const ZlBlockQ8_1 *ab = A8 + b;\n"
    "        float da = ab->d;\n"
    "        int bsum = bs_corr ? (-8 * ((int)ab->bsums[0] + (int)ab->bsums[1])) : 0;\n"
    "        packed_char4 a0 = *(device const packed_char4 *)(ab->qs + l0);\n"
    "        packed_char4 a1 = *(device const packed_char4 *)(ab->qs + l0 + 16u);\n"
    "        ulong bo = (ulong)b * 18u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0) * da;\n"
    "        packed_uchar4 q0 = *(device const packed_uchar4 *)(p0 + 2u + l0);\n"
    "        int s0 = zl_dp4_us(packed_uchar4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu), a0)\n"
    "               + zl_dp4_us(packed_uchar4(q0.x >> 4,    q0.y >> 4,    q0.z >> 4,    q0.w >> 4),    a1) + bsum;\n"
    "        acc0 = fma(d0, (float)s0, acc0);\n"
    "        if (h1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1) * da;\n"
    "            packed_uchar4 q1 = *(device const packed_uchar4 *)(p1 + 2u + l0);\n"
    "            int s1 = zl_dp4_us(packed_uchar4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu), a0)\n"
    "                   + zl_dp4_us(packed_uchar4(q1.x >> 4,    q1.y >> 4,    q1.z >> 4,    q1.w >> 4),    a1) + bsum;\n"
    "            acc1 = fma(d1, (float)s1, acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            device const uchar *p2 = w2 + bo;\n"
    "            float d2 = (float)(*(device const half *)p2) * da;\n"
    "            packed_uchar4 q2 = *(device const packed_uchar4 *)(p2 + 2u + l0);\n"
    "            int s2 = zl_dp4_us(packed_uchar4(q2.x & 0x0Fu, q2.y & 0x0Fu, q2.z & 0x0Fu, q2.w & 0x0Fu), a0)\n"
    "                   + zl_dp4_us(packed_uchar4(q2.x >> 4,    q2.y >> 4,    q2.z >> 4,    q2.w >> 4),    a1) + bsum;\n"
    "            acc2 = fma(d2, (float)s2, acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            device const uchar *p3 = w3 + bo;\n"
    "            float d3 = (float)(*(device const half *)p3) * da;\n"
    "            packed_uchar4 q3 = *(device const packed_uchar4 *)(p3 + 2u + l0);\n"
    "            int s3 = zl_dp4_us(packed_uchar4(q3.x & 0x0Fu, q3.y & 0x0Fu, q3.z & 0x0Fu, q3.w & 0x0Fu), a0)\n"
    "                   + zl_dp4_us(packed_uchar4(q3.x >> 4,    q3.y >> 4,    q3.z >> 4,    q3.w >> 4),    a1) + bsum;\n"
    "            acc3 = fma(d3, (float)s3, acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q8_0_q8_1_nr2(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR2_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 8u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        device const ZlBlockQ8_1 *ab = A8 + b;\n"
    "        float da = ab->d;\n"
    "        packed_char4 a0 = *(device const packed_char4 *)(ab->qs + l0);\n"
    "        packed_char4 a1 = *(device const packed_char4 *)(ab->qs + l0 + 4u);\n"
    "        ulong bo = (ulong)b * 34u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0) * da;\n"
    "        int s0 = zl_dp4_ss(*(device const packed_char4 *)(p0 + 2u + l0), a0)\n"
    "               + zl_dp4_ss(*(device const packed_char4 *)(p0 + 6u + l0), a1);\n"
    "        acc0 = fma(d0, (float)s0, acc0);\n"
    "        if (has_r1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1) * da;\n"
    "            int s1 = zl_dp4_ss(*(device const packed_char4 *)(p1 + 2u + l0), a0)\n"
    "                   + zl_dp4_ss(*(device const packed_char4 *)(p1 + 6u + l0), a1);\n"
    "            acc1 = fma(d1, (float)s1, acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q8_0_q8_1_nr4(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR4_PROLOGUE\n"
    "    uint l0 = (lane & 3u) * 8u;\n"
    "    for (uint b = lane >> 2; b < p.bpr; b += 8u) {\n"
    "        device const ZlBlockQ8_1 *ab = A8 + b;\n"
    "        float da = ab->d;\n"
    "        packed_char4 a0 = *(device const packed_char4 *)(ab->qs + l0);\n"
    "        packed_char4 a1 = *(device const packed_char4 *)(ab->qs + l0 + 4u);\n"
    "        ulong bo = (ulong)b * 34u;\n"
    "        device const uchar *p0 = w0 + bo;\n"
    "        float d0 = (float)(*(device const half *)p0) * da;\n"
    "        int s0 = zl_dp4_ss(*(device const packed_char4 *)(p0 + 2u + l0), a0)\n"
    "               + zl_dp4_ss(*(device const packed_char4 *)(p0 + 6u + l0), a1);\n"
    "        acc0 = fma(d0, (float)s0, acc0);\n"
    "        if (h1) {\n"
    "            device const uchar *p1 = w1 + bo;\n"
    "            float d1 = (float)(*(device const half *)p1) * da;\n"
    "            int s1 = zl_dp4_ss(*(device const packed_char4 *)(p1 + 2u + l0), a0)\n"
    "                   + zl_dp4_ss(*(device const packed_char4 *)(p1 + 6u + l0), a1);\n"
    "            acc1 = fma(d1, (float)s1, acc1);\n"
    "        }\n"
    "        if (h2) {\n"
    "            device const uchar *p2 = w2 + bo;\n"
    "            float d2 = (float)(*(device const half *)p2) * da;\n"
    "            int s2 = zl_dp4_ss(*(device const packed_char4 *)(p2 + 2u + l0), a0)\n"
    "                   + zl_dp4_ss(*(device const packed_char4 *)(p2 + 6u + l0), a1);\n"
    "            acc2 = fma(d2, (float)s2, acc2);\n"
    "        }\n"
    "        if (h3) {\n"
    "            device const uchar *p3 = w3 + bo;\n"
    "            float d3 = (float)(*(device const half *)p3) * da;\n"
    "            int s3 = zl_dp4_ss(*(device const packed_char4 *)(p3 + 2u + l0), a0)\n"
    "                   + zl_dp4_ss(*(device const packed_char4 *)(p3 + 6u + l0), a1);\n"
    "            acc3 = fma(d3, (float)s3, acc3);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q4_k_q8_1_nr2(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR2_PROLOGUE\n"
    "    uint sub = lane & 7u;\n"
    "    uint il = sub >> 1;\n"
    "    uint half_idx = sub & 1u;\n"
    "    uint l_start = half_idx * 16u;\n"
    "    for (uint b = lane >> 3; b < p.bpr; b += 4u) {\n"
    "        device const ZlBlockQ8_1 *abl = A8 + b * 8u + il * 2u;\n"
    "        device const ZlBlockQ8_1 *abh = abl + 1u;\n"
    "        float dal = abl->d, dah = abh->d;\n"
    "        float al = dal * (float)abl->bsums[half_idx];\n"
    "        float ah = dah * (float)abh->bsums[half_idx];\n"
    "        ulong bo = (ulong)b * 144u;\n"
    "        device const uchar *bp0 = w0 + bo;\n"
    "        device const uchar *bp1 = w1 + bo;\n"
    "        uchar s0l, m0l, s0h, m0h;\n"
    "        float d0 = (float)(*(device const half *)bp0), dm0 = (float)(*(device const half *)(bp0 + 2u));\n"
    "        zl_get_scale_min_k4(il * 2u, bp0 + 4u, s0l, m0l);\n"
    "        zl_get_scale_min_k4(il * 2u + 1u, bp0 + 4u, s0h, m0h);\n"
    "        float d0l = d0 * (float)s0l * dal, mm0l = dm0 * (float)m0l;\n"
    "        float d0h = d0 * (float)s0h * dah, mm0h = dm0 * (float)m0h;\n"
    "        float d1l = 0.0f, mm1l = 0.0f, d1h = 0.0f, mm1h = 0.0f;\n"
    "        if (has_r1) {\n"
    "            float d1 = (float)(*(device const half *)bp1), dm1 = (float)(*(device const half *)(bp1 + 2u));\n"
    "            uchar s1l, m1l, s1h, m1h;\n"
    "            zl_get_scale_min_k4(il * 2u, bp1 + 4u, s1l, m1l);\n"
    "            zl_get_scale_min_k4(il * 2u + 1u, bp1 + 4u, s1h, m1h);\n"
    "            d1l = d1 * (float)s1l * dal; mm1l = dm1 * (float)m1l;\n"
    "            d1h = d1 * (float)s1h * dah; mm1h = dm1 * (float)m1h;\n"
    "        }\n"
    "        uint qo = 16u + il * 32u + l_start;\n"
    "        int isl0 = 0, ish0 = 0, isl1 = 0, ish1 = 0;\n"
    "        for (uint l = 0u; l < 16u; l += 4u) {\n"
    "            packed_char4 a0 = *(device const packed_char4 *)(abl->qs + l_start + l);\n"
    "            packed_char4 a1 = *(device const packed_char4 *)(abh->qs + l_start + l);\n"
    "            packed_uchar4 q0 = *(device const packed_uchar4 *)(bp0 + qo + l);\n"
    "            isl0 += zl_dp4_us(packed_uchar4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu), a0);\n"
    "            ish0 += zl_dp4_us(packed_uchar4(q0.x >> 4,    q0.y >> 4,    q0.z >> 4,    q0.w >> 4),    a1);\n"
    "            if (has_r1) {\n"
    "                packed_uchar4 q1 = *(device const packed_uchar4 *)(bp1 + qo + l);\n"
    "                isl1 += zl_dp4_us(packed_uchar4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu), a0);\n"
    "                ish1 += zl_dp4_us(packed_uchar4(q1.x >> 4,    q1.y >> 4,    q1.z >> 4,    q1.w >> 4),    a1);\n"
    "            }\n"
    "        }\n"
    "        acc0 = fma(d0l, (float)isl0, fma(d0h, (float)ish0, acc0)) - (mm0l * al + mm0h * ah);\n"
    "        if (has_r1) acc1 = fma(d1l, (float)isl1, fma(d1h, (float)ish1, acc1)) - (mm1l * al + mm1h * ah);\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q4_k_q8_1_nr4(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR4_PROLOGUE\n"
    "    uint sub = lane & 7u;\n"
    "    uint il = sub >> 1;\n"
    "    uint half_idx = sub & 1u;\n"
    "    uint l_start = half_idx * 16u;\n"
    "    for (uint b = lane >> 3; b < p.bpr; b += 4u) {\n"
    "        device const ZlBlockQ8_1 *abl = A8 + b * 8u + il * 2u;\n"
    "        device const ZlBlockQ8_1 *abh = abl + 1u;\n"
    "        float dal = abl->d, dah = abh->d;\n"
    "        float al = dal * (float)abl->bsums[half_idx];\n"
    "        float ah = dah * (float)abh->bsums[half_idx];\n"
    "        ulong bo = (ulong)b * 144u;\n"
    "        device const uchar *bp0 = w0 + bo;\n"
    "        device const uchar *bp1 = w1 + bo;\n"
    "        device const uchar *bp2 = w2 + bo;\n"
    "        device const uchar *bp3 = w3 + bo;\n"
    "        float d0l, mm0l, d0h, mm0h, d1l = 0.0f, mm1l = 0.0f, d1h = 0.0f, mm1h = 0.0f;\n"
    "        float d2l = 0.0f, mm2l = 0.0f, d2h = 0.0f, mm2h = 0.0f, d3l = 0.0f, mm3l = 0.0f, d3h = 0.0f, mm3h = 0.0f;\n"
    "        uchar sl, ml, sh, mh;\n"
    "        float d = (float)(*(device const half *)bp0), dm = (float)(*(device const half *)(bp0 + 2u));\n"
    "        zl_get_scale_min_k4(il * 2u, bp0 + 4u, sl, ml); zl_get_scale_min_k4(il * 2u + 1u, bp0 + 4u, sh, mh);\n"
    "        d0l = d * (float)sl * dal; mm0l = dm * (float)ml; d0h = d * (float)sh * dah; mm0h = dm * (float)mh;\n"
    "        if (h1) { d = (float)(*(device const half *)bp1); dm = (float)(*(device const half *)(bp1 + 2u)); zl_get_scale_min_k4(il * 2u, bp1 + 4u, sl, ml); zl_get_scale_min_k4(il * 2u + 1u, bp1 + 4u, sh, mh); d1l = d * (float)sl * dal; mm1l = dm * (float)ml; d1h = d * (float)sh * dah; mm1h = dm * (float)mh; }\n"
    "        if (h2) { d = (float)(*(device const half *)bp2); dm = (float)(*(device const half *)(bp2 + 2u)); zl_get_scale_min_k4(il * 2u, bp2 + 4u, sl, ml); zl_get_scale_min_k4(il * 2u + 1u, bp2 + 4u, sh, mh); d2l = d * (float)sl * dal; mm2l = dm * (float)ml; d2h = d * (float)sh * dah; mm2h = dm * (float)mh; }\n"
    "        if (h3) { d = (float)(*(device const half *)bp3); dm = (float)(*(device const half *)(bp3 + 2u)); zl_get_scale_min_k4(il * 2u, bp3 + 4u, sl, ml); zl_get_scale_min_k4(il * 2u + 1u, bp3 + 4u, sh, mh); d3l = d * (float)sl * dal; mm3l = dm * (float)ml; d3h = d * (float)sh * dah; mm3h = dm * (float)mh; }\n"
    "        uint qo = 16u + il * 32u + l_start;\n"
    "        int isl0 = 0, ish0 = 0, isl1 = 0, ish1 = 0, isl2 = 0, ish2 = 0, isl3 = 0, ish3 = 0;\n"
    "        for (uint l = 0u; l < 16u; l += 4u) {\n"
    "            packed_char4 a0 = *(device const packed_char4 *)(abl->qs + l_start + l);\n"
    "            packed_char4 a1 = *(device const packed_char4 *)(abh->qs + l_start + l);\n"
    "            packed_uchar4 q0 = *(device const packed_uchar4 *)(bp0 + qo + l);\n"
    "            isl0 += zl_dp4_us(packed_uchar4(q0.x & 0x0Fu, q0.y & 0x0Fu, q0.z & 0x0Fu, q0.w & 0x0Fu), a0);\n"
    "            ish0 += zl_dp4_us(packed_uchar4(q0.x >> 4,    q0.y >> 4,    q0.z >> 4,    q0.w >> 4),    a1);\n"
    "            if (h1) { packed_uchar4 q1 = *(device const packed_uchar4 *)(bp1 + qo + l); isl1 += zl_dp4_us(packed_uchar4(q1.x & 0x0Fu, q1.y & 0x0Fu, q1.z & 0x0Fu, q1.w & 0x0Fu), a0); ish1 += zl_dp4_us(packed_uchar4(q1.x >> 4, q1.y >> 4, q1.z >> 4, q1.w >> 4), a1); }\n"
    "            if (h2) { packed_uchar4 q2 = *(device const packed_uchar4 *)(bp2 + qo + l); isl2 += zl_dp4_us(packed_uchar4(q2.x & 0x0Fu, q2.y & 0x0Fu, q2.z & 0x0Fu, q2.w & 0x0Fu), a0); ish2 += zl_dp4_us(packed_uchar4(q2.x >> 4, q2.y >> 4, q2.z >> 4, q2.w >> 4), a1); }\n"
    "            if (h3) { packed_uchar4 q3 = *(device const packed_uchar4 *)(bp3 + qo + l); isl3 += zl_dp4_us(packed_uchar4(q3.x & 0x0Fu, q3.y & 0x0Fu, q3.z & 0x0Fu, q3.w & 0x0Fu), a0); ish3 += zl_dp4_us(packed_uchar4(q3.x >> 4, q3.y >> 4, q3.z >> 4, q3.w >> 4), a1); }\n"
    "        }\n"
    "        acc0 = fma(d0l, (float)isl0, fma(d0h, (float)ish0, acc0)) - (mm0l * al + mm0h * ah);\n"
    "        if (h1) acc1 = fma(d1l, (float)isl1, fma(d1h, (float)ish1, acc1)) - (mm1l * al + mm1h * ah);\n"
    "        if (h2) acc2 = fma(d2l, (float)isl2, fma(d2h, (float)ish2, acc2)) - (mm2l * al + mm2h * ah);\n"
    "        if (h3) acc3 = fma(d3l, (float)isl3, fma(d3h, (float)ish3, acc3)) - (mm3l * al + mm3h * ah);\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q6_k_q8_1_nr2(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR2_PROLOGUE\n"
    "    uint sub = lane & 7u;\n"
    "    uint n = sub >> 2;\n"
    "    uint l_start = (sub & 3u) * 8u;\n"
    "    uint is = l_start >> 4;\n"
    "    for (uint b = lane >> 3; b < p.bpr; b += 4u) {\n"
    "        device const ZlBlockQ8_1 *ab0 = A8 + b * 8u + n * 4u;\n"
    "        float da0 = ab0[0].d, da1 = ab0[1].d, da2 = ab0[2].d, da3 = ab0[3].d;\n"
    "        ulong bo = (ulong)b * 210u;\n"
    "        device const uchar *bp0 = w0 + bo;\n"
    "        device const uchar *bp1 = w1 + bo;\n"
    "        float d0 = (float)(*(device const half *)(bp0 + 208u));\n"
    "        float d1 = has_r1 ? (float)(*(device const half *)(bp1 + 208u)) : 0.0f;\n"
    "        uint qlo = n * 64u, qho = 128u + n * 32u, sco = 192u + n * 8u;\n"
    "        int s00 = 0, s01 = 0, s02 = 0, s03 = 0;\n"
    "        int s10 = 0, s11 = 0, s12 = 0, s13 = 0;\n"
    "        for (uint j = 0u; j < 8u; j += 4u) {\n"
    "            uint l = l_start + j;\n"
    "            packed_char4 a0 = *(device const packed_char4 *)(ab0[0].qs + l);\n"
    "            packed_char4 a1 = *(device const packed_char4 *)(ab0[1].qs + l);\n"
    "            packed_char4 a2 = *(device const packed_char4 *)(ab0[2].qs + l);\n"
    "            packed_char4 a3 = *(device const packed_char4 *)(ab0[3].qs + l);\n"
    "            packed_uchar4 hv = *(device const packed_uchar4 *)(bp0 + qho + l);\n"
    "            packed_uchar4 la = *(device const packed_uchar4 *)(bp0 + qlo + l);\n"
    "            packed_uchar4 lb = *(device const packed_uchar4 *)(bp0 + qlo + l + 32u);\n"
    "            s00 += zl_dp4_ss(packed_char4((char)((int)((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4)) - 32), (char)((int)((la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4)) - 32), (char)((int)((la.z & 0x0Fu) | (((hv.z >> 0) & 3u) << 4)) - 32), (char)((int)((la.w & 0x0Fu) | (((hv.w >> 0) & 3u) << 4)) - 32)), a0);\n"
    "            s01 += zl_dp4_ss(packed_char4((char)((int)((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4)) - 32), (char)((int)((lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4)) - 32), (char)((int)((lb.z & 0x0Fu) | (((hv.z >> 2) & 3u) << 4)) - 32), (char)((int)((lb.w & 0x0Fu) | (((hv.w >> 2) & 3u) << 4)) - 32)), a1);\n"
    "            s02 += zl_dp4_ss(packed_char4((char)((int)((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4)) - 32), (char)((int)((la.y >> 4)    | (((hv.y >> 4) & 3u) << 4)) - 32), (char)((int)((la.z >> 4)    | (((hv.z >> 4) & 3u) << 4)) - 32), (char)((int)((la.w >> 4)    | (((hv.w >> 4) & 3u) << 4)) - 32)), a2);\n"
    "            s03 += zl_dp4_ss(packed_char4((char)((int)((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4)) - 32), (char)((int)((lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4)) - 32), (char)((int)((lb.z >> 4)    | (((hv.z >> 6) & 3u) << 4)) - 32), (char)((int)((lb.w >> 4)    | (((hv.w >> 6) & 3u) << 4)) - 32)), a3);\n"
    "            if (has_r1) {\n"
    "                hv = *(device const packed_uchar4 *)(bp1 + qho + l); la = *(device const packed_uchar4 *)(bp1 + qlo + l); lb = *(device const packed_uchar4 *)(bp1 + qlo + l + 32u);\n"
    "                s10 += zl_dp4_ss(packed_char4((char)((int)((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4)) - 32), (char)((int)((la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4)) - 32), (char)((int)((la.z & 0x0Fu) | (((hv.z >> 0) & 3u) << 4)) - 32), (char)((int)((la.w & 0x0Fu) | (((hv.w >> 0) & 3u) << 4)) - 32)), a0);\n"
    "                s11 += zl_dp4_ss(packed_char4((char)((int)((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4)) - 32), (char)((int)((lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4)) - 32), (char)((int)((lb.z & 0x0Fu) | (((hv.z >> 2) & 3u) << 4)) - 32), (char)((int)((lb.w & 0x0Fu) | (((hv.w >> 2) & 3u) << 4)) - 32)), a1);\n"
    "                s12 += zl_dp4_ss(packed_char4((char)((int)((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4)) - 32), (char)((int)((la.y >> 4)    | (((hv.y >> 4) & 3u) << 4)) - 32), (char)((int)((la.z >> 4)    | (((hv.z >> 4) & 3u) << 4)) - 32), (char)((int)((la.w >> 4)    | (((hv.w >> 4) & 3u) << 4)) - 32)), a2);\n"
    "                s13 += zl_dp4_ss(packed_char4((char)((int)((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4)) - 32), (char)((int)((lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4)) - 32), (char)((int)((lb.z >> 4)    | (((hv.z >> 6) & 3u) << 4)) - 32), (char)((int)((lb.w >> 4)    | (((hv.w >> 6) & 3u) << 4)) - 32)), a3);\n"
    "            }\n"
    "        }\n"
    "        device const char *sc = (device const char *)(bp0 + sco);\n"
    "        acc0 = fma(d0, fma((float)sc[is + 0u] * da0, (float)s00, fma((float)sc[is + 2u] * da1, (float)s01, fma((float)sc[is + 4u] * da2, (float)s02, (float)sc[is + 6u] * da3 * (float)s03))), acc0);\n"
    "        if (has_r1) {\n"
    "            sc = (device const char *)(bp1 + sco);\n"
    "            acc1 = fma(d1, fma((float)sc[is + 0u] * da0, (float)s10, fma((float)sc[is + 2u] * da1, (float)s11, fma((float)sc[is + 4u] * da2, (float)s12, (float)sc[is + 6u] * da3 * (float)s13))), acc1);\n"
    "        }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR2_EPILOGUE\n"
    "}\n"
    "\n"
    "kernel void zl_gemv_q6_k_q8_1_nr4(\n"
    "    device const ZlBlockQ8_1 *A8 [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *C [[buffer(2)]],\n"
    "    constant GgufParams &p [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    ZL_Q81_NR4_PROLOGUE\n"
    "    uint sub = lane & 7u;\n"
    "    uint n = sub >> 2;\n"
    "    uint l_start = (sub & 3u) * 8u;\n"
    "    uint is = l_start >> 4;\n"
    "    for (uint b = lane >> 3; b < p.bpr; b += 4u) {\n"
    "        device const ZlBlockQ8_1 *ab0 = A8 + b * 8u + n * 4u;\n"
    "        float da0 = ab0[0].d, da1 = ab0[1].d, da2 = ab0[2].d, da3 = ab0[3].d;\n"
    "        ulong bo = (ulong)b * 210u;\n"
    "        device const uchar *bp0 = w0 + bo;\n"
    "        device const uchar *bp1 = w1 + bo;\n"
    "        device const uchar *bp2 = w2 + bo;\n"
    "        device const uchar *bp3 = w3 + bo;\n"
    "        float d0 = (float)(*(device const half *)(bp0 + 208u));\n"
    "        float d1 = h1 ? (float)(*(device const half *)(bp1 + 208u)) : 0.0f;\n"
    "        float d2 = h2 ? (float)(*(device const half *)(bp2 + 208u)) : 0.0f;\n"
    "        float d3 = h3 ? (float)(*(device const half *)(bp3 + 208u)) : 0.0f;\n"
    "        uint qlo = n * 64u, qho = 128u + n * 32u, sco = 192u + n * 8u;\n"
    "        int s00 = 0, s01 = 0, s02 = 0, s03 = 0;\n"
    "        int s10 = 0, s11 = 0, s12 = 0, s13 = 0;\n"
    "        int s20 = 0, s21 = 0, s22 = 0, s23 = 0;\n"
    "        int s30 = 0, s31 = 0, s32 = 0, s33 = 0;\n"
    "        for (uint j = 0u; j < 8u; j += 4u) {\n"
    "            uint l = l_start + j;\n"
    "            packed_char4 a0 = *(device const packed_char4 *)(ab0[0].qs + l);\n"
    "            packed_char4 a1 = *(device const packed_char4 *)(ab0[1].qs + l);\n"
    "            packed_char4 a2 = *(device const packed_char4 *)(ab0[2].qs + l);\n"
    "            packed_char4 a3 = *(device const packed_char4 *)(ab0[3].qs + l);\n"
    "            packed_uchar4 hv = *(device const packed_uchar4 *)(bp0 + qho + l);\n"
    "            packed_uchar4 la = *(device const packed_uchar4 *)(bp0 + qlo + l);\n"
    "            packed_uchar4 lb = *(device const packed_uchar4 *)(bp0 + qlo + l + 32u);\n"
    "            s00 += zl_dp4_ss(packed_char4((char)((int)((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4)) - 32), (char)((int)((la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4)) - 32), (char)((int)((la.z & 0x0Fu) | (((hv.z >> 0) & 3u) << 4)) - 32), (char)((int)((la.w & 0x0Fu) | (((hv.w >> 0) & 3u) << 4)) - 32)), a0);\n"
    "            s01 += zl_dp4_ss(packed_char4((char)((int)((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4)) - 32), (char)((int)((lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4)) - 32), (char)((int)((lb.z & 0x0Fu) | (((hv.z >> 2) & 3u) << 4)) - 32), (char)((int)((lb.w & 0x0Fu) | (((hv.w >> 2) & 3u) << 4)) - 32)), a1);\n"
    "            s02 += zl_dp4_ss(packed_char4((char)((int)((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4)) - 32), (char)((int)((la.y >> 4)    | (((hv.y >> 4) & 3u) << 4)) - 32), (char)((int)((la.z >> 4)    | (((hv.z >> 4) & 3u) << 4)) - 32), (char)((int)((la.w >> 4)    | (((hv.w >> 4) & 3u) << 4)) - 32)), a2);\n"
    "            s03 += zl_dp4_ss(packed_char4((char)((int)((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4)) - 32), (char)((int)((lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4)) - 32), (char)((int)((lb.z >> 4)    | (((hv.z >> 6) & 3u) << 4)) - 32), (char)((int)((lb.w >> 4)    | (((hv.w >> 6) & 3u) << 4)) - 32)), a3);\n"
    "            if (h1) {\n"
    "                hv = *(device const packed_uchar4 *)(bp1 + qho + l); la = *(device const packed_uchar4 *)(bp1 + qlo + l); lb = *(device const packed_uchar4 *)(bp1 + qlo + l + 32u);\n"
    "                s10 += zl_dp4_ss(packed_char4((char)((int)((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4)) - 32), (char)((int)((la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4)) - 32), (char)((int)((la.z & 0x0Fu) | (((hv.z >> 0) & 3u) << 4)) - 32), (char)((int)((la.w & 0x0Fu) | (((hv.w >> 0) & 3u) << 4)) - 32)), a0);\n"
    "                s11 += zl_dp4_ss(packed_char4((char)((int)((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4)) - 32), (char)((int)((lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4)) - 32), (char)((int)((lb.z & 0x0Fu) | (((hv.z >> 2) & 3u) << 4)) - 32), (char)((int)((lb.w & 0x0Fu) | (((hv.w >> 2) & 3u) << 4)) - 32)), a1);\n"
    "                s12 += zl_dp4_ss(packed_char4((char)((int)((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4)) - 32), (char)((int)((la.y >> 4)    | (((hv.y >> 4) & 3u) << 4)) - 32), (char)((int)((la.z >> 4)    | (((hv.z >> 4) & 3u) << 4)) - 32), (char)((int)((la.w >> 4)    | (((hv.w >> 4) & 3u) << 4)) - 32)), a2);\n"
    "                s13 += zl_dp4_ss(packed_char4((char)((int)((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4)) - 32), (char)((int)((lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4)) - 32), (char)((int)((lb.z >> 4)    | (((hv.z >> 6) & 3u) << 4)) - 32), (char)((int)((lb.w >> 4)    | (((hv.w >> 6) & 3u) << 4)) - 32)), a3);\n"
    "            }\n"
    "            if (h2) {\n"
    "                hv = *(device const packed_uchar4 *)(bp2 + qho + l); la = *(device const packed_uchar4 *)(bp2 + qlo + l); lb = *(device const packed_uchar4 *)(bp2 + qlo + l + 32u);\n"
    "                s20 += zl_dp4_ss(packed_char4((char)((int)((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4)) - 32), (char)((int)((la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4)) - 32), (char)((int)((la.z & 0x0Fu) | (((hv.z >> 0) & 3u) << 4)) - 32), (char)((int)((la.w & 0x0Fu) | (((hv.w >> 0) & 3u) << 4)) - 32)), a0);\n"
    "                s21 += zl_dp4_ss(packed_char4((char)((int)((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4)) - 32), (char)((int)((lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4)) - 32), (char)((int)((lb.z & 0x0Fu) | (((hv.z >> 2) & 3u) << 4)) - 32), (char)((int)((lb.w & 0x0Fu) | (((hv.w >> 2) & 3u) << 4)) - 32)), a1);\n"
    "                s22 += zl_dp4_ss(packed_char4((char)((int)((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4)) - 32), (char)((int)((la.y >> 4)    | (((hv.y >> 4) & 3u) << 4)) - 32), (char)((int)((la.z >> 4)    | (((hv.z >> 4) & 3u) << 4)) - 32), (char)((int)((la.w >> 4)    | (((hv.w >> 4) & 3u) << 4)) - 32)), a2);\n"
    "                s23 += zl_dp4_ss(packed_char4((char)((int)((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4)) - 32), (char)((int)((lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4)) - 32), (char)((int)((lb.z >> 4)    | (((hv.z >> 6) & 3u) << 4)) - 32), (char)((int)((lb.w >> 4)    | (((hv.w >> 6) & 3u) << 4)) - 32)), a3);\n"
    "            }\n"
    "            if (h3) {\n"
    "                hv = *(device const packed_uchar4 *)(bp3 + qho + l); la = *(device const packed_uchar4 *)(bp3 + qlo + l); lb = *(device const packed_uchar4 *)(bp3 + qlo + l + 32u);\n"
    "                s30 += zl_dp4_ss(packed_char4((char)((int)((la.x & 0x0Fu) | (((hv.x >> 0) & 3u) << 4)) - 32), (char)((int)((la.y & 0x0Fu) | (((hv.y >> 0) & 3u) << 4)) - 32), (char)((int)((la.z & 0x0Fu) | (((hv.z >> 0) & 3u) << 4)) - 32), (char)((int)((la.w & 0x0Fu) | (((hv.w >> 0) & 3u) << 4)) - 32)), a0);\n"
    "                s31 += zl_dp4_ss(packed_char4((char)((int)((lb.x & 0x0Fu) | (((hv.x >> 2) & 3u) << 4)) - 32), (char)((int)((lb.y & 0x0Fu) | (((hv.y >> 2) & 3u) << 4)) - 32), (char)((int)((lb.z & 0x0Fu) | (((hv.z >> 2) & 3u) << 4)) - 32), (char)((int)((lb.w & 0x0Fu) | (((hv.w >> 2) & 3u) << 4)) - 32)), a1);\n"
    "                s32 += zl_dp4_ss(packed_char4((char)((int)((la.x >> 4)    | (((hv.x >> 4) & 3u) << 4)) - 32), (char)((int)((la.y >> 4)    | (((hv.y >> 4) & 3u) << 4)) - 32), (char)((int)((la.z >> 4)    | (((hv.z >> 4) & 3u) << 4)) - 32), (char)((int)((la.w >> 4)    | (((hv.w >> 4) & 3u) << 4)) - 32)), a2);\n"
    "                s33 += zl_dp4_ss(packed_char4((char)((int)((lb.x >> 4)    | (((hv.x >> 6) & 3u) << 4)) - 32), (char)((int)((lb.y >> 4)    | (((hv.y >> 6) & 3u) << 4)) - 32), (char)((int)((lb.z >> 4)    | (((hv.z >> 6) & 3u) << 4)) - 32), (char)((int)((lb.w >> 4)    | (((hv.w >> 6) & 3u) << 4)) - 32)), a3);\n"
    "            }\n"
    "        }\n"
    "        device const char *sc = (device const char *)(bp0 + sco);\n"
    "        acc0 = fma(d0, fma((float)sc[is + 0u] * da0, (float)s00, fma((float)sc[is + 2u] * da1, (float)s01, fma((float)sc[is + 4u] * da2, (float)s02, (float)sc[is + 6u] * da3 * (float)s03))), acc0);\n"
    "        if (h1) { sc = (device const char *)(bp1 + sco); acc1 = fma(d1, fma((float)sc[is + 0u] * da0, (float)s10, fma((float)sc[is + 2u] * da1, (float)s11, fma((float)sc[is + 4u] * da2, (float)s12, (float)sc[is + 6u] * da3 * (float)s13))), acc1); }\n"
    "        if (h2) { sc = (device const char *)(bp2 + sco); acc2 = fma(d2, fma((float)sc[is + 0u] * da0, (float)s20, fma((float)sc[is + 2u] * da1, (float)s21, fma((float)sc[is + 4u] * da2, (float)s22, (float)sc[is + 6u] * da3 * (float)s23))), acc2); }\n"
    "        if (h3) { sc = (device const char *)(bp3 + sco); acc3 = fma(d3, fma((float)sc[is + 0u] * da0, (float)s30, fma((float)sc[is + 2u] * da1, (float)s31, fma((float)sc[is + 4u] * da2, (float)s32, (float)sc[is + 6u] * da3 * (float)s33))), acc3); }\n"
    "    }\n"
    "    ZL_GGUF_GEMV_NR4_EPILOGUE\n"
    "}\n";

typedef struct {
    float d;
    int16_t bsums[2];
    int8_t qs[32];
} ZlBlockQ8_1;
_Static_assert(sizeof(ZlBlockQ8_1) == 40, "ZlBlockQ8_1 must be 40 bytes");

typedef struct {
    uint64_t w_byte_off;
    uint32_t K;
    uint32_t bpr;
    uint32_t N;
    uint32_t c_off;
    uint32_t a_off;
    uint32_t row_bytes;
} ZlGgufParams;

typedef struct {
    uint64_t w_off[3];
    uint32_t row_bytes[3];
    uint32_t n_end[3];
    uint32_t type[3];
    uint32_t bpr[3];
    uint32_t K;
    uint32_t c_off;
    uint32_t a_off;
} ZlGgufMulti3Params;

static int zelo_gguf_type_info(
    int64_t ggml_type,
    int64_t *out_blk_sz,
    int64_t *out_blk_bytes,
    const char **out_dq_kernel,
    const char **out_gemv_kernel,
    const char **out_gemv_nr4_kernel,
    const char **out_gemv_q8_1_nr2,
    const char **out_gemv_q8_1_nr4,
    const char **out_fmpp_128x128,
    const char **out_fmpp_128x64,
    const char **out_fmpp_64x128,
    const char **out_fmpp_32x64
) {
    *out_gemv_nr4_kernel = NULL;
    *out_gemv_q8_1_nr2 = NULL;
    *out_gemv_q8_1_nr4 = NULL;
    *out_fmpp_128x128 = NULL;
    *out_fmpp_128x64 = NULL;
    *out_fmpp_64x128 = NULL;
    *out_fmpp_32x64 = NULL;
    switch (ggml_type) {
        case 1:  *out_blk_sz = 1;   *out_blk_bytes = 2;   *out_dq_kernel = NULL;                           *out_gemv_kernel = "zl_gemv_gguf_f16";  return 1;
        case 2:  *out_blk_sz = 32;  *out_blk_bytes = 18;  *out_dq_kernel = "zl_dequant_gguf_q4_0_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q4_0"; *out_gemv_nr4_kernel = "zl_gemv_gguf_q4_0_nr4"; *out_gemv_q8_1_nr2 = "zl_gemv_q4_0_q8_1_nr2"; *out_gemv_q8_1_nr4 = "zl_gemv_q4_0_q8_1_nr4"; *out_fmpp_128x128 = "zl_fused_mpp_q4_0_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q4_0_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q4_0_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q4_0_32x64"; return 1;
        case 3:  *out_blk_sz = 32;  *out_blk_bytes = 20;  *out_dq_kernel = "zl_dequant_gguf_q4_1_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q4_1"; *out_fmpp_128x128 = "zl_fused_mpp_q4_1_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q4_1_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q4_1_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q4_1_32x64"; return 1;
        case 6:  *out_blk_sz = 32;  *out_blk_bytes = 22;  *out_dq_kernel = "zl_dequant_gguf_q5_0_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q5_0"; *out_fmpp_128x128 = "zl_fused_mpp_q5_0_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q5_0_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q5_0_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q5_0_32x64"; return 1;
        case 7:  *out_blk_sz = 32;  *out_blk_bytes = 24;  *out_dq_kernel = "zl_dequant_gguf_q5_1_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q5_1"; *out_fmpp_128x128 = "zl_fused_mpp_q5_1_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q5_1_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q5_1_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q5_1_32x64"; return 1;
        case 8:  *out_blk_sz = 32;  *out_blk_bytes = 34;  *out_dq_kernel = "zl_dequant_gguf_q8_0_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q8_0"; *out_gemv_nr4_kernel = "zl_gemv_gguf_q8_0_nr4"; *out_gemv_q8_1_nr2 = "zl_gemv_q8_0_q8_1_nr2"; *out_gemv_q8_1_nr4 = "zl_gemv_q8_0_q8_1_nr4"; *out_fmpp_128x128 = "zl_fused_mpp_q8_0_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q8_0_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q8_0_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q8_0_32x64"; return 1;
        case 12: *out_blk_sz = 256; *out_blk_bytes = 144; *out_dq_kernel = "zl_dequant_gguf_q4_k_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q4_k"; *out_gemv_nr4_kernel = "zl_gemv_gguf_q4_k_nr4"; *out_gemv_q8_1_nr2 = "zl_gemv_q4_k_q8_1_nr2"; *out_gemv_q8_1_nr4 = "zl_gemv_q4_k_q8_1_nr4"; *out_fmpp_128x128 = "zl_fused_mpp_q4_k_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q4_k_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q4_k_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q4_k_32x64"; return 1;
        case 13: *out_blk_sz = 256; *out_blk_bytes = 176; *out_dq_kernel = "zl_dequant_gguf_q5_k_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q5_k"; *out_fmpp_128x128 = "zl_fused_mpp_q5_k_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q5_k_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q5_k_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q5_k_32x64"; return 1;
        case 14: *out_blk_sz = 256; *out_blk_bytes = 210; *out_dq_kernel = "zl_dequant_gguf_q6_k_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_q6_k"; *out_gemv_nr4_kernel = "zl_gemv_gguf_q6_k_nr4"; *out_gemv_q8_1_nr2 = "zl_gemv_q6_k_q8_1_nr2"; *out_gemv_q8_1_nr4 = "zl_gemv_q6_k_q8_1_nr4"; *out_fmpp_128x128 = "zl_fused_mpp_q6_k_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_q6_k_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_q6_k_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_q6_k_32x64"; return 1;
        case 30: *out_blk_sz = 1;   *out_blk_bytes = 2;   *out_dq_kernel = "zl_dequant_gguf_bf16_to_f16";  *out_gemv_kernel = "zl_gemv_gguf_bf16"; *out_fmpp_128x128 = "zl_fused_mpp_bf16_128x128"; *out_fmpp_128x64 = "zl_fused_mpp_bf16_128x64"; *out_fmpp_64x128 = "zl_fused_mpp_bf16_64x128"; *out_fmpp_32x64 = "zl_fused_mpp_bf16_32x64"; return 1;
        default: return 0;
    }
}

void zelo_gpu_matmul_gguf_off(
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *w_u8_ptr,  int64_t w_len, int64_t w_byte_off,
    int64_t ggml_type,
    int64_t M,
    int64_t N,
    int64_t K
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (w_byte_off < 0 || (w_byte_off & 15) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_gguf_off.w_byte_off_align16", w_byte_off, 16);
    }
    int64_t blk_sz = 0, blk_bytes = 0;
    const char *dq_name = NULL;
    const char *gemv_name = NULL;
    const char *gemv_nr4_name = NULL;
    const char *gemv_q8_1_nr2 = NULL;
    const char *gemv_q8_1_nr4 = NULL;
    const char *fmpp_128x128 = NULL;
    const char *fmpp_128x64 = NULL;
    const char *fmpp_64x128 = NULL;
    const char *fmpp_32x64 = NULL;
    if (!zelo_gguf_type_info(ggml_type, &blk_sz, &blk_bytes, &dq_name, &gemv_name, &gemv_nr4_name, &gemv_q8_1_nr2, &gemv_q8_1_nr4, &fmpp_128x128, &fmpp_128x64, &fmpp_64x128, &fmpp_32x64)) {
        zelo_gpu_bounds_trap("gpu_matmul_gguf_off.unsupported_type", ggml_type, 30);
    }
    if ((K % blk_sz) != 0) {
        zelo_gpu_bounds_trap("gpu_matmul_gguf_off.K_block_align", K, blk_sz);
    }
    int64_t bpr = K / blk_sz;
    if (bpr > INT64_MAX / blk_bytes) {
        zelo_gpu_bounds_trap("gpu_matmul_gguf_off.row_bytes_overflow", bpr, blk_bytes);
    }
    int64_t row_bytes = bpr * blk_bytes;
    if (!w_u8_ptr || w_len <= 0 || (uint64_t)N > (uint64_t)INT32_MAX || (uint64_t)row_bytes > (uint64_t)UINT32_MAX) {
        zelo_gpu_bounds_trap("gpu_matmul_gguf_off.W_dims", N, row_bytes);
    }
    if (N > INT64_MAX / row_bytes || w_byte_off > INT64_MAX - N * row_bytes || w_byte_off + N * row_bytes > w_len) {
        zelo_gpu_bounds_trap("gpu_matmul_gguf_off.W_bounds", w_byte_off + N * row_bytes, w_len);
    }
    size_t c_bytes = zelo_check_gpu_slice("gpu_matmul_gguf_off.C", c_f32_ptr, c_len, c_off, M, N, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t a_bytes = zelo_check_gpu_slice("gpu_matmul_gguf_off.A", a_f16_ptr, a_len, a_off, M, K, 2, UINT32_MAX, INT32_MAX);
    size_t w_bytes = (size_t)w_len;

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    void *batch_ptrs[3] = { a_f16_ptr, w_u8_ptr, c_f32_ptr };
    size_t batch_lens[3] = { a_bytes, w_bytes, c_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);

    @autoreleasepool {
        id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
        id<MTLBuffer> bufW = zelo_wrap_buffer_locked(w_u8_ptr, w_bytes, 0);
        id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);

        if (M == 1) {
            ZlGgufParams p = {
                (uint64_t)w_byte_off,
                (uint32_t)K,
                (uint32_t)bpr,
                (uint32_t)N,
                (uint32_t)c_off,
                (uint32_t)a_off,
                (uint32_t)row_bytes
            };
            BOOL use_nr4 = (N >= 1536) && (gemv_nr4_name != NULL);
            const char *pick_gemv = use_nr4 ? gemv_nr4_name : gemv_name;
            id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GGUF_MSL, pick_gemv);
            zelo_ensure_encoder_locked();
            zelo_enc_set_pso_locked(pso);
            zelo_enc_set_buf_locked(bufA, 0);
            zelo_enc_set_buf_locked(bufW, 1);
            zelo_enc_set_buf_locked(bufC, 2);
            zelo_enc_set_bytes_locked(&p, sizeof(p), 3);
            NSUInteger rows_per_tg = (ggml_type == 1 || ggml_type == 30) ? 16 : 8;
            NSUInteger tg_threads = use_nr4 ? 64 : 128;
            NSUInteger groups = (NSUInteger)(((uint64_t)N - 1) / rows_per_tg + 1);
            [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
            pthread_mutex_unlock(&g_metal_mu);
            return;
        }

        // Prefill / batch GEMM (M >= 2)
        zelo_invalidate_q8_1_cache_locked();
        if (ggml_type == 1) {
            // Native F16 [N, K]: run MPP NT directly on bufW with zero dequantization!
            uint32_t nt_dims[8] = {
                (uint32_t)M, (uint32_t)N, (uint32_t)K,
                (uint32_t)c_off, (uint32_t)a_off, (uint32_t)(w_byte_off >> 1), 0, (uint32_t)N
            };
#if defined(__MAC_26_0)
            if (@available(macOS 26.0, *)) {
                BOOL use128 = (M >= 128 && N >= 1024) || ((M >= 80) && (N >= 4096));
                BOOL use64x128 = (!use128) && (M >= 64) && (N >= 1024);
                const char *mpp_name = use128 ? "zl_mpp_gemm_f16_nt_128"
                                     : (use64x128 ? "zl_mpp_gemm_f16_nt_64x128" : "zl_mpp_gemm_f16_nt_32x64");
                id<MTLComputePipelineState> mpp_pso = zelo_get_pipeline_ex(ZELO_MPP_GEMM_MSL, mpp_name, YES);
                zelo_ensure_encoder_locked();
                zelo_enc_set_pso_locked(mpp_pso);
                zelo_enc_set_buf_locked(bufA, 0);
                zelo_enc_set_buf_locked(bufW, 1);
                zelo_enc_set_buf_locked(bufC, 2);
                zelo_enc_set_bytes_locked(nt_dims, sizeof(nt_dims), 3);
                if (use128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (use64x128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 32 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                pthread_mutex_unlock(&g_metal_mu);
                return;
            }
#endif
            id<MTLComputePipelineState> gen_pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_gemm_f16_nt_general");
            zelo_ensure_encoder_locked();
            zelo_enc_set_pso_locked(gen_pso);
            zelo_enc_set_buf_locked(bufA, 0);
            zelo_enc_set_buf_locked(bufW, 1);
            zelo_enc_set_buf_locked(bufC, 2);
            zelo_enc_set_bytes_locked(nt_dims, sizeof(nt_dims), 3);
            NSUInteger tgx = (NSUInteger)N < 16 ? (NSUInteger)N : 16;
            NSUInteger tgy = (NSUInteger)M < 16 ? (NSUInteger)M : 16;
            [g_active_enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];
            pthread_mutex_unlock(&g_metal_mu);
            return;
        }

#if defined(__MAC_26_0)
        // Fused On-Chip Threadgroup-SRAM Dequant + MPP cooperative_tensor Prefill (zero bufB16 DRAM round-trip!)
        if (@available(macOS 26.0, *)) {
            if (M >= 8 && (K & 63) == 0 && fmpp_128x128 != NULL && fmpp_128x64 != NULL && fmpp_64x128 != NULL && fmpp_32x64 != NULL) {
                BOOL use128x128 = (M >= 80) && (N >= 4096);
                BOOL use128x64 = (!use128x128) && (M >= 80) && (N >= 128);
                BOOL use64x128 = (!use128x128) && (!use128x64) && (M >= 48) && (N >= 1024);
                const char *fmpp_name = use128x128 ? fmpp_128x128
                                      : (use128x64 ? fmpp_128x64
                                      : (use64x128 ? fmpp_64x128 : fmpp_32x64));
                ZlGgufParams p = {
                    (uint64_t)w_byte_off,
                    (uint32_t)K,
                    (uint32_t)bpr,
                    (uint32_t)N,
                    (uint32_t)c_off,
                    (uint32_t)a_off,
                    (uint32_t)row_bytes
                };
                uint32_t m_dim = (uint32_t)M;
                id<MTLComputePipelineState> fmpp_pso = zelo_get_pipeline_ex(ZELO_FUSED_MPP_GGUF_MSL, fmpp_name, YES);
                zelo_ensure_encoder_locked();
                zelo_enc_set_pso_locked(fmpp_pso);
                zelo_enc_set_buf_locked(bufA, 0);
                zelo_enc_set_buf_locked(bufW, 1);
                zelo_enc_set_buf_locked(bufC, 2);
                zelo_enc_set_bytes_locked(&p, sizeof(p), 3);
                zelo_enc_set_bytes_locked(&m_dim, sizeof(m_dim), 4);
                if (use128x128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (use128x64) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (use64x128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)N - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 32 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                pthread_mutex_unlock(&g_metal_mu);
                return;
            }
        }
#endif

        // Fallback for M < 8 or (K & 63) != 0 or macOS < 26.0: dequant into bufB16 + MPP NT on same encoder
        uint64_t cap_elems = 64ULL * 1024ULL * 1024ULL;
        int64_t max_rows = (int64_t)(cap_elems / (uint64_t)K);
        max_rows = (max_rows / 128) * 128;
        if (max_rows < 128) max_rows = 128;
        int64_t alloc_rows = N < max_rows ? N : max_rows;
        id<MTLBuffer> bufB16 = zelo_get_dequant_f16_buf_locked((size_t)alloc_rows * (size_t)K * sizeof(uint16_t));
        id<MTLComputePipelineState> dq_pso = zelo_get_pipeline(ZELO_GGUF_MSL, dq_name);
        zelo_ensure_encoder_locked();

        for (int64_t n0 = 0; n0 < N; n0 += max_rows) {
            int64_t nc = (N - n0) < max_rows ? (N - n0) : max_rows;
            ZlGgufParams p = {
                (uint64_t)(w_byte_off + n0 * row_bytes),
                (uint32_t)K,
                (uint32_t)bpr,
                (uint32_t)nc,
                0,
                0,
                (uint32_t)row_bytes
            };
            zelo_enc_set_pso_locked(dq_pso);
            zelo_enc_set_buf_locked(bufW, 0);
            zelo_enc_set_buf_locked(bufB16, 1);
            zelo_enc_set_bytes_locked(&p, sizeof(p), 2);
            NSUInteger ubpr = (NSUInteger)bpr;
            NSUInteger tgx = ubpr >= 32 ? 32 : (ubpr >= 16 ? 16 : (ubpr >= 8 ? 8 : (ubpr >= 4 ? 4 : (ubpr >= 2 ? 2 : 1))));
            NSUInteger tgy = 256 / tgx;
            MTLSize dq_groups = MTLSizeMake((ubpr + tgx - 1) / tgx, ((NSUInteger)nc + tgy - 1) / tgy, 1);
            [g_active_enc dispatchThreadgroups:dq_groups threadsPerThreadgroup:MTLSizeMake(tgx, tgy, 1)];

            uint32_t nt_dims[8] = {
                (uint32_t)M, (uint32_t)N, (uint32_t)K,
                (uint32_t)c_off, (uint32_t)a_off, 0, (uint32_t)n0, (uint32_t)nc
            };
            BOOL dispatched = NO;
#if defined(__MAC_26_0)
            if (@available(macOS 26.0, *)) {
                BOOL use128 = (M >= 80) && (nc >= 1024);
                BOOL use64x128 = (!use128) && (M >= 64) && (nc >= 1024);
                const char *mpp_name = use128 ? "zl_mpp_gemm_f16_nt_128"
                                     : (use64x128 ? "zl_mpp_gemm_f16_nt_64x128" : "zl_mpp_gemm_f16_nt_32x64");
                id<MTLComputePipelineState> mpp_pso = zelo_get_pipeline_ex(ZELO_MPP_GEMM_MSL, mpp_name, YES);
                zelo_enc_set_pso_locked(mpp_pso);
                zelo_enc_set_buf_locked(bufA, 0);
                zelo_enc_set_buf_locked(bufB16, 1);
                zelo_enc_set_buf_locked(bufC, 2);
                zelo_enc_set_bytes_locked(nt_dims, sizeof(nt_dims), 3);
                if (use128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)nc - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (use64x128) {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)nc - 1) / 128 + 1), (NSUInteger)(((uint64_t)M - 1) / 64 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)nc - 1) / 64 + 1), (NSUInteger)(((uint64_t)M - 1) / 32 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                dispatched = YES;
            }
#endif
            if (!dispatched) {
                id<MTLComputePipelineState> gen_pso = zelo_get_pipeline(ZELO_GEMM_MSL, "zl_gemm_f16_nt_general");
                zelo_enc_set_pso_locked(gen_pso);
                zelo_enc_set_buf_locked(bufA, 0);
                zelo_enc_set_buf_locked(bufB16, 1);
                zelo_enc_set_buf_locked(bufC, 2);
                zelo_enc_set_bytes_locked(nt_dims, sizeof(nt_dims), 3);
                NSUInteger gtx = (NSUInteger)nc < 16 ? (NSUInteger)nc : 16;
                NSUInteger gty = (NSUInteger)M < 16 ? (NSUInteger)M : 16;
                [g_active_enc dispatchThreads:MTLSizeMake((NSUInteger)nc, (NSUInteger)M, 1)
                        threadsPerThreadgroup:MTLSizeMake(gtx, gty, 1)];
            }
        }
    }
    pthread_mutex_unlock(&g_metal_mu);
}

// ---------------------------------------------------------------------------
// Fused Multi-Projection GGUF QKV / Gate+Up (zero WAW barriers!)
// ---------------------------------------------------------------------------
static void zelo_gpu_matmul_gguf_multi3_impl(
    const char *op_name,
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *w_u8_ptr,  int64_t w_len,
    int64_t w0_off, int64_t t0, int64_t n0,
    int64_t w1_off, int64_t t1, int64_t n1,
    int64_t w2_off, int64_t t2, int64_t n2,
    int n_segs,
    int64_t M, int64_t K
) {
    if (M <= 0 || K <= 0) return;
    int64_t total_n = n0 + n1 + (n_segs == 3 ? n2 : 0);
    if (total_n <= 0) return;
    if (n0 <= 0 || n1 <= 0 || (n_segs == 3 && n2 <= 0)) {
        zelo_gpu_bounds_trap(op_name, n0, n1);
    }

    int64_t w_offs[3] = { w0_off, w1_off, n_segs == 3 ? w2_off : w1_off };
    int64_t types[3]  = { t0, t1, n_segs == 3 ? t2 : t1 };
    int64_t ns[3]     = { n0, n1, n_segs == 3 ? n2 : 0 };
    uint32_t row_bytes[3] = { 0, 0, 0 };
    uint32_t bprs[3] = { 0, 0, 0 };
    int supported_types = 1;

    for (int s = 0; s < n_segs; s++) {
        if (w_offs[s] < 0 || (w_offs[s] & 15) != 0) {
            supported_types = 0;
            break;
        }
        int64_t blk_sz = 0, blk_bytes = 0;
        const char *d1 = NULL, *d2 = NULL, *d3 = NULL, *d4 = NULL, *d5 = NULL;
        const char *d6 = NULL, *d7 = NULL, *d8 = NULL, *d9 = NULL;
        if (!zelo_gguf_type_info(types[s], &blk_sz, &blk_bytes, &d1, &d2, &d3, &d4, &d5, &d6, &d7, &d8, &d9)) {
            zelo_gpu_bounds_trap(op_name, types[s], 30);
        }
        if ((K % blk_sz) != 0) {
            zelo_gpu_bounds_trap(op_name, K, blk_sz);
        }
        int64_t bpr = K / blk_sz;
        if (bpr > INT64_MAX / blk_bytes) {
            zelo_gpu_bounds_trap(op_name, bpr, blk_bytes);
        }
        int64_t rb = bpr * blk_bytes;
        if (!w_u8_ptr || w_len <= 0 || (uint64_t)ns[s] > (uint64_t)INT32_MAX || (uint64_t)rb > (uint64_t)UINT32_MAX) {
            zelo_gpu_bounds_trap(op_name, ns[s], rb);
        }
        if (ns[s] > INT64_MAX / rb || w_offs[s] > INT64_MAX - ns[s] * rb || w_offs[s] + ns[s] * rb > w_len) {
            zelo_gpu_bounds_trap(op_name, w_offs[s] + ns[s] * rb, w_len);
        }
        bprs[s] = (uint32_t)bpr;
        row_bytes[s] = (uint32_t)rb;
    }
    if (n_segs == 2) {
        bprs[2] = bprs[1];
        row_bytes[2] = row_bytes[1];
    }

    size_t c_bytes = zelo_check_gpu_slice(op_name, c_f32_ptr, c_len, c_off, M, total_n, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t a_bytes = zelo_check_gpu_slice(op_name, a_f16_ptr, a_len, a_off, M, K, 2, UINT32_MAX, INT32_MAX);
    size_t w_bytes = (size_t)w_len;

    if (supported_types) {
        BOOL all_q4_0 = (types[0] == 2 && types[1] == 2 && types[2] == 2);
        BOOL all_q8_0 = (types[0] == 8 && types[1] == 8 && types[2] == 8);
        BOOL all_q4_k = (types[0] == 12 && types[1] == 12 && types[2] == 12);
        BOOL all_kq   = ((types[0] == 12 || types[0] == 14) &&
                         (types[1] == 12 || types[1] == 14) &&
                         (types[2] == 12 || types[2] == 14));

        if (M == 1 && (all_q4_0 || all_q8_0 || all_kq) &&
            (n0 & 3) == 0 && (n1 & 3) == 0 && (n2 & 3) == 0) {
            const char *kname = all_q4_0 ? "zl_gemv_gguf_multi3_q4_0_nr4"
                              : (all_q8_0 ? "zl_gemv_gguf_multi3_q8_0_nr4"
                                          : "zl_gemv_gguf_multi3_kquant_nr4");
            ZlGgufMulti3Params p;
            p.w_off[0] = (uint64_t)w_offs[0];
            p.w_off[1] = (uint64_t)w_offs[1];
            p.w_off[2] = (uint64_t)w_offs[2];
            p.row_bytes[0] = row_bytes[0];
            p.row_bytes[1] = row_bytes[1];
            p.row_bytes[2] = row_bytes[2];
            p.n_end[0] = (uint32_t)n0;
            p.n_end[1] = (uint32_t)(n0 + n1);
            p.n_end[2] = (uint32_t)total_n;
            p.type[0] = (uint32_t)types[0];
            p.type[1] = (uint32_t)types[1];
            p.type[2] = (uint32_t)types[2];
            p.bpr[0] = bprs[0];
            p.bpr[1] = bprs[1];
            p.bpr[2] = bprs[2];
            p.K = (uint32_t)K;
            p.c_off = (uint32_t)c_off;
            p.a_off = (uint32_t)a_off;

            pthread_mutex_lock(&g_metal_mu);
            zelo_metal_init_locked();
            void *batch_ptrs[3] = { a_f16_ptr, w_u8_ptr, c_f32_ptr };
            size_t batch_lens[3] = { a_bytes, w_bytes, c_bytes };
            zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);
            id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
            id<MTLBuffer> bufW = zelo_wrap_buffer_locked(w_u8_ptr, w_bytes, 0);
            id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
            id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_GGUF_MSL, kname);
            zelo_ensure_encoder_locked();
            zelo_enc_set_pso_locked(pso);
            zelo_enc_set_buf_locked(bufA, 0);
            zelo_enc_set_buf_locked(bufW, 1);
            zelo_enc_set_buf_locked(bufC, 2);
            zelo_enc_set_bytes_locked(&p, sizeof(p), 3);
            NSUInteger groups = (NSUInteger)(((uint64_t)total_n - 1) / 8 + 1);
            [g_active_enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            pthread_mutex_unlock(&g_metal_mu);
            return;
        }

#if defined(__MAC_26_0)
        BOOL all_pf_mix = ((types[0] == 12 || types[0] == 14 || types[0] == 6 || types[0] == 8) &&
                           (types[1] == 12 || types[1] == 14 || types[1] == 6 || types[1] == 8) &&
                           (types[2] == 12 || types[2] == 14 || types[2] == 6 || types[2] == 8));
        if (@available(macOS 26.0, *)) {
            if (M >= 8 && (K & 63) == 0 && (n0 & 63) == 0 && (n1 & 63) == 0 &&
                (all_q4_0 || all_q8_0 || all_q4_k || all_pf_mix)) {
                const char *kname = all_q4_0 ? "zl_fused_mpp_multi3_q4_0_128x64"
                                  : (all_q8_0 ? "zl_fused_mpp_multi3_q8_0_128x64"
                                  : (all_q4_k ? "zl_fused_mpp_multi3_q4_k_128x64"
                                              : "zl_fused_mpp_multi3_kquant_128x64"));
                ZlGgufMulti3Params p;
                p.w_off[0] = (uint64_t)w_offs[0];
                p.w_off[1] = (uint64_t)w_offs[1];
                p.w_off[2] = (uint64_t)w_offs[2];
                p.row_bytes[0] = row_bytes[0];
                p.row_bytes[1] = row_bytes[1];
                p.row_bytes[2] = row_bytes[2];
                p.n_end[0] = (uint32_t)n0;
                p.n_end[1] = (uint32_t)(n0 + n1);
                p.n_end[2] = (uint32_t)total_n;
                p.type[0] = (uint32_t)types[0];
                p.type[1] = (uint32_t)types[1];
                p.type[2] = (uint32_t)types[2];
                p.bpr[0] = bprs[0];
                p.bpr[1] = bprs[1];
                p.bpr[2] = bprs[2];
                p.K = (uint32_t)K;
                p.c_off = (uint32_t)c_off;
                p.a_off = (uint32_t)a_off;
                uint32_t m_dim = (uint32_t)M;

                pthread_mutex_lock(&g_metal_mu);
                zelo_metal_init_locked();
                zelo_invalidate_q8_1_cache_locked();
                void *batch_ptrs[3] = { a_f16_ptr, w_u8_ptr, c_f32_ptr };
                size_t batch_lens[3] = { a_bytes, w_bytes, c_bytes };
                zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);
                @autoreleasepool {
                    id<MTLBuffer> bufA = zelo_wrap_buffer_locked(a_f16_ptr, a_bytes, 0);
                    id<MTLBuffer> bufW = zelo_wrap_buffer_locked(w_u8_ptr, w_bytes, 0);
                    id<MTLBuffer> bufC = zelo_wrap_buffer_locked(c_f32_ptr, c_bytes, 1);
                    id<MTLComputePipelineState> pso = zelo_get_pipeline_ex(ZELO_FUSED_MPP_GGUF_MSL, kname, YES);
                    zelo_ensure_encoder_locked();
                    zelo_enc_set_pso_locked(pso);
                    zelo_enc_set_buf_locked(bufA, 0);
                    zelo_enc_set_buf_locked(bufW, 1);
                    zelo_enc_set_buf_locked(bufC, 2);
                    zelo_enc_set_bytes_locked(&p, sizeof(p), 3);
                    zelo_enc_set_bytes_locked(&m_dim, sizeof(m_dim), 4);
                    MTLSize groups = MTLSizeMake((NSUInteger)(((uint64_t)total_n - 1) / 64 + 1),
                                                 (NSUInteger)(((uint64_t)M - 1) / 128 + 1), 1);
                    [g_active_enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                pthread_mutex_unlock(&g_metal_mu);
                return;
            }
        }
#endif
    }

    // Clean per-segment fallback for exotic types or unaligned sizes
    if (M == 1) {
        int64_t seg_c_off = c_off;
        for (int s = 0; s < n_segs; s++) {
            zelo_gpu_matmul_gguf_off(c_f32_ptr, c_len, seg_c_off, a_f16_ptr, a_len, a_off,
                                     w_u8_ptr, w_len, w_offs[s], types[s], 1, ns[s], K);
            seg_c_off += ns[s];
        }
        return;
    }
    // For M >= 2 fallback, compute segment-by-segment into temp contiguous buffer then scatter into C[m, total_n]
    size_t max_seg_n = (size_t)n0;
    if ((size_t)n1 > max_seg_n) max_seg_n = (size_t)n1;
    if (n_segs == 3 && (size_t)n2 > max_seg_n) max_seg_n = (size_t)n2;
    size_t tmp_elems = (size_t)M * max_seg_n;
    float *tmp_c = (float *)malloc(tmp_elems * sizeof(float));
    if (!tmp_c) {
        zelo_gpu_bounds_trap(op_name, (int64_t)tmp_elems, 0);
    }
    float *dst_base = (float *)c_f32_ptr + c_off;
    int64_t col_off = 0;
    for (int s = 0; s < n_segs; s++) {
        zelo_gpu_matmul_gguf_off(tmp_c, (int64_t)tmp_elems, 0, a_f16_ptr, a_len, a_off,
                                 w_u8_ptr, w_len, w_offs[s], types[s], M, ns[s], K);
        zelo_gpu_sync();
        for (int64_t r = 0; r < M; r++) {
            memcpy(dst_base + r * total_n + col_off, tmp_c + r * ns[s], (size_t)ns[s] * sizeof(float));
        }
        col_off += ns[s];
    }
    free(tmp_c);
}

void zelo_gpu_matmul_gguf_qkv_off(
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *w_u8_ptr,  int64_t w_len,
    int64_t wq_byte_off, int64_t tq, int64_t nq,
    int64_t wk_byte_off, int64_t tk, int64_t nk,
    int64_t wv_byte_off, int64_t tv, int64_t nv,
    int64_t M, int64_t K
) {
    zelo_gpu_matmul_gguf_multi3_impl(
        "gpu_matmul_gguf_qkv_off",
        c_f32_ptr, c_len, c_off,
        a_f16_ptr, a_len, a_off,
        w_u8_ptr, w_len,
        wq_byte_off, tq, nq,
        wk_byte_off, tk, nk,
        wv_byte_off, tv, nv,
        3, M, K
    );
}

void zelo_gpu_matmul_gguf_gu_off(
    void *c_f32_ptr, int64_t c_len, int64_t c_off,
    void *a_f16_ptr, int64_t a_len, int64_t a_off,
    void *w_u8_ptr,  int64_t w_len,
    int64_t wg_byte_off, int64_t tg, int64_t ng,
    int64_t wu_byte_off, int64_t tu, int64_t nu,
    int64_t M, int64_t K
) {
    zelo_gpu_matmul_gguf_multi3_impl(
        "gpu_matmul_gguf_gu_off",
        c_f32_ptr, c_len, c_off,
        a_f16_ptr, a_len, a_off,
        w_u8_ptr, w_len,
        wg_byte_off, tg, ng,
        wu_byte_off, tu, nu,
        wu_byte_off, tu, 0,
        2, M, K
    );
}

// ---------------------------------------------------------------------------
// Native Coalesced Simdgroup-Reduced RMSNorm -> F16 & Single-Dispatch Argmax
// ---------------------------------------------------------------------------
static const char *ZELO_UTIL_MSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct RmsNormParams {\n"
    "    uint dst_row_off;\n"
    "    uint src_row_off;\n"
    "    uint gamma_off;\n"
    "    uint d_model;\n"
    "    float eps;\n"
    "};\n"
    "\n"
    "kernel void zl_rms_norm_f16(\n"
    "    device half *dst [[buffer(0)]],\n"
    "    device const float *src [[buffer(1)]],\n"
    "    device const float *gamma [[buffer(2)]],\n"
    "    constant RmsNormParams &p [[buffer(3)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]],\n"
    "    uint tg_size [[threads_per_threadgroup]])\n"
    "{\n"
    "    threadgroup float sg_sum[8];\n"
    "    uint n_sg = tg_size >> 5;\n"
    "    device const float *s = src + (ulong)(p.src_row_off + row) * p.d_model;\n"
    "    device half *d = dst + (ulong)(p.dst_row_off + row) * p.d_model;\n"
    "    device const float *g = gamma + p.gamma_off;\n"
    "    float acc = 0.0f;\n"
    "    bool vec4_ok = ((p.d_model & 3u) == 0u) && ((p.gamma_off & 3u) == 0u);\n"
    "    if (vec4_ok) {\n"
    "        uint d4 = p.d_model >> 2;\n"
    "        device const float4 *s4 = (device const float4 *)s;\n"
    "        for (uint i = tid; i < d4; i += tg_size) {\n"
    "            float4 v = s4[i];\n"
    "            acc += dot(v, v);\n"
    "        }\n"
    "        float ss = simd_sum(acc);\n"
    "        if (lane == 0u) sg_sum[sg_id] = ss;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float tot = 0.0f;\n"
    "        for (uint i = 0u; i < n_sg; i++) tot += sg_sum[i];\n"
    "        float inv_rms = rsqrt(tot / (float)p.d_model + p.eps);\n"
    "        device const float4 *g4 = (device const float4 *)g;\n"
    "        device half4 *d4p = (device half4 *)d;\n"
    "        for (uint i = tid; i < d4; i += tg_size) {\n"
    "            d4p[i] = half4(s4[i] * inv_rms * g4[i]);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < p.d_model; i += tg_size) {\n"
    "            float v = s[i];\n"
    "            acc = fma(v, v, acc);\n"
    "        }\n"
    "        float ss = simd_sum(acc);\n"
    "        if (lane == 0u) sg_sum[sg_id] = ss;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float tot = 0.0f;\n"
    "        for (uint i = 0u; i < n_sg; i++) tot += sg_sum[i];\n"
    "        float inv_rms = rsqrt(tot / (float)p.d_model + p.eps);\n"
    "        for (uint i = tid; i < p.d_model; i += tg_size) {\n"
    "            d[i] = (half)(s[i] * inv_rms * g[i]);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_residual_rms_norm_f16(\n"
    "    device half *dst [[buffer(0)]],\n"
    "    device float *x [[buffer(1)]],\n"
    "    device const float *delta [[buffer(2)]],\n"
    "    device const float *gamma [[buffer(3)]],\n"
    "    constant RmsNormParams &p [[buffer(4)]],\n"
    "    uint row [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]],\n"
    "    uint tg_size [[threads_per_threadgroup]])\n"
    "{\n"
    "    threadgroup float sg_sum[8];\n"
    "    uint n_sg = tg_size >> 5;\n"
    "    ulong base = (ulong)row * p.d_model;\n"
    "    device float *xp = x + base;\n"
    "    device const float *dp = delta + base;\n"
    "    device half *dstp = dst + base;\n"
    "    device const float *g = gamma + p.gamma_off;\n"
    "    float acc = 0.0f;\n"
    "    bool vec4_ok = ((p.d_model & 3u) == 0u) && ((p.gamma_off & 3u) == 0u);\n"
    "    if (vec4_ok) {\n"
    "        uint d4 = p.d_model >> 2;\n"
    "        device float4 *x4 = (device float4 *)xp;\n"
    "        device const float4 *del4 = (device const float4 *)dp;\n"
    "        for (uint i = tid; i < d4; i += tg_size) {\n"
    "            float4 v = x4[i] + del4[i];\n"
    "            x4[i] = v;\n"
    "            acc += dot(v, v);\n"
    "        }\n"
    "        float ss = simd_sum(acc);\n"
    "        if (lane == 0u) sg_sum[sg_id] = ss;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float tot = 0.0f;\n"
    "        for (uint i = 0u; i < n_sg; i++) tot += sg_sum[i];\n"
    "        float inv_rms = rsqrt(tot / (float)p.d_model + p.eps);\n"
    "        device const float4 *g4 = (device const float4 *)g;\n"
    "        device half4 *dst4 = (device half4 *)dstp;\n"
    "        for (uint i = tid; i < d4; i += tg_size) {\n"
    "            dst4[i] = half4(x4[i] * inv_rms * g4[i]);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < p.d_model; i += tg_size) {\n"
    "            float v = xp[i] + dp[i];\n"
    "            xp[i] = v;\n"
    "            acc = fma(v, v, acc);\n"
    "        }\n"
    "        float ss = simd_sum(acc);\n"
    "        if (lane == 0u) sg_sum[sg_id] = ss;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float tot = 0.0f;\n"
    "        for (uint i = 0u; i < n_sg; i++) tot += sg_sum[i];\n"
    "        float inv_rms = rsqrt(tot / (float)p.d_model + p.eps);\n"
    "        for (uint i = tid; i < p.d_model; i += tg_size) {\n"
    "            dstp[i] = (half)(xp[i] * inv_rms * g[i]);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void zl_argmax_f32(\n"
    "    device long *out_idx [[buffer(0)]],\n"
    "    device const float *logits [[buffer(1)]],\n"
    "    constant uint &n [[buffer(2)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lane [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    float best_v = logits[0];\n"
    "    uint best_i = 0u;\n"
    "    uint n4 = n & ~3u;\n"
    "    for (uint i = tid * 4u; i < n4; i += 1024u) {\n"
    "        float4 v = *(device const float4 *)(logits + i);\n"
    "        if (v.x > best_v || (v.x == best_v && (i + 0u) < best_i)) { best_v = v.x; best_i = i + 0u; }\n"
    "        if (v.y > best_v || (v.y == best_v && (i + 1u) < best_i)) { best_v = v.y; best_i = i + 1u; }\n"
    "        if (v.z > best_v || (v.z == best_v && (i + 2u) < best_i)) { best_v = v.z; best_i = i + 2u; }\n"
    "        if (v.w > best_v || (v.w == best_v && (i + 3u) < best_i)) { best_v = v.w; best_i = i + 3u; }\n"
    "    }\n"
    "    for (uint i = n4 + tid; i < n; i += 256u) {\n"
    "        float v = logits[i];\n"
    "        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }\n"
    "    }\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1) {\n"
    "        float ov = simd_shuffle_xor(best_v, off);\n"
    "        uint oi = simd_shuffle_xor(best_i, off);\n"
    "        if (ov > best_v || (ov == best_v && oi < best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_val[8];\n"
    "    threadgroup uint sg_idx[8];\n"
    "    if (lane == 0u) {\n"
    "        sg_val[sg_id] = best_v;\n"
    "        sg_idx[sg_id] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float tv = (lane < 8u) ? sg_val[lane] : sg_val[0];\n"
    "        uint ti = (lane < 8u) ? sg_idx[lane] : sg_idx[0];\n"
    "        for (ushort off = 4u; off > 0u; off >>= 1) {\n"
    "            float ov = simd_shuffle_xor(tv, off);\n"
    "            uint oi = simd_shuffle_xor(ti, off);\n"
    "            if (ov > tv || (ov == tv && oi < ti)) {\n"
    "                tv = ov;\n"
    "                ti = oi;\n"
    "            }\n"
    "        }\n"
    "        if (lane == 0u) {\n"
    "            out_idx[0] = (long)ti;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "struct QkvRopeParams {\n"
    "    uint layer;\n"
    "    uint has_bias;\n"
    "    uint layer_base;\n"
    "    uint pos_offset;\n"
    "    uint seq_len;\n"
    "    uint d_model;\n"
    "    uint kv_dim;\n"
    "    uint head_dim;\n"
    "    uint rope_neox;\n"
    "};\n"
    "\n"
    "kernel void zl_qkv_rope_cache_f16(\n"
    "    device float *q_out [[buffer(0)]],\n"
    "    device half *k_cache [[buffer(1)]],\n"
    "    device half *v_cache [[buffer(2)]],\n"
    "    device const float *qkv [[buffer(3)]],\n"
    "    device const float *bq_all [[buffer(4)]],\n"
    "    device const float *bk_all [[buffer(5)]],\n"
    "    device const float *bv_all [[buffer(6)]],\n"
    "    device const float *rope_cos [[buffer(7)]],\n"
    "    device const float *rope_sin [[buffer(8)]],\n"
    "    constant QkvRopeParams &p [[buffer(9)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint half_q = p.d_model >> 1;\n"
    "    uint half_kv = p.kv_dim >> 1;\n"
    "    uint total_pairs = half_q + half_kv;\n"
    "    uint pair = gid.x;\n"
    "    uint row = gid.y;\n"
    "    if (pair >= total_pairs || row >= p.seq_len) return;\n"
    "    uint qkv_dim = p.d_model + (p.kv_dim << 1);\n"
    "    uint half_hd = p.head_dim >> 1;\n"
    "    ulong row_qkv = (ulong)row * qkv_dim;\n"
    "    ulong pos = (ulong)p.pos_offset + row;\n"
    "    if (pair < half_q) {\n"
    "        uint head = pair / half_hd;\n"
    "        uint local_p = pair - head * half_hd;\n"
    "        uint h_off = head * p.head_dim;\n"
    "        float c_val = rope_cos[pos * half_hd + local_p];\n"
    "        float s_val = rope_sin[pos * half_hd + local_p];\n"
    "        uint i0 = (p.rope_neox == 1u) ? (h_off + local_p) : (h_off + (local_p << 1));\n"
    "        uint i1 = (p.rope_neox == 1u) ? (i0 + half_hd) : (i0 + 1u);\n"
    "        float x0 = qkv[row_qkv + i0];\n"
    "        float x1 = qkv[row_qkv + i1];\n"
    "        if (p.has_bias == 1u) {\n"
    "            ulong bq_off = (ulong)p.layer * p.d_model;\n"
    "            x0 += bq_all[bq_off + i0];\n"
    "            x1 += bq_all[bq_off + i1];\n"
    "        }\n"
    "        ulong q_base = (ulong)row * p.d_model;\n"
    "        q_out[q_base + i0] = fma(x0, c_val, -x1 * s_val);\n"
    "        q_out[q_base + i1] = fma(x0, s_val,  x1 * c_val);\n"
    "    } else {\n"
    "        uint kv_pair = pair - half_q;\n"
    "        uint head = kv_pair / half_hd;\n"
    "        uint local_p = kv_pair - head * half_hd;\n"
    "        uint h_off = head * p.head_dim;\n"
    "        float c_val = rope_cos[pos * half_hd + local_p];\n"
    "        float s_val = rope_sin[pos * half_hd + local_p];\n"
    "        uint i0 = (p.rope_neox == 1u) ? (h_off + local_p) : (h_off + (local_p << 1));\n"
    "        uint i1 = (p.rope_neox == 1u) ? (i0 + half_hd) : (i0 + 1u);\n"
    "        ulong k_src = row_qkv + p.d_model;\n"
    "        ulong v_src = k_src + p.kv_dim;\n"
    "        float k0 = qkv[k_src + i0];\n"
    "        float k1 = qkv[k_src + i1];\n"
    "        float v0 = qkv[v_src + i0];\n"
    "        float v1 = qkv[v_src + i1];\n"
    "        if (p.has_bias == 1u) {\n"
    "            ulong bkv_off = (ulong)p.layer * p.kv_dim;\n"
    "            k0 += bk_all[bkv_off + i0];\n"
    "            k1 += bk_all[bkv_off + i1];\n"
    "            v0 += bv_all[bkv_off + i0];\n"
    "            v1 += bv_all[bkv_off + i1];\n"
    "        }\n"
    "        ulong cache_base = (ulong)p.layer_base + pos * p.kv_dim;\n"
    "        k_cache[cache_base + i0] = (half)fma(k0, c_val, -k1 * s_val);\n"
    "        k_cache[cache_base + i1] = (half)fma(k0, s_val,  k1 * c_val);\n"
    "        v_cache[cache_base + i0] = (half)v0;\n"
    "        v_cache[cache_base + i1] = (half)v1;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct SwigluParams {\n"
    "    uint rows;\n"
    "    uint d_ff;\n"
    "};\n"
    "\n"
    "kernel void zl_swiglu_f16(\n"
    "    device half *dst [[buffer(0)]],\n"
    "    device const float *gu [[buffer(1)]],\n"
    "    constant SwigluParams &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d_ff = p.d_ff;\n"
    "    if ((d_ff & 3u) == 0u) {\n"
    "        uint d4 = d_ff >> 2;\n"
    "        uint total4 = p.rows * d4;\n"
    "        if (gid >= total4) return;\n"
    "        uint r = gid / d4;\n"
    "        uint c4 = gid - r * d4;\n"
    "        ulong gu_base = (ulong)r * (ulong)(d_ff << 1);\n"
    "        float4 g = ((device const float4 *)(gu + gu_base))[c4];\n"
    "        float4 u = ((device const float4 *)(gu + gu_base + d_ff))[c4];\n"
    "        float4 silu = g / (1.0f + exp(-g));\n"
    "        ((device half4 *)dst)[gid] = half4(silu * u);\n"
    "    } else {\n"
    "        uint total = p.rows * d_ff;\n"
    "        if (gid >= total) return;\n"
    "        uint r = gid / d_ff;\n"
    "        uint c = gid - r * d_ff;\n"
    "        ulong gu_base = (ulong)r * (ulong)(d_ff << 1);\n"
    "        float g = gu[gu_base + c];\n"
    "        float u = gu[gu_base + d_ff + c];\n"
    "        float silu = g / (1.0f + exp(-g));\n"
    "        dst[gid] = (half)(silu * u);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct EmbedOneParams {\n"
    "    ulong src_off;\n"
    "    uint d_model;\n"
    "};\n"
    "\n"
    "kernel void zl_embed_one_f16(\n"
    "    device float *dst [[buffer(0)]],\n"
    "    device const half *embed [[buffer(1)]],\n"
    "    constant EmbedOneParams &p [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint d_model = p.d_model;\n"
    "    device const half *src = embed + p.src_off;\n"
    "    if ((d_model & 3u) == 0u) {\n"
    "        uint d4 = d_model >> 2;\n"
    "        if (gid >= d4) return;\n"
    "        half4 h = ((device const half4 *)src)[gid];\n"
    "        ((device float4 *)dst)[gid] = float4(h);\n"
    "    } else {\n"
    "        if (gid >= d_model) return;\n"
    "        dst[gid] = (float)src[gid];\n"
    "    }\n"
    "}\n";

typedef struct {
    uint32_t dst_row_off;
    uint32_t src_row_off;
    uint32_t gamma_off;
    uint32_t d_model;
    float eps;
} ZlRmsNormParams;

void zelo_gpu_rms_norm_f16(
    void *dst_f16_ptr, int64_t dst_len, int64_t dst_row_off,
    void *src_f32_ptr, int64_t src_len, int64_t src_row_off,
    void *gamma_f32_ptr, int64_t gamma_len, int64_t gamma_off,
    int64_t rows, int64_t d_model, float rms_eps
) {
    if (rows <= 0 || d_model <= 0) return;
    if (dst_row_off < 0 || src_row_off < 0 ||
        dst_row_off > INT64_MAX / d_model || src_row_off > INT64_MAX / d_model) {
        zelo_gpu_bounds_trap("gpu_rms_norm_f16.row_off", dst_row_off, src_row_off);
    }
    (void)zelo_check_gpu_slice("gpu_rms_norm_f16.dst",   dst_f16_ptr,   dst_len,   dst_row_off * d_model, rows, d_model, 2, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_rms_norm_f16.src",   src_f32_ptr,   src_len,   src_row_off * d_model, rows, d_model, 4, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_rms_norm_f16.gamma", gamma_f32_ptr, gamma_len, gamma_off,             1,    d_model, 4, UINT32_MAX, INT32_MAX);
    size_t dst_bytes   = (size_t)dst_len * 2u;
    size_t src_bytes   = (size_t)src_len * 4u;
    size_t gamma_bytes = (size_t)gamma_len * 4u;

    ZlRmsNormParams p = {
        (uint32_t)dst_row_off,
        (uint32_t)src_row_off,
        (uint32_t)gamma_off,
        (uint32_t)d_model,
        rms_eps
    };

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[3] = { src_f32_ptr, gamma_f32_ptr, dst_f16_ptr };
    size_t batch_lens[3] = { src_bytes, gamma_bytes, dst_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 3);
    id<MTLBuffer> bufDst   = zelo_wrap_buffer_locked(dst_f16_ptr, dst_bytes, 1);
    id<MTLBuffer> bufSrc   = zelo_wrap_buffer_locked(src_f32_ptr, src_bytes, 0);
    id<MTLBuffer> bufGamma = zelo_wrap_buffer_locked(gamma_f32_ptr, gamma_bytes, 0);
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_rms_norm_f16");
    zelo_ensure_encoder_locked();
    zelo_enc_set_pso_locked(pso);
    zelo_enc_set_buf_locked(bufDst, 0);
    zelo_enc_set_buf_locked(bufSrc, 1);
    zelo_enc_set_buf_locked(bufGamma, 2);
    zelo_enc_set_bytes_locked(&p, sizeof(p), 3);
    NSUInteger tg_threads = (d_model < 1024) ? 128 : 256;
    [g_active_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_residual_rms_norm_f16(
    void *dst_f16_ptr, int64_t dst_len,
    void *x_f32_ptr, int64_t x_len,
    void *delta_f32_ptr, int64_t delta_len,
    void *gamma_f32_ptr, int64_t gamma_len, int64_t gamma_off,
    int64_t rows, int64_t d_model, float rms_eps
) {
    if (rows <= 0 || d_model <= 0) return;
    (void)zelo_check_gpu_slice("gpu_residual_rms_norm_f16.dst",   dst_f16_ptr,   dst_len,   0,         rows, d_model, 2, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_residual_rms_norm_f16.x",     x_f32_ptr,     x_len,     0,         rows, d_model, 4, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_residual_rms_norm_f16.delta", delta_f32_ptr, delta_len, 0,         rows, d_model, 4, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_residual_rms_norm_f16.gamma", gamma_f32_ptr, gamma_len, gamma_off, 1,    d_model, 4, UINT32_MAX, INT32_MAX);
    size_t dst_bytes   = (size_t)dst_len * 2u;
    size_t x_bytes     = (size_t)x_len * 4u;
    size_t delta_bytes = (size_t)delta_len * 4u;
    size_t gamma_bytes = (size_t)gamma_len * 4u;

    ZlRmsNormParams p = {
        0u,
        0u,
        (uint32_t)gamma_off,
        (uint32_t)d_model,
        rms_eps
    };

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[4] = { x_f32_ptr, delta_f32_ptr, gamma_f32_ptr, dst_f16_ptr };
    size_t batch_lens[4] = { x_bytes, delta_bytes, gamma_bytes, dst_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 4);
    id<MTLBuffer> bufDst   = zelo_wrap_buffer_locked(dst_f16_ptr, dst_bytes, 1);
    id<MTLBuffer> bufX     = zelo_wrap_buffer_locked(x_f32_ptr, x_bytes, 1);
    id<MTLBuffer> bufDelta = zelo_wrap_buffer_locked(delta_f32_ptr, delta_bytes, 0);
    id<MTLBuffer> bufGamma = zelo_wrap_buffer_locked(gamma_f32_ptr, gamma_bytes, 0);
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_residual_rms_norm_f16");
    zelo_ensure_encoder_locked();
    zelo_enc_set_pso_locked(pso);
    zelo_enc_set_buf_locked(bufDst, 0);
    zelo_enc_set_buf_locked(bufX, 1);
    zelo_enc_set_buf_locked(bufDelta, 2);
    zelo_enc_set_buf_locked(bufGamma, 3);
    zelo_enc_set_bytes_locked(&p, sizeof(p), 4);
    NSUInteger tg_threads = (d_model < 1024) ? 128 : 256;
    [g_active_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    pthread_mutex_unlock(&g_metal_mu);
}

void zelo_gpu_argmax_f32(
    void *out_i64_ptr, int64_t out_len,
    void *logits_f32_ptr, int64_t logits_len,
    int64_t n
) {
    if (n <= 0) {
        zelo_gpu_bounds_trap("gpu_argmax_f32.n", n, 1);
    }
    size_t out_bytes    = zelo_check_gpu_slice("gpu_argmax_f32.out",    out_i64_ptr,    out_len,    0, 1, 1, sizeof(int64_t), UINT32_MAX, INT32_MAX);
    size_t logits_bytes = zelo_check_gpu_slice("gpu_argmax_f32.logits", logits_f32_ptr, logits_len, 0, 1, n, sizeof(float),   UINT32_MAX, INT32_MAX);
    uint32_t un = (uint32_t)n;

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[2] = { logits_f32_ptr, out_i64_ptr };
    size_t batch_lens[2] = { logits_bytes, out_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 2);
    id<MTLBuffer> bufOut    = zelo_wrap_buffer_locked(out_i64_ptr, out_bytes, 1);
    id<MTLBuffer> bufLogits = zelo_wrap_buffer_locked(logits_f32_ptr, logits_bytes, 0);
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_argmax_f32");
    zelo_ensure_encoder_locked();
    zelo_enc_set_pso_locked(pso);
    zelo_enc_set_buf_locked(bufOut, 0);
    zelo_enc_set_buf_locked(bufLogits, 1);
    zelo_enc_set_bytes_locked(&un, sizeof(un), 2);
    [g_active_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    pthread_mutex_unlock(&g_metal_mu);
}

typedef struct {
    uint32_t layer;
    uint32_t has_bias;
    uint32_t layer_base;
    uint32_t pos_offset;
    uint32_t seq_len;
    uint32_t d_model;
    uint32_t kv_dim;
    uint32_t head_dim;
    uint32_t rope_neox;
} ZlQkvRopeParams;

void zelo_gpu_qkv_rope_cache_f16(
    void *q_out_ptr, int64_t q_out_len,
    void *k_cache_ptr, int64_t k_cache_len,
    void *v_cache_ptr, int64_t v_cache_len,
    void *qkv_ptr, int64_t qkv_len,
    void *bq_ptr, int64_t bq_len,
    void *bk_ptr, int64_t bk_len,
    void *bv_ptr, int64_t bv_len,
    void *cos_ptr, int64_t cos_len,
    void *sin_ptr, int64_t sin_len,
    int64_t layer, int64_t has_bias, int64_t layer_base, int64_t pos_offset,
    int64_t seq_len, int64_t d_model, int64_t kv_dim, int64_t head_dim, int64_t rope_neox
) {
    if (seq_len <= 0 || d_model <= 0 || kv_dim <= 0 || head_dim <= 0) return;
    if ((d_model & 1) != 0 || (kv_dim & 1) != 0 || (head_dim & 1) != 0 ||
        pos_offset < 0 || layer < 0 || layer_base < 0) {
        zelo_gpu_bounds_trap("gpu_qkv_rope_cache_f16.dims", d_model, kv_dim);
    }
    int64_t qkv_dim = d_model + kv_dim * 2;
    int64_t half_hd = head_dim / 2;
    int64_t total_pairs = d_model / 2 + kv_dim / 2;
    (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.q_out", q_out_ptr, q_out_len, 0, seq_len, d_model, sizeof(float), UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.k_cache", k_cache_ptr, k_cache_len, layer_base + pos_offset * kv_dim, seq_len, kv_dim, 2, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.v_cache", v_cache_ptr, v_cache_len, layer_base + pos_offset * kv_dim, seq_len, kv_dim, 2, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.qkv", qkv_ptr, qkv_len, 0, seq_len, qkv_dim, sizeof(float), UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.cos", cos_ptr, cos_len, pos_offset * half_hd, seq_len, half_hd, sizeof(float), UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.sin", sin_ptr, sin_len, pos_offset * half_hd, seq_len, half_hd, sizeof(float), UINT32_MAX, INT32_MAX);
    if (has_bias == 1) {
        (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.bq", bq_ptr, bq_len, layer * d_model, 1, d_model, sizeof(float), UINT32_MAX, INT32_MAX);
        (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.bk", bk_ptr, bk_len, layer * kv_dim, 1, kv_dim, sizeof(float), UINT32_MAX, INT32_MAX);
        (void)zelo_check_gpu_slice("gpu_qkv_rope_cache_f16.bv", bv_ptr, bv_len, layer * kv_dim, 1, kv_dim, sizeof(float), UINT32_MAX, INT32_MAX);
    }
    size_t q_bytes   = (size_t)q_out_len * sizeof(float);
    size_t k_bytes   = (size_t)k_cache_len * 2u;
    size_t v_bytes   = (size_t)v_cache_len * 2u;
    size_t qkv_bytes = (size_t)qkv_len * sizeof(float);
    size_t cos_bytes = (size_t)cos_len * sizeof(float);
    size_t sin_bytes = (size_t)sin_len * sizeof(float);

    ZlQkvRopeParams p = {
        (uint32_t)layer,
        (uint32_t)(has_bias == 1 ? 1u : 0u),
        (uint32_t)layer_base,
        (uint32_t)pos_offset,
        (uint32_t)seq_len,
        (uint32_t)d_model,
        (uint32_t)kv_dim,
        (uint32_t)head_dim,
        (uint32_t)(rope_neox == 1 ? 1u : 0u)
    };

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    if (has_bias == 1) {
        size_t bq_bytes = (size_t)bq_len * sizeof(float);
        size_t bk_bytes = (size_t)bk_len * sizeof(float);
        size_t bv_bytes = (size_t)bv_len * sizeof(float);
        void *batch_ptrs[9] = { q_out_ptr, k_cache_ptr, v_cache_ptr, qkv_ptr, bq_ptr, bk_ptr, bv_ptr, cos_ptr, sin_ptr };
        size_t batch_lens[9] = { q_bytes, k_bytes, v_bytes, qkv_bytes, bq_bytes, bk_bytes, bv_bytes, cos_bytes, sin_bytes };
        zelo_prepare_batch_locked(batch_ptrs, batch_lens, 9);
        id<MTLBuffer> bufQ   = zelo_wrap_buffer_locked(q_out_ptr, q_bytes, 1);
        id<MTLBuffer> bufK   = zelo_wrap_buffer_locked(k_cache_ptr, k_bytes, 1);
        id<MTLBuffer> bufV   = zelo_wrap_buffer_locked(v_cache_ptr, v_bytes, 1);
        id<MTLBuffer> bufQkv = zelo_wrap_buffer_locked(qkv_ptr, qkv_bytes, 0);
        id<MTLBuffer> bufBq  = zelo_wrap_buffer_locked(bq_ptr, bq_bytes, 0);
        id<MTLBuffer> bufBk  = zelo_wrap_buffer_locked(bk_ptr, bk_bytes, 0);
        id<MTLBuffer> bufBv  = zelo_wrap_buffer_locked(bv_ptr, bv_bytes, 0);
        id<MTLBuffer> bufCos = zelo_wrap_buffer_locked(cos_ptr, cos_bytes, 0);
        id<MTLBuffer> bufSin = zelo_wrap_buffer_locked(sin_ptr, sin_bytes, 0);
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_qkv_rope_cache_f16");
        zelo_ensure_encoder_locked();
        zelo_enc_set_pso_locked(pso);
        zelo_enc_set_buf_locked(bufQ, 0);
        zelo_enc_set_buf_locked(bufK, 1);
        zelo_enc_set_buf_locked(bufV, 2);
        zelo_enc_set_buf_locked(bufQkv, 3);
        zelo_enc_set_buf_locked(bufBq, 4);
        zelo_enc_set_buf_locked(bufBk, 5);
        zelo_enc_set_buf_locked(bufBv, 6);
        zelo_enc_set_buf_locked(bufCos, 7);
        zelo_enc_set_buf_locked(bufSin, 8);
        zelo_enc_set_bytes_locked(&p, sizeof(p), 9);
        NSUInteger tg_x = (total_pairs < 128) ? (NSUInteger)total_pairs : 128;
        [g_active_enc dispatchThreads:MTLSizeMake((NSUInteger)total_pairs, (NSUInteger)seq_len, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    } else {
        void *batch_ptrs[6] = { q_out_ptr, k_cache_ptr, v_cache_ptr, qkv_ptr, cos_ptr, sin_ptr };
        size_t batch_lens[6] = { q_bytes, k_bytes, v_bytes, qkv_bytes, cos_bytes, sin_bytes };
        zelo_prepare_batch_locked(batch_ptrs, batch_lens, 6);
        id<MTLBuffer> bufQ   = zelo_wrap_buffer_locked(q_out_ptr, q_bytes, 1);
        id<MTLBuffer> bufK   = zelo_wrap_buffer_locked(k_cache_ptr, k_bytes, 1);
        id<MTLBuffer> bufV   = zelo_wrap_buffer_locked(v_cache_ptr, v_bytes, 1);
        id<MTLBuffer> bufQkv = zelo_wrap_buffer_locked(qkv_ptr, qkv_bytes, 0);
        id<MTLBuffer> bufCos = zelo_wrap_buffer_locked(cos_ptr, cos_bytes, 0);
        id<MTLBuffer> bufSin = zelo_wrap_buffer_locked(sin_ptr, sin_bytes, 0);
        id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_qkv_rope_cache_f16");
        zelo_ensure_encoder_locked();
        zelo_enc_set_pso_locked(pso);
        zelo_enc_set_buf_locked(bufQ, 0);
        zelo_enc_set_buf_locked(bufK, 1);
        zelo_enc_set_buf_locked(bufV, 2);
        zelo_enc_set_buf_locked(bufQkv, 3);
        zelo_enc_set_buf_locked(bufQkv, 4);
        zelo_enc_set_buf_locked(bufQkv, 5);
        zelo_enc_set_buf_locked(bufQkv, 6);
        zelo_enc_set_buf_locked(bufCos, 7);
        zelo_enc_set_buf_locked(bufSin, 8);
        zelo_enc_set_bytes_locked(&p, sizeof(p), 9);
        NSUInteger tg_x = (total_pairs < 128) ? (NSUInteger)total_pairs : 128;
        [g_active_enc dispatchThreads:MTLSizeMake((NSUInteger)total_pairs, (NSUInteger)seq_len, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    }
    pthread_mutex_unlock(&g_metal_mu);
}

typedef struct {
    uint32_t rows;
    uint32_t d_ff;
} ZlSwigluParams;

void zelo_gpu_swiglu_f16(
    void *dst_f16_ptr, int64_t dst_len,
    void *gu_f32_ptr, int64_t gu_len,
    int64_t rows, int64_t d_ff
) {
    if (rows <= 0 || d_ff <= 0) return;
    if (d_ff > INT64_MAX / 2) {
        zelo_gpu_bounds_trap("gpu_swiglu_f16.d_ff", d_ff, 0);
    }
    (void)zelo_check_gpu_slice("gpu_swiglu_f16.dst", dst_f16_ptr, dst_len, 0, rows, d_ff, 2, UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_swiglu_f16.gu",  gu_f32_ptr,  gu_len,  0, rows, d_ff * 2, sizeof(float), UINT32_MAX, INT32_MAX);
    size_t dst_bytes = (size_t)dst_len * 2u;
    size_t gu_bytes  = (size_t)gu_len * sizeof(float);

    ZlSwigluParams p = { (uint32_t)rows, (uint32_t)d_ff };
    NSUInteger n_threads = ((d_ff & 3) == 0)
        ? (NSUInteger)((uint64_t)rows * (uint64_t)(d_ff >> 2))
        : (NSUInteger)((uint64_t)rows * (uint64_t)d_ff);
    NSUInteger tg_threads = (n_threads < 256) ? n_threads : 256;

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[2] = { gu_f32_ptr, dst_f16_ptr };
    size_t batch_lens[2] = { gu_bytes, dst_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 2);
    id<MTLBuffer> bufDst = zelo_wrap_buffer_locked(dst_f16_ptr, dst_bytes, 1);
    id<MTLBuffer> bufGu  = zelo_wrap_buffer_locked(gu_f32_ptr, gu_bytes, 0);
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_swiglu_f16");
    zelo_ensure_encoder_locked();
    zelo_enc_set_pso_locked(pso);
    zelo_enc_set_buf_locked(bufDst, 0);
    zelo_enc_set_buf_locked(bufGu, 1);
    zelo_enc_set_bytes_locked(&p, sizeof(p), 2);
    [g_active_enc dispatchThreads:MTLSizeMake(n_threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    pthread_mutex_unlock(&g_metal_mu);
}

typedef struct {
    uint64_t src_off;
    uint32_t d_model;
    uint32_t pad;
} ZlEmbedOneParams;

void zelo_gpu_embed_one_f16(
    void *dst_f32_ptr, int64_t dst_len,
    void *embed_f16_ptr, int64_t embed_len,
    int64_t tid, int64_t d_model
) {
    if (d_model <= 0) return;
    if (tid < 0 || tid > INT64_MAX / d_model) {
        zelo_gpu_bounds_trap("gpu_embed_one_f16.tid", tid, d_model);
    }
    int64_t src_off = tid * d_model;
    (void)zelo_check_gpu_slice("gpu_embed_one_f16.dst",   dst_f32_ptr,   dst_len,   0,       1, d_model, sizeof(float), UINT32_MAX, INT32_MAX);
    (void)zelo_check_gpu_slice("gpu_embed_one_f16.embed", embed_f16_ptr, embed_len, src_off, 1, d_model, 2, UINT32_MAX, INT32_MAX);
    size_t dst_bytes   = (size_t)dst_len * sizeof(float);
    size_t embed_bytes = (size_t)embed_len * 2u;

    ZlEmbedOneParams p = { (uint64_t)src_off, (uint32_t)d_model, 0u };
    NSUInteger n_threads = ((d_model & 3) == 0)
        ? (NSUInteger)(d_model >> 2)
        : (NSUInteger)d_model;
    NSUInteger tg_threads = (n_threads < 256) ? n_threads : 256;

    pthread_mutex_lock(&g_metal_mu);
    zelo_metal_init_locked();
    zelo_invalidate_q8_1_cache_locked();
    void *batch_ptrs[2] = { embed_f16_ptr, dst_f32_ptr };
    size_t batch_lens[2] = { embed_bytes, dst_bytes };
    zelo_prepare_batch_locked(batch_ptrs, batch_lens, 2);
    id<MTLBuffer> bufDst   = zelo_wrap_buffer_locked(dst_f32_ptr, dst_bytes, 1);
    id<MTLBuffer> bufEmbed = zelo_wrap_buffer_locked(embed_f16_ptr, embed_bytes, 0);
    id<MTLComputePipelineState> pso = zelo_get_pipeline(ZELO_UTIL_MSL, "zl_embed_one_f16");
    zelo_ensure_encoder_locked();
    zelo_enc_set_pso_locked(pso);
    zelo_enc_set_buf_locked(bufDst, 0);
    zelo_enc_set_buf_locked(bufEmbed, 1);
    zelo_enc_set_bytes_locked(&p, sizeof(p), 2);
    [g_active_enc dispatchThreads:MTLSizeMake(n_threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    pthread_mutex_unlock(&g_metal_mu);
}

