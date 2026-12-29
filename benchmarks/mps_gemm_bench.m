// benchmarks/mps_gemm_bench.m
// Honest Apple Silicon MetalPerformanceShaders (MPSMatrixMultiplication) GEMM Baseline
//
// Compile:
//   clang -O3 -fobjc-arc -Wall -Wextra -Werror \
//     -framework Metal -framework MetalPerformanceShaders -framework Foundation \
//     benchmarks/mps_gemm_bench.m -o /tmp/zelo_serious_bench/mps_gemm_bench
//
// Measures steady-state median latency (ms) and TFLOP/s (2*M*N*K FLOPs) for:
//   - 1024x1024x1024 FP16 (FP16xFP16->FP32 & FP16xFP16->FP16) and FP32
//   - 2048x2048x2048 FP16 (FP16xFP16->FP32 & FP16xFP16->FP16) and FP32
// Outputs deterministic JSON to stdout for automated verification against Zelo and Accelerate.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *vals, int n) {
    qsort(vals, (size_t)n, sizeof(double), cmp_double);
    if ((n & 1) == 1) {
        return vals[n / 2];
    }
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

typedef struct {
    const char *label;
    int n;
    double single_median_ms;
    double single_tflops;
    double batched_median_ms;
    double batched_tflops;
    double checksum;
    double c0;
    double cmid;
    double clast;
} GemmResult;

static GemmResult bench_mps_f32(id<MTLDevice> dev, id<MTLCommandQueue> queue, int n) {
    size_t elems = (size_t)n * (size_t)n;
    size_t bytes = elems * sizeof(float);

    id<MTLBuffer> bufA = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!bufA || !bufB || !bufC) {
        fprintf(stderr, "mps_gemm_bench: failed to allocate FP32 buffers for N=%d\n", n);
        exit(1);
    }

    float *A = (float *)bufA.contents;
    float *B = (float *)bufB.contents;
    float *C = (float *)bufC.contents;
    for (int r = 0; r < n; r++) {
        size_t row = (size_t)r * (size_t)n;
        for (int c = 0; c < n; c++) {
            A[row + (size_t)c] = (float)((r * 7 + c * 3) & 31) * 0.03125f;
            B[row + (size_t)c] = (float)((r * 5 + c * 11) & 31) * 0.03125f;
            C[row + (size_t)c] = 0.0f;
        }
    }

    NSUInteger rowBytes = (NSUInteger)n * sizeof(float);
    MPSMatrixDescriptor *desc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)n
                                              columns:(NSUInteger)n
                                             rowBytes:rowBytes
                                             dataType:MPSDataTypeFloat32];
    MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:desc];
    MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:desc];
    MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:desc];

    MPSMatrixMultiplication *mm =
        [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                          transposeLeft:NO
                                         transposeRight:NO
                                             resultRows:(NSUInteger)n
                                          resultColumns:(NSUInteger)n
                                        interiorColumns:(NSUInteger)n
                                                  alpha:1.0
                                                   beta:0.0];

    const int warmup = 10;
    for (int w = 0; w < warmup; w++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    const int iters = 21;
    double samples[21];
    for (int it = 0; it < iters; it++) {
        @autoreleasepool {
            double t0 = now_ns();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ns();
            samples[it] = (t1 - t0) * 1e-6;
        }
    }

    // Batched steady-state (10 dispatches per command buffer) to separate kernel time from CB sync overhead
    const int batch_count = 10;
    const int batch_iters = 7;
    double batch_samples[7];
    for (int it = 0; it < batch_iters; it++) {
        @autoreleasepool {
            double t0 = now_ns();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (int b = 0; b < batch_count; b++) {
                [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            }
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ns();
            batch_samples[it] = ((t1 - t0) * 1e-6) / (double)batch_count;
        }
    }

    double sum = 0.0;
    for (size_t i = 0; i < elems; i++) {
        sum += (double)C[i];
    }

    double flops = 2.0 * (double)n * (double)n * (double)n;
    double single_ms = median_of(samples, iters);
    double batched_ms = median_of(batch_samples, batch_iters);

    GemmResult res;
    res.label = "fp32";
    res.n = n;
    res.single_median_ms = single_ms;
    res.single_tflops = flops / (single_ms * 1e9);
    res.batched_median_ms = batched_ms;
    res.batched_tflops = flops / (batched_ms * 1e9);
    res.checksum = sum;
    res.c0 = (double)C[0];
    res.cmid = (double)C[(size_t)(n / 2) * (size_t)n + (size_t)(n / 3)];
    res.clast = (double)C[elems - 1];
    return res;
}

static GemmResult bench_mps_f16(id<MTLDevice> dev, id<MTLCommandQueue> queue, int n, BOOL fp32_out) {
    size_t elems = (size_t)n * (size_t)n;
    size_t ab_bytes = elems * sizeof(__fp16);
    size_t c_bytes = elems * (fp32_out ? sizeof(float) : sizeof(__fp16));

    id<MTLBuffer> bufA = [dev newBufferWithLength:ab_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:ab_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [dev newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];
    if (!bufA || !bufB || !bufC) {
        fprintf(stderr, "mps_gemm_bench: failed to allocate FP16 buffers for N=%d\n", n);
        exit(1);
    }

    __fp16 *A = (__fp16 *)bufA.contents;
    __fp16 *B = (__fp16 *)bufB.contents;
    memset(bufC.contents, 0, c_bytes);
    for (int r = 0; r < n; r++) {
        size_t row = (size_t)r * (size_t)n;
        for (int c = 0; c < n; c++) {
            A[row + (size_t)c] = (__fp16)((float)((r * 7 + c * 3) & 7) * 0.25f);
            B[row + (size_t)c] = (__fp16)((float)((r * 5 + c * 11) & 7) * 0.25f);
        }
    }

    MPSMatrixDescriptor *abDesc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)n
                                              columns:(NSUInteger)n
                                             rowBytes:(NSUInteger)n * sizeof(__fp16)
                                             dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor *cDesc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)n
                                              columns:(NSUInteger)n
                                             rowBytes:(NSUInteger)n * (fp32_out ? sizeof(float) : sizeof(__fp16))
                                             dataType:(fp32_out ? MPSDataTypeFloat32 : MPSDataTypeFloat16)];

    MPSMatrix *matA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:abDesc];
    MPSMatrix *matB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:abDesc];
    MPSMatrix *matC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:cDesc];

    MPSMatrixMultiplication *mm =
        [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                          transposeLeft:NO
                                         transposeRight:NO
                                             resultRows:(NSUInteger)n
                                          resultColumns:(NSUInteger)n
                                        interiorColumns:(NSUInteger)n
                                                  alpha:1.0
                                                   beta:0.0];

    const int warmup = 10;
    for (int w = 0; w < warmup; w++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    const int iters = 21;
    double samples[21];
    for (int it = 0; it < iters; it++) {
        @autoreleasepool {
            double t0 = now_ns();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ns();
            samples[it] = (t1 - t0) * 1e-6;
        }
    }

    const int batch_count = 10;
    const int batch_iters = 7;
    double batch_samples[7];
    for (int it = 0; it < batch_iters; it++) {
        @autoreleasepool {
            double t0 = now_ns();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (int b = 0; b < batch_count; b++) {
                [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
            }
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ns();
            batch_samples[it] = ((t1 - t0) * 1e-6) / (double)batch_count;
        }
    }

    double sum = 0.0;
    double c0 = 0.0, cmid = 0.0, clast = 0.0;
    size_t mid_idx = (size_t)(n / 2) * (size_t)n + (size_t)(n / 3);
    if (fp32_out) {
        const float *C = (const float *)bufC.contents;
        for (size_t i = 0; i < elems; i++) sum += (double)C[i];
        c0 = (double)C[0];
        cmid = (double)C[mid_idx];
        clast = (double)C[elems - 1];
    } else {
        const __fp16 *C = (const __fp16 *)bufC.contents;
        for (size_t i = 0; i < elems; i++) sum += (double)C[i];
        c0 = (double)C[0];
        cmid = (double)C[mid_idx];
        clast = (double)C[elems - 1];
    }

    double flops = 2.0 * (double)n * (double)n * (double)n;
    double single_ms = median_of(samples, iters);
    double batched_ms = median_of(batch_samples, batch_iters);

    GemmResult res;
    res.label = fp32_out ? "fp16_to_fp32" : "fp16_to_fp16";
    res.n = n;
    res.single_median_ms = single_ms;
    res.single_tflops = flops / (single_ms * 1e9);
    res.batched_median_ms = batched_ms;
    res.batched_tflops = flops / (batched_ms * 1e9);
    res.checksum = sum;
    res.c0 = c0;
    res.cmid = cmid;
    res.clast = clast;
    return res;
}

static void print_result_json(const GemmResult *r, int comma) {
    printf("    {\"dtype\": \"%s\", \"n\": %d, "
           "\"single_median_ms\": %.4f, \"single_tflops\": %.3f, "
           "\"batched_median_ms\": %.4f, \"batched_tflops\": %.3f, "
           "\"checksum\": %.4f, \"c0\": %.4f, \"cmid\": %.4f, \"clast\": %.4f}%s\n",
           r->label, r->n,
           r->single_median_ms, r->single_tflops,
           r->batched_median_ms, r->batched_tflops,
           r->checksum, r->c0, r->cmid, r->clast,
           comma ? "," : "");
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "mps_gemm_bench: no Metal GPU available\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "mps_gemm_bench: failed to create MTLCommandQueue\n");
            return 1;
        }

        // Ramp GPU clocks before measuring the first shape so 1024 FP16 isn't penalized by idle P-state
        (void)bench_mps_f16(dev, queue, 2048, YES);

        GemmResult results[6];
        results[0] = bench_mps_f16(dev, queue, 1024, YES);
        results[1] = bench_mps_f16(dev, queue, 1024, NO);
        results[2] = bench_mps_f32(dev, queue, 1024);
        results[3] = bench_mps_f16(dev, queue, 2048, YES);
        results[4] = bench_mps_f16(dev, queue, 2048, NO);
        results[5] = bench_mps_f32(dev, queue, 2048);

        printf("{\n");
        printf("  \"device\": \"%s\",\n", dev.name.UTF8String);
        printf("  \"results\": [\n");
        for (int i = 0; i < 6; i++) {
            print_result_json(&results[i], i + 1 < 6);
        }
        printf("  ]\n");
        printf("}\n");
    }
    return 0;
}
