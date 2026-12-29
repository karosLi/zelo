// benchmarks/accelerate_gemm_bench.c
// Honest Apple Silicon Accelerate (AMX coprocessor cblas_sgemm) FP32 GEMM Baseline
//
// Compile:
//   clang -O3 -Wall -Wextra -Werror -framework Accelerate \
//     benchmarks/accelerate_gemm_bench.c -o /tmp/zelo_serious_bench/accelerate_gemm_bench
//
// Measures steady-state median latency (ms) and TFLOP/s (2*M*N*K FLOPs) for:
//   - 1024x1024x1024 FP32
//   - 2048x2048x2048 FP32
// Outputs deterministic JSON to stdout with exact matrix initialization matching Zelo & MPS.

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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
    int n;
    double median_ms;
    double tflops;
    double checksum;
    double c0;
    double cmid;
    double clast;
} AccelResult;

static AccelResult bench_sgemm(int n) {
    size_t elems = (size_t)n * (size_t)n;
    size_t bytes = elems * sizeof(float);

    float *A = NULL;
    float *B = NULL;
    float *C = NULL;
    if (posix_memalign((void **)&A, 64, bytes) != 0 ||
        posix_memalign((void **)&B, 64, bytes) != 0 ||
        posix_memalign((void **)&C, 64, bytes) != 0) {
        fprintf(stderr, "accelerate_gemm_bench: allocation failed for N=%d\n", n);
        exit(1);
    }

    for (int r = 0; r < n; r++) {
        size_t row = (size_t)r * (size_t)n;
        for (int c = 0; c < n; c++) {
            A[row + (size_t)c] = (float)((r * 7 + c * 3) & 31) * 0.03125f;
            B[row + (size_t)c] = (float)((r * 5 + c * 11) & 31) * 0.03125f;
            C[row + (size_t)c] = 0.0f;
        }
    }

    const int warmup = 5;
    for (int w = 0; w < warmup; w++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
    }

    const int iters = 15;
    double samples[15];
    for (int it = 0; it < iters; it++) {
        double t0 = now_ns();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
        double t1 = now_ns();
        samples[it] = (t1 - t0) * 1e-6;
    }

    double sum = 0.0;
    for (size_t i = 0; i < elems; i++) {
        sum += (double)C[i];
    }

    double flops = 2.0 * (double)n * (double)n * (double)n;
    double med_ms = median_of(samples, iters);

    AccelResult res;
    res.n = n;
    res.median_ms = med_ms;
    res.tflops = flops / (med_ms * 1e9);
    res.checksum = sum;
    res.c0 = (double)C[0];
    res.cmid = (double)C[(size_t)(n / 2) * (size_t)n + (size_t)(n / 3)];
    res.clast = (double)C[elems - 1];

    free(A);
    free(B);
    free(C);
    return res;
}

int main(void) {
    AccelResult r1024 = bench_sgemm(1024);
    AccelResult r2048 = bench_sgemm(2048);

    printf("{\n");
    printf("  \"backend\": \"Apple Accelerate cblas_sgemm (AMX)\",\n");
    printf("  \"results\": [\n");
    printf("    {\"dtype\": \"fp32\", \"n\": %d, \"median_ms\": %.4f, \"tflops\": %.3f, "
           "\"checksum\": %.4f, \"c0\": %.4f, \"cmid\": %.4f, \"clast\": %.4f},\n",
           r1024.n, r1024.median_ms, r1024.tflops, r1024.checksum, r1024.c0, r1024.cmid, r1024.clast);
    printf("    {\"dtype\": \"fp32\", \"n\": %d, \"median_ms\": %.4f, \"tflops\": %.3f, "
           "\"checksum\": %.4f, \"c0\": %.4f, \"cmid\": %.4f, \"clast\": %.4f}\n",
           r2048.n, r2048.median_ms, r2048.tflops, r2048.checksum, r2048.c0, r2048.cmid, r2048.clast);
    printf("  ]\n");
    printf("}\n");
    return 0;
}
