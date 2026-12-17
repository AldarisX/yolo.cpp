// Minimal HIP smoke test: device query, kernel launch, hipBLAS sgemm, event timing.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HC(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP FAIL %s @%d: %s\n", #x, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)
#define HB(x) do { hipblasStatus_t e = (x); if (e != HIPBLAS_STATUS_SUCCESS) { printf("BLAS FAIL %s @%d: %d\n", #x, __LINE__, (int)e); exit(1); } } while (0)

__global__ void saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    int nd = 0;
    HC(hipGetDeviceCount(&nd));
    printf("devices: %d\n", nd);
    for (int i = 0; i < nd; i++) {
        hipDeviceProp_t p{};
        HC(hipGetDeviceProperties(&p, i));
        printf("  [%d] %s arch=%s sm=%d mem=%.2f GB integrated=%d warp=%d lds=%zu\n", i, p.name,
               p.gcnArchName, p.multiProcessorCount, p.totalGlobalMem / 1073741824.0, p.integrated,
               p.warpSize, p.sharedMemPerBlock);
    }

    const int n = 1 << 20;
    float *dx, *dy;
    HC(hipMalloc(&dx, n * sizeof(float)));
    HC(hipMalloc(&dy, n * sizeof(float)));
    std::vector<float> h(n, 1.0f);
    HC(hipMemcpy(dx, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HC(hipMemset(dy, 0, n * sizeof(float)));

    hipEvent_t e0, e1;
    HC(hipEventCreate(&e0));
    HC(hipEventCreate(&e1));
    HC(hipEventRecord(e0));
    for (int i = 0; i < 100; i++) saxpy<<<(n + 255) / 256, 256>>>(2.0f, dx, dy, n);
    HC(hipEventRecord(e1));
    HC(hipEventSynchronize(e1));
    float ms = 0;
    HC(hipEventElapsedTime(&ms, e0, e1));
    printf("saxpy 100 iters: %.3f ms (%.2f us/launch)\n", ms, ms * 1000.0 / 100);

    // hipBLAS sgemm benchmark with a YOLO-ish shape: C[160*160, 64] = A[25600, 576] * B[576, 64]
    const int M = 160 * 160, K = 576, N = 64;
    float *A, *B, *C;
    HC(hipMalloc(&A, (size_t)M * K * sizeof(float)));
    HC(hipMalloc(&B, (size_t)K * N * sizeof(float)));
    HC(hipMalloc(&C, (size_t)M * N * sizeof(float)));
    HC(hipMemset(A, 0, (size_t)M * K * sizeof(float)));
    HC(hipMemset(B, 0, (size_t)K * N * sizeof(float)));
    hipblasHandle_t hb;
    HB(hipblasCreate(&hb));
    const float alpha = 1.f, beta = 0.f;
    // warmup
    HB(hipblasSgemm(hb, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
    HC(hipDeviceSynchronize());
    const int reps = 10;
    HC(hipEventRecord(e0));
    for (int i = 0; i < reps; i++)
        HB(hipblasSgemm(hb, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
    HC(hipEventRecord(e1));
    HC(hipEventSynchronize(e1));
    HC(hipEventElapsedTime(&ms, e0, e1));
    double gflops = 2.0 * M * K * N / 1e9 / (ms / reps / 1000.0);
    printf("sgemm %dx%dx%d: %.3f ms/op, %.1f GFLOP/s\n", M, N, K, ms / reps, gflops);

    hipblasDestroy(hb);
    hipFree(A); hipFree(B); hipFree(C);
    hipFree(dx); hipFree(dy);
    printf("SMOKE OK\n");
    return 0;
}
