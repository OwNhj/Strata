// tools/i8_wmma_bench.cu - does the gfx12 IU8 matrix core beat a SIMT int8 dot product on the expert GEMM shape?
//
// The expert GEMM for one expert is (entries x K) @ (K x N) with int8 operands: K = 2048 (n_embd) and N = 8192
// (gate+up) for Qwen4-35B-A3B.  This stages the same shape twice, once with a plain int8 dot product laid out like
// i8_expert.cuh's inner loop, once on __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, and reports both times.
//
// build: hipcc -O3 --offload-arch=gfx1201 -o /tmp/i8bench tools/i8_wmma_bench.cu
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                 \
    do {                                                                      \
        hipError_t e_ = (x);                                                  \
        if (e_ != hipSuccess) {                                               \
            std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e_));          \
            return 1;                                                         \
        }                                                                     \
    } while (0)

namespace {

typedef int i8v2 __attribute__((ext_vector_type(2)));
typedef int i8v8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i8v8 wmma_i8(i8v2 a, i8v2 b, i8v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// ---- A: the SIMT int8 dot product, one 4x4 of int32 accumulators per lane
constexpr int SIMT_TM = 64;
__global__ void __launch_bounds__(256) simt_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                   int M, int N, int K, int* __restrict__ out) {
    const int mt = blockIdx.y * 4, nt = blockIdx.x * 256 + threadIdx.x * 4;
    int acc[4][4] = {};
    for (int k = 0; k < K; ++k) {
        const int aa[4] = {a[(mt + 0) * K + k], a[(mt + 1) * K + k], a[(mt + 2) * K + k], a[(mt + 3) * K + k]};
        int ww[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ww[j] = w[(nt + j) * K + k];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] += aa[i] * ww[j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) out[(mt + i) * N + nt + j] = acc[i][j];
}

// ---- B: the same shape on the IU8 matrix core, one 16x16x16 tile per lane group, K split into 16-wide steps
__global__ void __launch_bounds__(64) iu8_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                 int M, int N, int K, int* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * 16, nt = blockIdx.x * 16;
    i8v8 c = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < K; k0 += 16) {
        // A[m][k0..k0+7] for the lane's row l, and B[k0..k0+7][n] for the lane's column
        i8v2 av, bv;
        {
            int e[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = a[(mt + l) * K + k0 + g * 8 + i];
            av = i8v2{0, 0};
            for (int i = 0; i < 8; ++i) ((int8_t*) &av)[i] = (int8_t) e[i];
        }
        {
            int e[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = w[(nt + l) * K + k0 + g * 8 + i];
            bv = i8v2{0, 0};
            for (int i = 0; i < 8; ++i) ((int8_t*) &bv)[i] = (int8_t) e[i];
        }
        c = wmma_i8(av, bv, c);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[(mt + g * 8 + i) * N + nt + l] = c[i];
}

}  // namespace

int main() {
    const int M = 64, N = 512, K = 2048;
    std::vector<int8_t> ha((size_t) M * K), hw((size_t) N * K);
    for (auto& v : ha) v = (int8_t) (rand() % 15 - 7);
    for (auto& v : hw) v = (int8_t) (rand() % 15 - 7);

    int8_t *da, *dw;
    int *do1, *do2;
    CK(hipMalloc(&da, ha.size()));
    CK(hipMalloc(&dw, hw.size()));
    CK(hipMalloc(&do1, (size_t) M * N * sizeof(int)));
    CK(hipMalloc(&do2, (size_t) M * N * sizeof(int)));
    CK(hipMemcpy(da, ha.data(), ha.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));

    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));

    auto time_it = [&](auto launch) {
        launch();
        hipDeviceSynchronize();
        float best = 1e9f;
        for (int r = 0; r < 5; ++r) {
            hipEventRecord(e0);
            launch();
            hipEventRecord(e1);
            hipEventSynchronize(e1);
            float ms = 0.0f;
            hipEventElapsedTime(&ms, e0, e1);
            if (ms < best) best = ms;
        }
        return best;
    };

    const float t_simt = time_it([&] {
        simt_kernel<<<dim3(N / 256, M / 4), 64>>>(da, dw, M, N, K, do1);
    });
    const float t_iu8 = time_it([&] {
        iu8_kernel<<<dim3(N / 16, M / 16), 64>>>(da, dw, M, N, K, do2);
    });

    const double flops = 2.0 * M * N * K;
    std::printf("shape M=%d N=%d K=%d  (%.1f MFLOP)\n", M, N, K, flops / 1e6);
    std::printf("simt int8 dot : %8.3f ms   %7.1f GFLOP/s\n", t_simt, flops / t_simt / 1e6);
    std::printf("iu8 wmma      : %8.3f ms   %7.1f GFLOP/s\n", t_iu8, flops / t_iu8 / 1e6);
    std::printf("speedup       : %8.2fx\n", t_simt / t_iu8);
    return 0;
}
