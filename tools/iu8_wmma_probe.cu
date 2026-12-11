// Minimal gfx12 IU8 WMMA probe: which lane layout / signedness does the intrinsic use?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef int int2e __attribute__((ext_vector_type(2)));
typedef int int8e __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int8e wmma_iu8(int2e a, int2e b, int8e c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

__global__ void probe(const signed char* A, const signed char* B, int* D) {
    const int lane = threadIdx.x;
    const int l = lane & 15, g = lane >> 4;
    // layout under test: A[l][g*8+i], B[g*8+i][l], D[g*8+i][l]
    uint32_t aw[2], bw[2];
    for (int j = 0; j < 2; ++j) {
        uint32_t x = 0, y = 0;
        for (int i = 0; i < 4; ++i) {
            x |= (uint32_t) (uint8_t) A[l * 16 + g * 8 + j * 4 + i] << (8 * i);
            y |= (uint32_t) (uint8_t) B[(g * 8 + j * 4 + i) * 16 + l] << (8 * i);
        }
        aw[j] = x; bw[j] = y;
    }
    int8e c = int8e{0,0,0,0,0,0,0,0};
    int8e d = wmma_iu8(int2e{(int) aw[0], (int) aw[1]}, int2e{(int) bw[0], (int) bw[1]}, c);
    for (int i = 0; i < 8; ++i) D[(g * 8 + i) * 16 + l] = d[i];
}

int main() {
    std::vector<signed char> A(256), B(256);
    std::vector<int> D(256), R(256);
    srand(7);
    for (int i = 0; i < 256; ++i) A[i] = (signed char) ((rand() % 21) - 10);
    for (int i = 0; i < 256; ++i) B[i] = (signed char) ((rand() % 21) - 10);
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) { long s = 0; for (int k = 0; k < 16; ++k) s += (int) A[m * 16 + k] * (int) B[k * 16 + n]; R[m * 16 + n] = (int) s; }
    signed char *dA, *dB; int* dD;
    hipMalloc(&dA, 256); hipMalloc(&dB, 256); hipMalloc(&dD, 1024);
    hipMemcpy(dA, A.data(), 256, hipMemcpyHostToDevice);
    hipMemcpy(dB, B.data(), 256, hipMemcpyHostToDevice);
    hipLaunchKernelGGL(probe, dim3(1), dim3(32), 0, 0, dA, dB, dD);
    hipDeviceSynchronize();
    hipMemcpy(D.data(), dD, 1024, hipMemcpyDeviceToHost);
    int ok = 0, bad = 0;
    for (int i = 0; i < 256; ++i) (D[i] == R[i] ? ok : bad)++;
    printf("layout A[l]%s: match %d / 256\n", "B[g*8+i][l]", ok);
    if (bad) { printf("  sample D=%d R=%d at 0 ; D=%d R=%d at 17\n", D[0], R[0], D[17], R[17]); }
    return 0;
}
