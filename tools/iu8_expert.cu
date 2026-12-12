// tools/iu8_expert.cu - the shared IU8 block for a grouped MoE GEMM with per-32-value scales.
//
// The expert weights are K-quants: every 32 values share one scale (Q5_K: w = d*m*q + min; Q6_K: two int8
// scales per 32; Q8_0: one half per 32). An int8 matrix core accumulates over the whole K, so the per-block
// scale cannot ride along: the kernel has to run 32 values of K at a time (two 16-wide MMA steps), then fold
// that block's scale into a float accumulator. This file is that core, written once and independent of the
// quant format - the decode (codes + scales out of the packed block) plugs in per type.
//
// build: hipcc -O3 --offload-arch=gfx1201 -o /tmp/iu8exp tools/iu8_expert.cu
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CKJ(x)                                                                \
    do {                                                                      \
        hipError_t e_ = (x);                                                  \
        if (e_ != hipSuccess) {                                               \
            std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e_));          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

typedef int i8v2 __attribute__((ext_vector_type(2)));
typedef int i8v8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ i8v8 wmma_i8(i8v2 a, i8v2 b, i8v8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// A block of the output: 16 entries (M) x 16 weights (N), K walked 32 values at a time.
//   A: codes[m][k]  int8, plus scale[m][k/32]
//   B: codes[n][k]  int8, plus scale[n][k/32]
//   out[m][n] = sum_k  a_codes[m][k] * b_codes[n][k] * a_scale[m][k/32] * b_scale[n][k/32]
__global__ void __launch_bounds__(32) iu8_blocked_kernel(const int8_t* __restrict__ ac, const float* __restrict__ as,
                                                         const int8_t* __restrict__ bc, const float* __restrict__ bs,
                                                         int K, float* __restrict__ out, int ldout) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * 16, nt = blockIdx.x * 16;

    float accf[8] = {0,0,0,0,0,0,0,0};
    const int nblk = K / 32;
    for (int blk = 0; blk < nblk; ++blk) {
        // 32 values in two 16-wide MMA steps, then one scale fold
        i8v8 c = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k0 = blk * 32 + half * 16;
            const i8v2 av = *reinterpret_cast<const i8v2*>(ac + (size_t) (mt + l) * K + k0 + g * 8);
            const i8v2 bv = *reinterpret_cast<const i8v2*>(bc + (size_t) (nt + l) * K + k0 + g * 8);
            c = wmma_i8(av, bv, c);
        }
        // the tile's row m = g*8 + i, column n = l: its scale pair is per (row, block) and (col, block)
        const int mrow = mt + g * 8;
        const int ncol = nt + l;
        const float bsc = bs[(size_t) ncol * nblk + blk];
#pragma unroll
        for (int i = 0; i < 8; ++i) accf[i] += (float) c[i] * as[(size_t) (mrow + i) * nblk + blk] * bsc;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[(size_t) (mt + g * 8 + i) * ldout + nt + l] = accf[i];   // (one accumulator per lane holds a column strip)
}


// ---- the same arithmetic in the engine-s shared layout: each row is I8_LD = 36 dwords (32 codes + 4 pad),
// and one sub-block (32 values) is 8 dwords at (row * 36 + blk * 8).  Two paths read that layout:
//   simt_kernel: the 8 dp4a per (row, entry, block) that i8_row_t runs today;
//   iu8_kernel : two 16-wide MMA steps per (row, entry, block) - the conversion this work is about.
// Both must produce the same int32 for every (row, entry, block) before any scale is applied.
__device__ __forceinline__ int dot4(int a, int b, int c) {
    // gfx1201 has no V_DOT4 (that needs dot1-insts on gfx906), so the four bytes are multiplied explicitly.
    int r = c;
#pragma unroll
    for (int k = 0; k < 4; ++k) r += (int) (int8_t) ((a >> (8 * k)) & 0xFF) * (int) (int8_t) ((b >> (8 * k)) & 0xFF);
    return r;
}
constexpr int I8_LD = 36;

__global__ void __launch_bounds__(256) simt_panel_kernel(const uint32_t* __restrict__ W, const uint32_t* __restrict__ A,
                                                        int rows, int entries, int* __restrict__ out) {
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;   // tx = entry, ty = row
    const int e = blockIdx.x * 16 + tx, r = blockIdx.y * 16 + ty;
    if (r >= rows || e >= entries) return;
    const int k0 = blockIdx.z * 8;             // one 32-value sub-block = 8 dwords
    const uint32_t* w = W + (size_t) r * I8_LD + k0;
    const uint32_t* a = A + (size_t) e * I8_LD + k0;
    int t = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) t = dot4((int) w[k], (int) a[k], t);
    out[((size_t) r * entries + e) * 4 + blockIdx.z] = t;
}

__global__ void __launch_bounds__(32) iu8_panel_kernel(const uint32_t* __restrict__ W, const uint32_t* __restrict__ A,
                                                       const int* __restrict__ asum, int rows, int entries, int blocks_n, int* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4, l = lane & 15;
    const int e0 = blockIdx.x * 16, r0 = blockIdx.y * 16;
    const int k0 = blockIdx.z * 8;
    int corr[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // (no bias: pure signed x signed)
    i8v8 c = i8v8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const i8v2 av = *reinterpret_cast<const i8v2*>(A + (size_t) (e0 + l) * I8_LD + k0 + half * 4 + g * 2);
        const i8v2 bv = *reinterpret_cast<const i8v2*>(W + (size_t) (r0 + l) * I8_LD + k0 + half * 4 + g * 2);   // int8 x u8: bias the weight side by 0x80
        c = wmma_i8(av, bv, c);
    }
    // take the bias back out: 128 * sum of the A codes over the whole 32 values, per entry

    for (int i = 0; i < 8; ++i) out[((size_t) (r0 + l) * entries + (e0 + g * 8 + i)) * 4 + blockIdx.z] = c[i] - corr[i];
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0) {
        out[(size_t) rows * entries * 4 + 0] = c[0];        // raw MMA out for entry 0, weight row 0
        out[(size_t) rows * entries * 4 + 1] = corr[0];
    }
}

}  // namespace

int main() {
    const int M = 16, N = 16, K = 256;
    const int nblk = K / 32;
    std::vector<int8_t> ac((size_t) M * K), bc((size_t) N * K);
    std::vector<float> as((size_t) M * nblk), bs((size_t) N * nblk);
    std::vector<float> ref((size_t) M * N, 0.0f), got((size_t) M * N, 0.0f);
    for (auto& v : ac) v = (int8_t) (rand() % 31 - 15);
    for (auto& v : bc) v = (int8_t) (rand() % 31 - 15);
    for (auto& v : as) v = 0.01f + 0.02f * (rand() % 7);
    for (auto& v : bs) v = 0.01f + 0.02f * (rand() % 7);

    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double t = 0.0;
            for (int k = 0; k < K; ++k)
                t += (double) ac[(size_t) m * K + k] * bc[(size_t) n * K + k] * as[(size_t) m * nblk + k / 32] *
                     bs[(size_t) n * nblk + k / 32];
            ref[(size_t) m * N + n] = (float) t;
        }

    int8_t *dac, *dbc;
    float *das, *dbs, *dout;
    CKJ(hipMalloc(&dac, ac.size()));
    CKJ(hipMalloc(&dbc, bc.size()));
    CKJ(hipMalloc(&das, as.size() * sizeof(float)));
    CKJ(hipMalloc(&dbs, bs.size() * sizeof(float)));
    CKJ(hipMalloc(&dout, (size_t) M * N * sizeof(float)));
    CKJ(hipMemcpy(dac, ac.data(), ac.size(), hipMemcpyHostToDevice));
    CKJ(hipMemcpy(dbc, bc.data(), bc.size(), hipMemcpyHostToDevice));
    CKJ(hipMemcpy(das, as.data(), as.size() * sizeof(float), hipMemcpyHostToDevice));
    CKJ(hipMemcpy(dbs, bs.data(), bs.size() * sizeof(float), hipMemcpyHostToDevice));
    iu8_blocked_kernel<<<dim3(N / 16, M / 16), 32>>>(dac, das, dbc, dbs, K, dout, N);
    CKJ(hipDeviceSynchronize());
    CKJ(hipMemcpy(got.data(), dout, (size_t) M * N * sizeof(float), hipMemcpyDeviceToHost));

    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        worst = std::fmax(worst, std::fabs((double) got[i] - ref[i]));
        scale = std::fmax(scale, std::fabs((double) ref[i]));
    }
    std::printf("M=%d N=%d K=%d blocks=%d  max abs err %.6g  max |ref| %.6g  %s\n", M, N, K, nblk, worst, scale,
                worst <= scale * 1e-6 + 1e-6 ? "EXACT (int32 accumulation is exact)" : "MISMATCH");

    // ---- panel-level parity: the engine-s shared layout, SIMT dp4a vs IU8
    {
        const int rows = 16, entries = 16, blocks = 4;
        std::vector<uint32_t> hW((size_t) rows * I8_LD * blocks / 4), hA((size_t) entries * I8_LD * blocks / 4);
        // one sub-block = 8 dwords at row*36 + blk*8; fill all of it with random codes
        std::vector<uint32_t> bigW((size_t) rows * I8_LD * blocks), bigA((size_t) entries * I8_LD * blocks);
        for (auto& v : bigW) v = (uint32_t) (rand() % 0x7f7f7f7f);
        for (auto& v : bigA) v = (uint32_t) (rand() % 0x7f7f7f7f);
        uint32_t *dW, *dA;
        int *dS, *dI;
        CKJ(hipMalloc(&dW, bigW.size() * 4));
        CKJ(hipMalloc(&dA, bigA.size() * 4));
        CKJ(hipMalloc(&dS, (size_t) rows * entries * 4 * sizeof(int)));
        CKJ(hipMalloc(&dI, (size_t) rows * entries * 4 * sizeof(int)));
        CKJ(hipMemcpy(dW, bigW.data(), bigW.size() * 4, hipMemcpyHostToDevice));
        CKJ(hipMemcpy(dA, bigA.data(), bigA.size() * 4, hipMemcpyHostToDevice));
        simt_panel_kernel<<<dim3(entries / 16, rows / 16, blocks), 256>>>(dW, dA, rows, entries, dS);
        simt_panel_kernel<<<dim3(entries / 16, rows / 16, blocks), 256>>>(dW, dA, rows, entries, dS);   // (warm)
        // per (entry, sub-block) sum of the activation codes, for the bias correction
        std::vector<int> hsum((size_t) entries * blocks, 0);
        for (int e = 0; e < entries; ++e)
            for (int b = 0; b < blocks; ++b) {
                int t = 0;
                for (int d = 0; d < 8; ++d) {
                    const uint32_t x = bigA[(size_t) e * I8_LD + b * 8 + d];
                    for (int k = 0; k < 4; ++k) t += (int) (int8_t) ((x >> (8 * k)) & 0xFF);
                }
                hsum[(size_t) e * blocks + b] = t;
            }
        int* dSum;
        CKJ(hipMalloc(&dSum, hsum.size() * sizeof(int)));
        CKJ(hipMemcpy(dSum, hsum.data(), hsum.size() * sizeof(int), hipMemcpyHostToDevice));
        iu8_panel_kernel<<<dim3(entries / 16, rows / 16, blocks), 32>>>(dW, dA, dSum, rows, entries, blocks, dI);
        CKJ(hipDeviceSynchronize());
        std::vector<int> hS((size_t) rows * entries * 4), hI((size_t) rows * entries * 4);
        CKJ(hipMemcpy(hS.data(), dS, hS.size() * 4, hipMemcpyDeviceToHost));
        CKJ(hipMemcpy(hI.data(), dI, hI.size() * 4, hipMemcpyDeviceToHost));
        int bad = 0, shown = 0;
        for (size_t i = 0; i < hS.size(); ++i)
            if (hS[i] != hI[i]) {
                if (shown < 4) { std::printf("  differ r=%zu e=%zu: simt %d iu8 %d%c", i / (entries * 4), (i / 4) % entries, hS[i], hI[i], 10); ++shown; }
                ++bad;
            }
        std::vector<int> hdbg(2);
        CKJ(hipMemcpy(hdbg.data(), dI + (size_t) rows * entries * 4, 8, hipMemcpyDeviceToHost));
        std::printf("  tile(0,0) raw=%d corr=%d ref=%d%c", hdbg[0], hdbg[1], hS[0], 10);
        std::printf("panel parity: %zu int32 compared, %d differ -> %s\n", hS.size(), bad, bad == 0 ? "IDENTICAL" : "MISMATCH");
        (void) hW; (void) hA;
    }

    return worst <= scale * 1e-6 + 1e-6 ? 0 : 1;
}
