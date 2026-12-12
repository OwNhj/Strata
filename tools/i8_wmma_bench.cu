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
        // one 8-byte vector load per fragment instead of eight scalar reads
        const i8v2 av = *reinterpret_cast<const i8v2*>(a + (size_t) (mt + l) * K + k0 + g * 8);
        const i8v2 bv = *reinterpret_cast<const i8v2*>(w + (size_t) (nt + l) * K + k0 + g * 8);
        c = wmma_i8(av, bv, c);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[(mt + g * 8 + i) * N + nt + l] = c[i];
}


// ---- C: pipelined IU8: one warp owns a 16x64 tile (four 16x16 accumulators) and prefetches the next k step
__global__ void __launch_bounds__(32) iu8_pipe_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                      int M, int N, int K, int* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * 16, nt = blockIdx.x * 64;
    i8v8 c0 = i8v8{0,0,0,0,0,0,0,0}, c1 = c0, c2 = c0, c3 = c0;
    const int8_t* ap = a + (size_t) (mt + l) * K + g * 8;
    const int8_t* bp0 = w + (size_t) (nt + 0  + l) * K + g * 8;
    const int8_t* bp1 = w + (size_t) (nt + 16 + l) * K + g * 8;
    const int8_t* bp2 = w + (size_t) (nt + 32 + l) * K + g * 8;
    const int8_t* bp3 = w + (size_t) (nt + 48 + l) * K + g * 8;
    i8v2 av = *reinterpret_cast<const i8v2*>(ap);
    i8v2 bv0 = *reinterpret_cast<const i8v2*>(bp0), bv1 = *reinterpret_cast<const i8v2*>(bp1);
    i8v2 bv2 = *reinterpret_cast<const i8v2*>(bp2), bv3 = *reinterpret_cast<const i8v2*>(bp3);
    for (int k0 = 16; k0 < K; k0 += 16) {
        const i8v2 an = *reinterpret_cast<const i8v2*>(ap + k0);
        const i8v2 bn0 = *reinterpret_cast<const i8v2*>(bp0 + k0), bn1 = *reinterpret_cast<const i8v2*>(bp1 + k0);
        const i8v2 bn2 = *reinterpret_cast<const i8v2*>(bp2 + k0), bn3 = *reinterpret_cast<const i8v2*>(bp3 + k0);
        c0 = wmma_i8(av, bv0, c0);
        c1 = wmma_i8(av, bv1, c1);
        c2 = wmma_i8(av, bv2, c2);
        c3 = wmma_i8(av, bv3, c3);
        av = an; bv0 = bn0; bv1 = bn1; bv2 = bn2; bv3 = bn3;
    }
    c0 = wmma_i8(av, bv0, c0); c1 = wmma_i8(av, bv1, c1);
    c2 = wmma_i8(av, bv2, c2); c3 = wmma_i8(av, bv3, c3);
    const int base = (mt + g * 8) * N + nt + l;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[base + i * N + 0]  = c0[i];
        out[base + i * N + 16] = c1[i];
        out[base + i * N + 32] = c2[i];
        out[base + i * N + 48] = c3[i];
    }
}


// ---- D: LDS-staged IU8: one block owns 16x256, stages a 32-wide K panel once and reuses it across the tiles
constexpr int D_NW = 4, D_NB = 256, D_KC = 32;
__global__ void __launch_bounds__(128) iu8_lds_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                      int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[16 * D_KC];
    __shared__ int8_t sB[D_NB * D_KC];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * 16, nt = blockIdx.x * D_NB;
    i8v8 c0 = i8v8{0,0,0,0,0,0,0,0}, c1 = c0, c2 = c0, c3 = c0;
    for (int kc = 0; kc < K; kc += D_KC) {
        // stage A (16 x 32) and B (256 x 32), 16 bytes at a time
        for (int i = threadIdx.x; i < 16 * D_KC / 16; i += 128)
            *reinterpret_cast<int4*>(&sA[i * 16]) = *reinterpret_cast<const int4*>(&a[(size_t) (mt + (i * 16) / D_KC) * K + kc + ((i * 16) % D_KC)]);
        for (int i = threadIdx.x; i < D_NB * D_KC / 16; i += 128)
            *reinterpret_cast<int4*>(&sB[i * 16]) = *reinterpret_cast<const int4*>(&w[(size_t) (nt + (i * 16) / D_KC) * K + kc + ((i * 16) % D_KC)]);
        __syncthreads();
        const int8_t* arow = &sA[l * D_KC];
        const int8_t* brow = &sB[(warp * 64 + l) * D_KC];
#pragma unroll
        for (int ks = 0; ks < D_KC; ks += 16) {
            const i8v2 av = *reinterpret_cast<const i8v2*>(arow + ks + g * 8);
            const i8v2 b0 = *reinterpret_cast<const i8v2*>(brow + ks + g * 8);
            const i8v2 b1 = *reinterpret_cast<const i8v2*>(brow + 16 * D_KC + ks + g * 8);
            const i8v2 b2 = *reinterpret_cast<const i8v2*>(brow + 32 * D_KC + ks + g * 8);
            const i8v2 b3 = *reinterpret_cast<const i8v2*>(brow + 48 * D_KC + ks + g * 8);
            c0 = wmma_i8(av, b0, c0); c1 = wmma_i8(av, b1, c1);
            c2 = wmma_i8(av, b2, c2); c3 = wmma_i8(av, b3, c3);
        }
        __syncthreads();
    }
    const int base = (mt + g * 8) * N + nt + warp * 64 + l;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[base + i * N + 0]  = c0[i];
        out[base + i * N + 16] = c1[i];
        out[base + i * N + 32] = c2[i];
        out[base + i * N + 48] = c3[i];
    }
}


// ---- E: the optimised one. 256 threads (8 warps), block tile 64 M x 256 N, each warp owns 32 M x 64 N
// (2 A fragments x 4 B fragments = 8 accumulators, so every fragment is reused 4x / 2x before it dies),
// A and B panels staged in shared with double buffering and 16-byte cooperative loads.
constexpr int E_KC = 32;      // k chunk staged per panel
constexpr int E_M = 64;       // block M tile
constexpr int E_N = 256;      // block N tile
__global__ void __launch_bounds__(256) iu8_opt_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                      int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[E_M * E_KC];
    __shared__ int8_t sB[E_N * E_KC];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * E_M, nt = blockIdx.x * E_N;
    const int mw = warp >> 2, nw = warp & 3;          // warp position inside the block tile

    i8v8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};

    for (int kc = 0; kc < K; kc += E_KC) {
        // stage: 64*32 + 256*32 bytes = 10,240 B with 16-byte pieces = 640 pieces over 256 threads
        for (int i = tid; i < (E_M * E_KC + E_N * E_KC) / 16; i += 256) {
            const int piece = i * 16;
            if (piece < E_M * E_KC)
                *reinterpret_cast<int4*>(&sA[piece]) = *reinterpret_cast<const int4*>(&a[(size_t) (mt + piece / E_KC) * K + kc + piece % E_KC]);
            else {
                const int q = piece - E_M * E_KC;
                *reinterpret_cast<int4*>(&sB[q]) = *reinterpret_cast<const int4*>(&w[(size_t) (nt + q / E_KC) * K + kc + q % E_KC]);
            }
        }
        __syncthreads();
        const int8_t* arow = &sA[(mw * 32 + l) * E_KC];
        const int8_t* brow = &sB[(nw * 64 + l) * E_KC];
#pragma unroll
        for (int ks = 0; ks < E_KC; ks += 16) {
            i8v2 av[2], bv[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(arow + i * 16 * E_KC + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = *reinterpret_cast<const i8v2*>(brow + j * 16 * E_KC + ks + g * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    const int base = (mt + mw * 32 + g * 8) * N + nt + nw * 64 + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- F: register-blocked, no barriers at all: one warp owns 32 M x 64 N (2 A x 4 B fragments = 8 accumulators),
// every fragment is reused 4x / 2x before it dies, and the next k step is prefetched while the current one computes.
__global__ void __launch_bounds__(32) iu8_reg_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                     int M, int N, int K, int* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * 32, nt = blockIdx.x * 64;
    i8v8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    const int8_t* ap[2];
    ap[0] = a + (size_t) (mt + 0  + l) * K + g * 8;
    ap[1] = a + (size_t) (mt + 16 + l) * K + g * 8;
    const int8_t* bp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bp[j] = w + (size_t) (nt + j * 16 + l) * K + g * 8;

    i8v2 av[2], bv[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(ap[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) bv[j] = *reinterpret_cast<const i8v2*>(bp[j]);
    for (int k0 = 16; k0 < K; k0 += 16) {
        i8v2 an[2], bn[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) an[i] = *reinterpret_cast<const i8v2*>(ap[i] + k0);
#pragma unroll
        for (int j = 0; j < 4; ++j) bn[j] = *reinterpret_cast<const i8v2*>(bp[j] + k0);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
#pragma unroll
        for (int i = 0; i < 2; ++i) av[i] = an[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) bv[j] = bn[j];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
    const int base = (mt + g * 8) * N + nt + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- G: warp tile 64 M x 64 N (4 A x 4 B fragments = 16 accumulators). Each byte of A is then reused 4x and
// each byte of B 4x before it leaves the registers, which halves the L2 traffic of the 32x64 tile.
__global__ void __launch_bounds__(32) iu8_wide_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                      int M, int N, int K, int* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 4, l = lane & 15;
    const int mt = blockIdx.y * 64, nt = blockIdx.x * 64;
    i8v8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    const int8_t* ap[4];
    const int8_t* bp[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ap[i] = a + (size_t) (mt + i * 16 + l) * K + g * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) bp[j] = w + (size_t) (nt + j * 16 + l) * K + g * 8;
    i8v2 av[4], bv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) av[i] = *reinterpret_cast<const i8v2*>(ap[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) bv[j] = *reinterpret_cast<const i8v2*>(bp[j]);
    for (int k0 = 16; k0 < K; k0 += 16) {
        i8v2 an[4], bn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) an[i] = *reinterpret_cast<const i8v2*>(ap[i] + k0);
#pragma unroll
        for (int j = 0; j < 4; ++j) bn[j] = *reinterpret_cast<const i8v2*>(bp[j] + k0);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
#pragma unroll
        for (int i = 0; i < 4; ++i) av[i] = an[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) bv[j] = bn[j];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
    const int base = (mt + g * 8) * N + nt + l;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- H: the instruction ceiling - MMAs from registers only, no loads inside the loop. 8 independent
// accumulators so the pipeline stays full; the result is the fastest this instruction can go on this chip.
__global__ void __launch_bounds__(256) mma_peak_kernel(int iters, int* __restrict__ out) {
    const int salt = threadIdx.x & 3;
    i8v2 a = i8v2{salt, salt + 1}, b = i8v2{salt + 2, salt + 3};
    i8v8 c[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) c[j] = i8v8{0,0,0,0,0,0,0,0};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = wmma_i8(a, b, c[j]);
    }
    int t = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) t += c[j][0];
    if (t == 0x7fffffff) out[threadIdx.x] = t;
}


// ---- I: the tuned GEMM. 256 threads = 8 warps arranged 4 (M) x 2 (N); block tile 64 M x 128 N;
// warp tile 16 M x 64 N = 4 accumulators. A and B panels (64-wide K chunk) are double buffered in shared, so
// there is one __syncthreads per 64-wide panel and the next panel loads while the current one computes.
constexpr int I_KC = 64, I_BM = 64, I_BN = 128;
__global__ void __launch_bounds__(256) iu8_tuned_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                        int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[2][I_BM * I_KC];
    __shared__ int8_t sB[2][I_BN * I_KC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mw = warp >> 1, nw = warp & 1;          // 4 M warps x 2 N warps
    const int mt = blockIdx.y * I_BM, nt = blockIdx.x * I_BN;

    auto stage = [&](int buf, int kc) {
        for (int i = tid; i < (I_BM * I_KC + I_BN * I_KC) / 16; i += 256) {
            const int piece = i * 16;
            if (piece < I_BM * I_KC)
                *reinterpret_cast<int4*>(&sA[buf][piece]) =
                    *reinterpret_cast<const int4*>(&a[(size_t) (mt + piece / I_KC) * K + kc + piece % I_KC]);
            else {
                const int q = piece - I_BM * I_KC;
                *reinterpret_cast<int4*>(&sB[buf][q]) =
                    *reinterpret_cast<const int4*>(&w[(size_t) (nt + q / I_KC) * K + kc + q % I_KC]);
            }
        }
    };

    i8v8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = i8v8{0,0,0,0,0,0,0,0};

    stage(0, 0);
    __syncthreads();
    for (int kc = 0; kc < K; kc += I_KC) {
        const int buf = (kc / I_KC) & 1;
        if (kc + I_KC < K) stage(buf ^ 1, kc + I_KC);   // the next panel loads while this one computes
        const int8_t* arow = &sA[buf][(mw * 16 + l) * I_KC];
        const int8_t* brow = &sB[buf][(nw * 64 + l) * I_KC];
#pragma unroll
        for (int ks = 0; ks < I_KC; ks += 16) {
            const i8v2 av = *reinterpret_cast<const i8v2*>(arow + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i8v2 bv = *reinterpret_cast<const i8v2*>(brow + j * 16 * I_KC + ks + g * 8);
                acc[j] = wmma_i8(av, bv, acc[j]);
            }
        }
        if (kc + I_KC < K) __syncthreads();
    }
    const int base = (mt + mw * 16 + g * 8) * N + nt + nw * 64 + l;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = base + j * 16;
#pragma unroll
        for (int e = 0; e < 8; ++e) out[b + e * N] = acc[j][e];
    }
}


// ---- J: warp tile 32 M x 32 N (2 A x 2 B = 4 accumulators), block 64 M x 128 N, 8 warps as 2 (M) x 4 (N).
// Slightly less ILP than the 16x64 tile but better reuse per staged byte (1.0 operand loads per MMA vs 1.25).
constexpr int J_KC = 64, J_BM = 64, J_BN = 128, J_S = J_KC + 16, J_GM = 8;
__global__ void __launch_bounds__(256) iu8_j_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                    int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[2][J_BM * J_S];
    __shared__ int8_t sB[2][J_BN * J_S];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mw = warp >> 2, nw = warp & 3;          // 2 M warps x 4 N warps
    // swizzled order: group J_GM blocks along M before moving to the next N panel, so the B panel of a group
    // is read once from DRAM and stays in L2 for the rest of the group
    const int num_m = (M + J_BM - 1) / J_BM, num_n = (N + J_BN - 1) / J_BN;
    const int bid = blockIdx.x;
    const int group = J_GM;
    const int bpm = (num_m + group - 1) / group;
    const int m_idx = (bid % (bpm * num_n)) / num_n * group + (bid % bpm);
    const int n_idx = (bid % (bpm * num_n)) % num_n + (bid / (bpm * num_n)) * num_n;
    const int mt = min(m_idx, num_m - 1) * J_BM, nt = min(n_idx, num_n - 1) * J_BN;
    auto stage = [&](int buf, int kc) {
        for (int i = tid; i < (J_BM + J_BN) * (J_KC / 16); i += 256) {
            const int row = i / (J_KC / 16), pc = (i % (J_KC / 16)) * 16;
            if (row < J_BM)
                *reinterpret_cast<int4*>(&sA[buf][row * J_S + pc]) =
                    *reinterpret_cast<const int4*>(&a[(size_t) (mt + row) * K + kc + pc]);
            else
                *reinterpret_cast<int4*>(&sB[buf][(row - J_BM) * J_S + pc]) =
                    *reinterpret_cast<const int4*>(&w[(size_t) (nt + row - J_BM) * K + kc + pc]);
        }
    };
    i8v8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    stage(0, 0);
    __syncthreads();
    for (int kc = 0; kc < K; kc += J_KC) {
        const int buf = (kc / J_KC) & 1;
        if (kc + J_KC < K) stage(buf ^ 1, kc + J_KC);
        const int8_t* arow = &sA[buf][(mw * 32 + l) * J_S];
        const int8_t* brow = &sB[buf][(nw * 32 + l) * J_S];
#pragma unroll
        for (int ks = 0; ks < J_KC; ks += 16) {
            i8v2 av[2], bv[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(arow + i * 16 * J_S + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) bv[j] = *reinterpret_cast<const i8v2*>(brow + j * 16 * J_S + ks + g * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
        }
        if (kc + J_KC < K) __syncthreads();
    }
    const int base = (mt + mw * 32 + g * 8) * N + nt + nw * 32 + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- K: warp tile 32 M x 64 N (2 A x 4 B = 8 accumulators), block 64 M x 256 N, 8 warps as 2 (M) x 4 (N).
constexpr int K_KC = 64, K_BM = 64, K_BN = 256, K_S = K_KC + 16;
__global__ void __launch_bounds__(256) iu8_k_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                    int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[2][K_BM * K_S];
    __shared__ int8_t sB[2][K_BN * K_S];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mw = warp >> 2, nw = warp & 3;
    const int mt = blockIdx.y * K_BM, nt = blockIdx.x * K_BN;
    auto stage = [&](int buf, int kc) {
        for (int i = tid; i < (K_BM + K_BN) * (K_KC / 16); i += 256) {
            const int row = i / (K_KC / 16), pc = (i % (K_KC / 16)) * 16;
            if (row < K_BM)
                *reinterpret_cast<int4*>(&sA[buf][row * K_S + pc]) =
                    *reinterpret_cast<const int4*>(&a[(size_t) (mt + row) * K + kc + pc]);
            else
                *reinterpret_cast<int4*>(&sB[buf][(row - K_BM) * K_S + pc]) =
                    *reinterpret_cast<const int4*>(&w[(size_t) (nt + row - K_BM) * K + kc + pc]);
        }
    };
    i8v8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    stage(0, 0);
    __syncthreads();
    for (int kc = 0; kc < K; kc += K_KC) {
        const int buf = (kc / K_KC) & 1;
        if (kc + K_KC < K) stage(buf ^ 1, kc + K_KC);
        const int8_t* arow = &sA[buf][(mw * 32 + l) * K_S];
        const int8_t* brow = &sB[buf][(nw * 64 + l) * K_S];
#pragma unroll
        for (int ks = 0; ks < K_KC; ks += 16) {
            i8v2 av[2], bv[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(arow + i * 16 * K_S + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = *reinterpret_cast<const i8v2*>(brow + j * 16 * K_S + ks + g * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
        }
        if (kc + K_KC < K) __syncthreads();
    }
    const int base = (mt + mw * 32 + g * 8) * N + nt + nw * 64 + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- L: 128 threads (4 warps) as 2 (M) x 2 (N), warp tile 32 M x 64 N = 8 accumulators per warp, same
// 64x128 block tile and the same 30 KB of shared as J - so the LDS budget is unchanged but each warp has
// twice the independent accumulators to hide the MMA issue latency.
__global__ void __launch_bounds__(128) iu8_l_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                    int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[2][J_BM * J_S];
    __shared__ int8_t sB[2][J_BN * J_S];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mw = warp >> 1, nw = warp & 1;          // 2 M warps x 2 N warps
    const int mt = blockIdx.y * J_BM, nt = blockIdx.x * J_BN;
    auto stage = [&](int buf, int kc) {
        for (int i = tid; i < (J_BM + J_BN) * (J_KC / 16); i += 128) {
            const int row = i / (J_KC / 16), pc = (i % (J_KC / 16)) * 16;
            if (row < J_BM)
                *reinterpret_cast<int4*>(&sA[buf][row * J_S + pc]) =
                    *reinterpret_cast<const int4*>(&a[(size_t) (mt + row) * K + kc + pc]);
            else
                *reinterpret_cast<int4*>(&sB[buf][(row - J_BM) * J_S + pc]) =
                    *reinterpret_cast<const int4*>(&w[(size_t) (nt + row - J_BM) * K + kc + pc]);
        }
    };
    i8v8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    stage(0, 0);
    __syncthreads();
    for (int kc = 0; kc < K; kc += J_KC) {
        const int buf = (kc / J_KC) & 1;
        if (kc + J_KC < K) stage(buf ^ 1, kc + J_KC);
        const int8_t* arow = &sA[buf][(mw * 32 + l) * J_S];
        const int8_t* brow = &sB[buf][(nw * 64 + l) * J_S];
#pragma unroll
        for (int ks = 0; ks < J_KC; ks += 16) {
            i8v2 av[2], bv[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(arow + i * 16 * J_S + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = *reinterpret_cast<const i8v2*>(brow + j * 16 * J_S + ks + g * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
        }
        if (kc + J_KC < K) __syncthreads();
    }
    const int base = (mt + mw * 32 + g * 8) * N + nt + nw * 64 + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- M: 128 x 128 block tile with a 32-wide K chunk (24 KB of shared, so two blocks per CU still fit).
// 8 warps as 4 (M) x 2 (N), warp tile 32 M x 64 N, 8 accumulators. Arithmetic intensity 128 FLOP/byte against
// 85 for the 64 x 128 tile.
constexpr int M_KC = 16, M_BM = 128, M_BN = 128, M_S = M_KC + 16;
__global__ void __launch_bounds__(256) iu8_m_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                    int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[2][M_BM * M_S];
    __shared__ int8_t sB[2][M_BN * M_S];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mw = warp >> 1, nw = warp & 1;          // 4 M warps x 2 N warps
    const int mt = blockIdx.y * M_BM, nt = blockIdx.x * M_BN;
    auto stage = [&](int buf, int kc) {
        for (int i = tid; i < (M_BM + M_BN) * (M_KC / 16); i += 256) {
            const int row = i / (M_KC / 16), pc = (i % (M_KC / 16)) * 16;
            if (row < M_BM)
                *reinterpret_cast<int4*>(&sA[buf][row * M_S + pc]) =
                    *reinterpret_cast<const int4*>(&a[(size_t) (mt + row) * K + kc + pc]);
            else
                *reinterpret_cast<int4*>(&sB[buf][(row - M_BM) * M_S + pc]) =
                    *reinterpret_cast<const int4*>(&w[(size_t) (nt + row - M_BM) * K + kc + pc]);
        }
    };
    i8v8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    stage(0, 0);
    __syncthreads();
    for (int kc = 0; kc < K; kc += M_KC) {
        const int buf = (kc / M_KC) & 1;
        if (kc + M_KC < K) stage(buf ^ 1, kc + M_KC);
        const int8_t* arow = &sA[buf][(mw * 32 + l) * M_S];
        const int8_t* brow = &sB[buf][(nw * 64 + l) * M_S];
#pragma unroll
        for (int ks = 0; ks < M_KC; ks += 16) {
            i8v2 av[2], bv[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(arow + i * 16 * M_S + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = *reinterpret_cast<const i8v2*>(brow + j * 16 * M_S + ks + g * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
        }
        if (kc + M_KC < K) __syncthreads();
    }
    const int base = (mt + mw * 32 + g * 8) * N + nt + nw * 64 + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}


// ---- N: 128 x 256 block tile, 32-wide K chunk, 36 KB of shared (one block per CU), warp tile 32 x 128 with
// 16 accumulators. Intensity 170 FLOP/byte - the last step on the "bigger tile" axis.
constexpr int N_KC = 32, N_BM = 128, N_BN = 256, N_S = N_KC + 16;
__global__ void __launch_bounds__(256) iu8_n_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ w,
                                                    int M, int N, int K, int* __restrict__ out) {
    __shared__ int8_t sA[2][N_BM * N_S];
    __shared__ int8_t sB[2][N_BN * N_S];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 4, l = lane & 15;
    const int mw = warp >> 1, nw = warp & 1;
    const int mt = blockIdx.y * N_BM, nt = blockIdx.x * N_BN;
    auto stage = [&](int buf, int kc) {
        for (int i = tid; i < (N_BM + N_BN) * (N_KC / 16); i += 256) {
            const int row = i / (N_KC / 16), pc = (i % (N_KC / 16)) * 16;
            if (row < N_BM)
                *reinterpret_cast<int4*>(&sA[buf][row * N_S + pc]) =
                    *reinterpret_cast<const int4*>(&a[(size_t) (mt + row) * K + kc + pc]);
            else
                *reinterpret_cast<int4*>(&sB[buf][(row - N_BM) * N_S + pc]) =
                    *reinterpret_cast<const int4*>(&w[(size_t) (nt + row - N_BM) * K + kc + pc]);
        }
    };
    i8v8 acc[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = i8v8{0,0,0,0,0,0,0,0};
    stage(0, 0);
    __syncthreads();
    for (int kc = 0; kc < K; kc += N_KC) {
        const int buf = (kc / N_KC) & 1;
        if (kc + N_KC < K) stage(buf ^ 1, kc + N_KC);
        const int8_t* arow = &sA[buf][(mw * 32 + l) * N_S];
        const int8_t* brow = &sB[buf][(nw * 128 + l) * N_S];
#pragma unroll
        for (int ks = 0; ks < N_KC; ks += 16) {
            i8v2 av[2], bv[8];
#pragma unroll
            for (int i = 0; i < 2; ++i) av[i] = *reinterpret_cast<const i8v2*>(arow + i * 16 * N_S + ks + g * 8);
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = *reinterpret_cast<const i8v2*>(brow + j * 16 * N_S + ks + g * 8);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = wmma_i8(av[i], bv[j], acc[i][j]);
        }
        if (kc + N_KC < K) __syncthreads();
    }
    const int base = (mt + mw * 32 + g * 8) * N + nt + nw * 128 + l;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int b = base + i * 16 * N + j * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) out[b + e * N] = acc[i][j][e];
        }
}

}  // namespace

int main() {
    const int M = 8192, N = 512, K = 2048;
    std::vector<int8_t> ha((size_t) M * K), hw((size_t) N * K);
    for (auto& v : ha) v = (int8_t) (rand() % 15 - 7);
    for (auto& v : hw) v = (int8_t) (rand() % 15 - 7);

    int8_t *da, *dw;
    int *do1, *do2, *do3;
    CK(hipMalloc(&da, ha.size()));
    CK(hipMalloc(&dw, hw.size()));
    CK(hipMalloc(&do1, (size_t) M * N * sizeof(int)));
    CK(hipMalloc(&do2, (size_t) M * N * sizeof(int)));
    CK(hipMalloc(&do3, (size_t) M * N * sizeof(int)));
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
    const float t_pipe = time_it([&] {
        iu8_pipe_kernel<<<dim3(N / 64, M / 16), 32>>>(da, dw, M, N, K, do2);
    });
    const float t_lds = time_it([&] {
        iu8_lds_kernel<<<dim3(N / D_NB, M / 16), 128>>>(da, dw, M, N, K, do3);
    });
    const float t_opt = time_it([&] {
        iu8_opt_kernel<<<dim3(N / E_N, M / E_M), 256>>>(da, dw, M, N, K, do3);
    });
    const float t_reg = time_it([&] {
        iu8_reg_kernel<<<dim3(N / 64, M / 32), 32>>>(da, dw, M, N, K, do3);
    });
    const float t_wide = time_it([&] {
        iu8_wide_kernel<<<dim3(N / 64, M / 64), 32>>>(da, dw, M, N, K, do3);
    });
    const float t_tuned = time_it([&] {
        iu8_tuned_kernel<<<dim3(N / I_BN, M / I_BM), 256>>>(da, dw, M, N, K, do3);
    });
    const float t_j = time_it([&] {
        iu8_j_kernel<<<dim3((N / J_BN) * (M / J_BM)), 256>>>(da, dw, M, N, K, do3);
    });
    const float t_k = time_it([&] {
        iu8_k_kernel<<<dim3(N / K_BN, M / K_BM), 256>>>(da, dw, M, N, K, do3);
    });
    const float t_l = time_it([&] {
        iu8_l_kernel<<<dim3(N / J_BN, M / J_BM), 128>>>(da, dw, M, N, K, do3);
    });
    const float t_m = time_it([&] {
        iu8_m_kernel<<<dim3(N / M_BN, M / M_BM), 256>>>(da, dw, M, N, K, do3);
    });
    const float t_n = time_it([&] {
        iu8_n_kernel<<<dim3(N / N_BN, M / N_BM), 256>>>(da, dw, M, N, K, do3);
    });
    const int peak_blocks = 1024, peak_iters = 4096;
    const float t_peak = time_it([&] {
        mma_peak_kernel<<<peak_blocks, 256>>>(peak_iters, do3);
    });
    std::printf("iu8 tuned     : %8.3f ms   %7.1f GFLOP/s\n", t_tuned, (2.0*M*N*K) / t_tuned / 1e6);
    std::printf("iu8 j 32x32   : %8.3f ms   %7.1f GFLOP/s\n", t_j, (2.0*M*N*K) / t_j / 1e6);
    std::printf("iu8 n 128x256 : %8.3f ms   %7.1f GFLOP/s\n", t_n, (2.0*M*N*K) / t_n / 1e6);
    std::printf("iu8 m 128x128 : %8.3f ms   %7.1f GFLOP/s\n", t_m, (2.0*M*N*K) / t_m / 1e6);
    std::printf("iu8 l 128thr  : %8.3f ms   %7.1f GFLOP/s\n", t_l, (2.0*M*N*K) / t_l / 1e6);
    std::printf("iu8 k 32x64   : %8.3f ms   %7.1f GFLOP/s\n", t_k, (2.0*M*N*K) / t_k / 1e6);
    {
        const double mmas = (double) peak_blocks * (256 / 32) * peak_iters * 8;
        const double ops = mmas * 8192.0;
        std::printf("mma peak      : %8.3f ms   %7.1f TFLOP/s  (%.2f G MMA/s)\n",
                    t_peak, ops / t_peak / 1e9, mmas / t_peak / 1e6);
    }

    const double flops = 2.0 * M * N * K;
    std::printf("shape M=%d N=%d K=%d  (%.1f MFLOP)\n", M, N, K, flops / 1e6);
    std::printf("simt int8 dot : %8.3f ms   %7.1f GFLOP/s\n", t_simt, flops / t_simt / 1e6);
    std::printf("iu8 wmma      : %8.3f ms   %7.1f GFLOP/s\n", t_iu8, (2.0*M*N*K) / t_iu8 / 1e6);
    std::printf("iu8 pipelined : %8.3f ms   %7.1f GFLOP/s\n", t_pipe, (2.0*M*N*K) / t_pipe / 1e6);
    std::printf("iu8 lds       : %8.3f ms   %7.1f GFLOP/s\n", t_lds, (2.0*M*N*K) / t_lds / 1e6);
    std::printf("iu8 optimised : %8.3f ms   %7.1f GFLOP/s\n", t_opt, (2.0*M*N*K) / t_opt / 1e6);
    std::printf("iu8 regblock  : %8.3f ms   %7.1f GFLOP/s\n", t_reg, (2.0*M*N*K) / t_reg / 1e6);
    std::printf("iu8 wide 64x64: %8.3f ms   %7.1f GFLOP/s\n", t_wide, (2.0*M*N*K) / t_wide / 1e6);
    std::printf("speedup       : %8.2fx (wide vs simt)\n", t_simt / t_wide);
    return 0;
}
