// Q4F block quantiser, standalone (no deps beyond libm).  Mirrors tools/q4f_quant.py exactly.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <vector>

static float e4m3_to_f32(uint8_t c) {
    const float sign = (c & 0x80) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 0x0F, m = c & 0x07;
    if (e == 0) return sign * (m / 8.0f) * (1.0f/64.0f);
    return sign * (1.0f + m/8.0f) * ldexpf(1.0f, e - 7);
}
static uint8_t f32_to_e4m3(float v) {
    const uint8_t sign = v < 0.0f ? 0x80 : 0;
    float a = std::fabs(v);
    if (!(a == a) || a > 448.0f) a = 448.0f;
    if (a < 0.0009765625f) return sign;
    if (a < 0.001953125f) { int m = (int) std::lrintf(a * 512.0f); if (m > 7) m = 7; return sign | (uint8_t) m; }
    int e2; const float fr = std::frexpf(a, &e2);           // a = fr*2^e2, fr in [0.5,1)
    int e = e2 + 6, m = (int) std::lrintf((2.0f*fr - 1.0f) * 8.0f);
    if (m == 8) { m = 0; e += 1; }
    if (e >= 15) return sign | (15 << 3) | 6;
    if (e <= 0) return sign;
    return sign | (uint8_t)((e << 3) | m);
}
static inline int round_q(float v) { int q = (int) std::nearbyintf(v); return q < 0 ? 0 : (q > 15 ? 15 : q); }

static size_t quant_block(const float* x, uint8_t* out) {   // 256 floats -> 160 bytes: qs@0, sc@128, mn@136, d@144
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const float d = amax > 0 ? amax : 1.0f;
    const _Float16 h16 = (_Float16) d;                      // RNE, same as np.float16
    std::memset(out, 0, 160);
    std::memcpy(out + 144, &h16, 2);
    uint8_t sc[8], mn[8];
    for (int sb = 0; sb < 8; ++sb) {
        const float* xs = x + sb*32;
        float vmin = xs[0], vmax = xs[0];
        for (int j = 1; j < 32; ++j) { vmin = xs[j] < vmin ? xs[j] : vmin; vmax = xs[j] > vmax ? xs[j] : vmax; }
        const float b = (vmax - vmin) / 15.0f;
        uint8_t c = f32_to_e4m3(b / d);
        if (e4m3_to_f32(c) < b / d) c = (uint8_t)(c + 1);
        const uint8_t m = f32_to_e4m3(vmin / d);
        const float sd = e4m3_to_f32(c), md = e4m3_to_f32(m);
        const float isd = sd > 0 ? 1.0f/sd : 0.0f;
        sc[sb] = c; mn[sb] = m;
        uint8_t* qs = out + sb*16;
        for (int j = 0; j < 16; ++j) {
            const int q0 = round_q((xs[2*j    ] / d - md) * isd);
            const int q1 = round_q((xs[2*j + 1] / d - md) * isd);
            qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    std::memcpy(out + 128, sc, 8);
    std::memcpy(out + 136, mn, 8);
    return 160;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s in.f32 out.bin [nrows]\n", argv[0]); return 1; }
    FILE* fi = std::fopen(argv[1], "rb");
    FILE* fo = std::fopen(argv[2], "wb");
    if (!fi || !fo) { std::perror("open"); return 1; }
    std::vector<float> row(2048);
    std::vector<uint8_t> blk(160);
    long rows = 0;
    while ((long) std::fread(row.data(), sizeof(float), 2048, fi) == 2048) {
        for (int b = 0; b < 8; ++b) { quant_block(row.data() + b*256, blk.data()); std::fwrite(blk.data(), 1, 160, fo); }
        ++rows;
    }
    std::fprintf(stderr, "rows=%ld bytes=%ld\n", rows, rows*8*160);
    std::fclose(fi); std::fclose(fo);
    return 0;
}
