# Q4F — KL / PPL baseline (2026-12-14)

The numbers the strata port has to match, and exactly how they were produced.
Everything here is a **single quantisation from BF16** (no requantising).

## Artifacts

| what | path | notes |
|---|---|---|
| BF16 source (merged) | `/media/seirin/SSD2T_1/gguf/Qwen4-BF16/Qwen4-35B-A3B-BF16.gguf` | 112.8 GB, merged from the 3 HF parts of `unsloth/Qwen4-35B-A3B-GGUF` |
| Q4F model | `/media/seirin/SSD2T_1/gguf/qwen4-q4f-bf16.gguf` | 42.5 GB, 40,493 MiB, **6.0252 BPW** overall, trunk **4.5625 BPW** (PLE stays Q8_0) |
| Q8_0 reference | `/media/seirin/SSD2T_1/gguf/qwen4-q8k-bf16.gguf` | 60.0 GB, 57,203 MiB, 8.5116 BPW |
| corpus | `/media/seirin/SSD2T_1/q4f-baseline/corpus.txt` | 242,613 B, sha256 `67c03c9becdb5d8e...` (llama.cpp README + docs/*.md) |
| Q8_0 logits | `/media/seirin/SSD2T_1/q4f-baseline/q8k_logits.bin` | 506,589,172 B, sha256 `26bb86834a7e189f...` |
| raw logs | `/media/seirin/SSD2T_1/q4f-baseline/ppl_q8k.log`, `ppl_q4f.log` | |
| llama.cpp | `/media/seirin/HDD500G/llama.cpp` @ `0f8f3d7` + `q4f` v2 patch | patch: `/media/seirin/HDD500G/llama.cpp-q4f-v2.patch` (362 lines), self test: `llama.cpp-q4f-selftest.c` |

## Commands

```bash
cd /media/seirin/HDD500G/llama.cpp

# 1. reference logits (Q8_0)
./build/bin/llama-perplexity -m /media/seirin/SSD2T_1/gguf/qwen4-q8k-bf16.gguf \
    -f /media/seirin/SSD2T_1/q4f-baseline/corpus.txt \
    -c 512 --chunks 4 --save-all-logits /tmp/q8k_logits.bin -t 48

# 2. Q4F against those logits (--kl-divergence must be explicit, or the tool only saves)
./build/bin/llama-perplexity -m /media/seirin/SSD2T_1/gguf/qwen4-q4f-bf16.gguf \
    -f /media/seirin/SSD2T_1/q4f-baseline/corpus.txt \
    -c 512 --chunks 4 --kl-divergence --kl-divergence-base /tmp/q8k_logits.bin -t 48
```

## Results

| model | BPW | PPL (4 chunks, n_ctx 512) |
|---|---|---|
| Q8_0 | 8.51 | **3.7907 ± 0.35279** |
| Q4F  | 6.03 (trunk 4.5625) | **4.0716 ± 0.35901** |

**Δ PPL = +7.41 %**

KL of Q4F against the Q8_0 logits:

```
Mean    KLD: 0.559743 ± 0.035414
Median  KLD: 0.053948
90%     KLD: 2.023432
99%     KLD: 4.977304
Mean    Δp : -5.004 ± 0.643 %
```

## Caveats that must stay attached to these numbers

1. **4 chunks × 512 tokens = 2048 tokens.** The PPL error bar (±0.35) is wider than the
   7.4 % delta itself: this is a directional result, not a ranking.
2. **PLE stayed Q8_0 in both files** (its row width is not a multiple of 256, so the
   quantiser fell back). The measured loss is therefore the **trunk only**, which is exactly
   the strata plan (PLE stored separately).
3. The quantiser has **no imatrix** and uses plain per-32 min/max; the E4M3 inner scale is
   the only refinement. An imatrix pass is expected to improve both PPL and the KL tail.

## The format as tested (Q4F-v2)

```c
#define QK_Q4F 256
typedef struct {
    ggml_half d;        // outer scale of the 256 values
    uint8_t   sc[8];    // E4M3, per-32 scale, divided by d
    uint8_t   mn[8];    // E4M3, per-32 minimum, divided by d
    uint8_t   qs[128];  // 8 x 16 B, even k = low nibble  (k-order nibbles)
} block_q4f;            // 146 B = 4.5625 bpw
```

`w[k] = d * (sc[sb] * q[k] + mn[sb])`.

Quantiser detail that mattered: the codes are derived from the **decoded** E4M3 scale/min, and
the scale is bumped one E4M3 ULP when rounding it down would clip the top code. Without that,
the round-trip error sat at 1.29x the d/sqrt(12) bound; with it, 0.989x.
