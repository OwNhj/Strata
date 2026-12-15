# Q4F — a 4-bit storage format for WMMA-native expert kernels

Status: **design, not implemented**.  Target instruction: gfx12 `v_wmma_i32_16x16x32_iu4`
(exposed as `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12`), measured at **2.09x** the
int8 rate (`wmma_i32_16x16x16_iu8_w32_gfx12`) at the same issue rate: 24.7 G instr/s,
8192 MAC per instruction against 4096.

## Why not Q4_K

`moe_fused_iq.cu:560-571, 679-686` shows the two costs:

1. **Nibble order is not k order.**  A 32-byte `qs` group holds one sub-block in the low
   nibbles and the next one in the high nibbles, so the values a single lane needs (16
   consecutive k) have to be picked one nibble per byte: a repack of every fragment.
2. **6-bit packed scale/min** (`sc[ib] | sc[ib+4]<<8 ...`) is bit surgery per sub-block, and
   the learned `min` forces the `d_x * sum(a)` machinery.

The int4 WMMA does not remove either cost, so Q4_K reaches only the MAC half of the win.

## Layout

### k-order nibbles

Within a block, `q[k]` is the low nibble of `qs[k/2]` for even k and the high nibble for odd k.
This is the opposite of Q4_K's low/high split and is what makes a lane's 16 values 8 contiguous
bytes.

### Q4F-v1 (phase 1: plain int4, F16 scales)

```c
#define QK_Q4F 32
typedef struct {
    ggml_half d;      // scale
    ggml_half m;      // asymmetric minimum
    uint8_t   qs[16]; // 32 x 4-bit, nibble order = k order
} block_q4f;          // 20 bytes = 5.00 bpw
```

`w[k] = d * q[k] + m` with `q in [0, 15]`.

### Q4F-v2 (phase 2: two-level scales, F8 inner)

```c
// 18 bytes per 32 values = 4.50 bpw
// uint8 qs[16]; uint8 s_e4m3; uint8 m_e4m3;
// plus a per-row tail: ggml_half S_outer, ggml_half M_outer
```

`s_e4m3` and `m_e4m3` are stored **divided by `S_outer`**, so both are O(1) and sit in
E4M3's comfortable range (3 mantissa bits, ~6% relative step -- enough for 16 levels).

```
w[k] = S_outer * (s * q[k] + m) + M_outer
```

### Sizes

| | bytes / 32 values | bpw | K = 2048 (64 blocks + tail 4 B) |
|---|---|---|---|
| Q4F-v1 | 20 | 5.00 | 5.00 |
| Q4F-v2 | 18 + 4/64 | 4.50 | 4.53 |

For reference: Q4_K 4.50 bpw, Q5_K 5.50, Q6_K 6.56.

## Arithmetic

Per 32-value block, with `X = sum x[k]` and `Q = sum q[k]*x[k]`:

```
v1:  dot = d * Q + m * X
v2:  dot = S_outer * (s * Q + m * X) + M_outer * X
```

Both need exactly one integer dot product and one activation sum per block.  The activation
sum (`X`) is the same quantity the existing K-quant kernels keep in `s_as` for the
`min` term (`i8_expert.cuh:67-73`), so the machinery carries over.

### Signed 4-bit fragments

`iu4` takes **signed** 4-bit operands; the stored codes are 0..15.  Feed `q ^ 0x8`
(i.e. `q - 8` in 4-bit two's complement, one XOR per 32 values) and correct:

```
Q = sum q*x = sum (q-8)*x + 8*X
```

so the `+8*X` term joins `m*X` in the epilogue.  Nothing else changes.

### Scalar path

The same block reads without any nibble surgery: `q[k] = (qs[k>>1] >> (4*(k&1))) & 15`.

## Fragment addressing (gfx12, wave32, k = 32 per instruction)

Lane `l` of a 16x16x32 iu4 WMMA holds:

```
A: row (l % 16), k = k0 + 16*(l/16) + j,  j = 0..15   -> 8 bytes
B: column (l % 16), the same 16 k                     -> 8 bytes
C: D[8*(l/16) + i][l % 16], i = 0..7
```

With **weights row-major and activations token-major, both k-packed**, both operands are one
`uint2` load:

```
A(lane l) = *(uint2*)(weights + (row0 + l%16) * (K/2) + k0/2 + 8*(l/16))
B(lane l) = *(uint2*)(acts    + (n0   + l%16) * (K/2) + k0/2 + 8*(l/16))
```

No swizzle, no shuffle, no per-nibble extraction.  The layout is *logical* (row-major /
token-major with k-order nibbles), not fragment-major, so a CPU reader, an int8 path and an
fp8 path all read it the same way.

## Constraints

1. **Inner scale granularity is 32.**  One `iu4`-k32 instruction accumulates 32 k into one
   int32; a per-16 scale would need two accumulations, i.e. the k=16 form, i.e. no 2x.
2. **E4M3 for the inner scale**, normalised by `S_outer`.
3. **`S_outer` is applied once per (row, token)**, never inside the k loop.

## Data flow in the engine (target)

| tensor | today | Q4F | engine touch point |
|---|---|---|---|
| gate/up weights | Q5_K -> int8 codes -> 2x iu8-k16 | Q4F -> 1x iu4-k32 | `moe_fused_iq.cu` gate/up instance |
| X (gate/up activation) | q8_1 | 4-bit, per-32 scale (+ `X` sums) | `quant_act_nat_kernel` |
| H (down activation) | q8_1 | unchanged | - |
| down weights | Q6_K -> int8 -> iu8-k16 | **unchanged** (keeps KL) | - |

## Phases

1. **Pure int4 (Q4F-v1) in llama.cpp**: type, `quantize_row_q4f_ref`, `dequantize_row_q4f`,
   `ggml_vec_dot_q4f_q8_K`, type table, quantize tool.  Quality measured with ppl / KL
   against the FP16 and Q4_K references.  This fixes the nibble order, the asymmetric
   per-32 scale/min and the scalar formula.
2. **F8 inner scales (Q4F-v2)**: replace `d`/`m` with normalised E4M3 + the per-row tail,
   re-measure scaled-only.
3. **strata**: `iq_pack.py` writes Q4F, the fused kernel gets the iu4-k32 gate/up instance,
   the down path is untouched.
