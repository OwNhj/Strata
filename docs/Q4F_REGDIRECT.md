# Q4F iu4 gate/up: register-direct A fragments (RDNA4-native)

Goal: remove the per-stage weight staging (global -> VGPR -> decode -> LDS -> VGPR fragment, one `nw_barrier()` per
64-value stage) from `native_w11_kernel<T_Q4F, GU>` and take the A fragments straight from the packed blocks in
global memory.  Evidence that this - and not MMA count, epilogue ALU, load count or block size - is where the time
goes: iu8 -> iu4 +1%, epilogue 5 -> 3 FMA +0.4%, float4 scales / aligned qs / header cache / L3 prefetch / 160 B
padding all within noise, while a 16-wave CTA (Blackwell's WR=256) lost 18% / 9%.

## Where the packed nibbles already are the fragment

Checked on gfx1201 (`/tmp/iu4_test`): for `wmma_i32_16x16x32_iu4`, lane l = (l%16, l/16) holds row l%16 and the k
values 32*h + 16*(l/16) + j (j = 0..15), 8 bytes = 16 signed int4.  In a Q4F block (160 B: qs[128] @0, sc[8] @128,
mn[8] @136, d @144) sub-block `sb` occupies exactly qs + 16*sb, so lane l's 8 bytes for (row r, k-block h) are

    a = *(const uint2*)(arow(r) + 160*(s>>2) + 16*(2*(s&3) + h) + 8*(l>>4))

with `arow(r) = blob + ((r & 1) ? geo.up_off : 0) + (fb*(NW_ROWS/2) + (r>>1)) * geo.gu_row` (r = local row, gate/up
interleaved as today) and `h` the 32-value half of stage s.  16-byte block stride and 8-byte offsets keep the load
8-byte aligned; two neighbouring lanes cover one row's 16 B, so a warp touches 16 rows x 16 B = 16 sectors, and the
next 16 B of each row (h = 1 of the same k-block, i.e. the next stage) is the other half of the same 32 B sector.

Unsigned codes are made signed with `x ^ 0x88888888` on both words (as `put` does today), and the 8*scale term of the
min stays in the epilogue: `acc = fma(dx, fma(w0, f, fma(w1, s1, wm)), acc)` with `s1 = d*mn + 8*d*sc`.

## Scales: one table per 256-value block

`sc`/`mn`/`d` are per 256-value block (8 sub-blocks), so the (scale, min) pairs a stage needs are fixed for four
stages.  Replace the per-stage `ws[2][128][4]` with `wsc[2][128][8]` float2 slots (2 buffers x 128 rows x 8 pairs =
8 KB) and publish it once per block:

- at `(s & 3) == 0`: thread (ur, uj) writes its four sub-blocks' pairs, `wsc[bf][ur][2*(2*(s&3)+uj)+...]`, after
  loading the block header (d, sc[sb], mn[sb] - header cached in the raw words as today, or 5 aligned loads);
- one `nw_barrier()` per block instead of four per block (8 per work item instead of 32);
- the buffer index alternates per block (`bf = (s>>2) & 1`), so publishing block b+1 overlaps computing block b.

`load_unit`/`put` stay for the other formats; the Q4F iu4 register-direct path does not call them.

## Work item shape (unchanged on purpose)

128 rows x 64 tokens, 8-wave CTA, 2 blocks/WGP: the WR=256 experiment showed RDNA4 does not want a bigger CTA (the
barrier couples every wave and the H tile then needs ALIAS).  LDS after the change: wsc 8 KB + H tile 64x65x4 =
16.6 KB + srow 256 B ~ 25 KB, i.e. up to 5 blocks/WGP if VGPRs allow - to be measured, not forced.

## Switch and acceptance

- `STRATA_Q4F_REGD=1` (default off) selects the new path; off keeps today's staged path bit-for-bit.
- Correctness: the outputs must match the staged path on the same pack (same xor, same scale/min order, same
  accumulation order per stage: leave the (h, mt, nt) loops and the 3-FMA form untouched), checked with a short
  greedy prompt diff and the sanity cases of the standard bench.
- Performance: official standard bench (`terminal/strata.py bench run --url ... --skip-model-hash`), n=3 medians,
  compare prompt-4k / prompt-16k to 3998 / 4337 (160 B padded, staged).
- Then: profile one layer with rocprof counters (LDS bank conflicts, barrier stalls, VALU/VMEM busy) before choosing
  the next change.

## Measured (official standard bench, n=3 medians, prompt tok/s)

| build | prompt-4k | prompt-16k |
|---|---:|---:|
| stagedA + 160 B pack (baseline) | 3998.4 | 4336.7 |
| register-direct A (STRATA_Q4F_REGD=1) | 3983.9 | 4340.6 |
| register-direct A + STRATA_PF_OCC=4 | 3997.2 | 4333.8 |
| register-direct A + batched WMMA (4 in flight a sub-block) | 3991.0 | 4333.2 |

All neutral.  The staged -> register-direct move removed the weight LDS, its decode and 24 of the 32 per-work-item
barriers; the batched WMMA removed the immediate WMMA -> epilogue dependency; occupancy 2 -> 4 blocks/WGP changed
nothing either.  So on this workload the gate/up kernel is not limited by barriers, LDS staging, occupancy or the
matrix-core issue dependency.

## Where the prompt time actually is (STRATA_PREFILL_TIMING=1, 1635-token prompt, 443 ms GPU timeline)

    gemm gate/up  83 ms (18.8%)   qsa attn   66 (14.9%)   wait copy  61 (13.8%)   host grouping 43 (9.6%)
    gdn           35 (7.9%)       router+sh  18 ( 4.0%)   gdn conv+gates 15 (3.3%)  gather 12 (2.7%)
    combine       13 (2.9%)       qsa proj   10 (2.3%)    qsa select 3, dequant 2, ple 2, hc read 1, embed 0

The Q4F iu4 gate/up kernel sits inside the 18.8% slice, so even making it free is worth at most ~19% of the prompt -
and the restructurings above show its share is not barrier/LDS/issue bound.  The two items larger than any remaining
kernel-side headroom are **wait copy** (13.8%, the expert-stream copies; the 160 B pack also made that stream 9.6%
bigger) and **host grouping** (9.6%).  Next: check whether the gate/up kernel time is dominated by waiting for its
experts' copies (i.e. whether the 18.8% is already overlap-starved rather than compute-starved), and whether the
padding should be dropped again given the copy cost - measured, not assumed.

## Profiling attempt (step 4 of the goal) and what it can and cannot give here

- `rocprofv3 --pid <engine> --attach ...` fails in this environment: `librocprofiler-sdk-rocattach.so.1` returns 1
  (ptrace/permission), so the running server cannot be attached.
- `rocprofv3 --kernel-trace` around `python3 terminal/serve/server.py` traces only the python process; around the
  engine binary in one-shot mode it records just the two `__amd_rocclr_fillBufferUnAligned` dispatches.  Kernel-level
  tracing of this engine does not work here, so the PMC counters (LDS conflicts, barrier stalls, VALU/VMEM busy) are
  not obtainable with the installed tooling.
- The engine's own `STRATA_PREFILL_TIMING=1` profile is the usable evidence.  Full table, 1635-token prompt,
  443 ms GPU timeline:

      gemm gate/up 83 (18.8%)   qsa attn 66 (14.9%)   wait copy 61 (13.8%)   host grouping 43 (9.6%)
      gdn 35 (7.9%)   hc read: mix 22 (4.9%)   hc write 20 (4.5%)   router+shared 18 (4.0%)
      gdn conv+gates 15 (3.4%)   combine 13 (2.8%)   gather 12 (2.7%)   qsa proj 10 (2.3%)
      hc read: down+silu 10 (2.3%)   hc read: up 8 (1.7%)   hc read: inject 8 (1.8%)   gdn out proj 8 (1.8%)
      qsa select 3, qsa: norm/rope 3, dequant 2, ple 2, hc read 1, qsa indexer gemms 1, embed+steps 0

  "gemm gate/up" is the whole fused `experts_native` call (gate/up iu4 + SwiGLU + down Q6_K), so the Q4F iu4 kernel
  itself is a fraction of that 18.8%.

## Conclusion of the RDNA4-native round

Register-direct A + one barrier per 256-value block (steps 1-2) are implemented, correct and measured neutral
(3983.9 / 4340.6 vs 3998.4 / 4336.7); batching four WMMAs per sub-block and 4 blocks/WGP are neutral too.  With the
kernel not bound by barriers, LDS staging, occupancy or the WMMA issue dependency, and with the whole fused GEMM at
18.8% of the prompt, the next deciding measurement is the split *inside* that 18.8% (gate/up vs SwiGLU vs down vs the
activation quantiser).  Proposal: add `STRATA_PF_SPLIT=1` hipEvent marks around the GU launch, the H quantiser and the
down launch in `experts_native`, read them from the engine log for one 4K prompt, and only then pick the next change.

## The split inside the fused GEMM (STRATA_PF_SPLIT=1, hipEvent per call)

`STRATA_PF_SPLIT=1` (diagnostic, synchronises once a call) puts hipEvents around the two launches of
`experts_native`: the gate/up kernel (which also does the SwiGLU and the H int8 quantise) and the down kernel.
12,631-token prompt, 40-layer chunks:

    STRATA_PF_SPLIT: 120 calls, gate/up 2.114 ms, down 1.566 ms per call

With the phase table of the same run (2682 ms GPU timeline):

    qsa attn 997 (37.2%)   gemm gate/up 482 (18.0%)   gdn 183 (6.8%)   hc write 162 (6.0%)
    hc read: mix 130 (4.9%)   gdn conv+gates 121 (4.5%)   qsa select 104 (3.9%)   combine 75 (2.8%)
    hc read: down+silu 74 (2.8%)   qsa proj 70 (2.6%)   hc read: up 67 (2.5%)   router+shared 62 (2.3%)
    gdn out proj 48 (1.8%)   hc read: inject 45 (1.7%)   ple 20, qsa norm/rope 20, gather 14, wait copy 1 (0.0%)

so inside the 482 ms the Q4F iu4 gate/up kernel is 2.114/3.680 = 57% (about **10% of the whole prompt** at this
size) and the Q6_K down is 43% (~7%).  At 1.6K tokens the same split gives gate/up 2.129 / down 1.580 ms; the phase
share there is 18.8% with qsa attn 14.9%.

## Decision for the next step

The gate/up kernel is ~10% of the prompt at 4K-12K context and its restructuring (register-direct A, per-block scale
table, batched WMMA, occupancy 2 -> 4) gives nothing; rocprof counters are unavailable here (attach blocked, child
tracing empty).  Further work on this kernel therefore has at most a ~10% ceiling with no identified lever, while the
profile shows the large items elsewhere: qsa attention (37% at 12K), the gdn block (~13% together), and the
hyper-connection reads/writes (~16% together).  Recorded as the outcome of this goal; a follow-up should target those.
