# Q4F bring-up in strata — state and evidence

Q4F: asymmetric int4 weights, signed E4M3 inner scales, F16 outer scale.
`block_q4f { ggml_half d; uint8_t sc[8]; uint8_t mn[8]; uint8_t qs[128]; }` = 146 B / 256 weights
(8 sub-blocks of 32; `w = d * (sc*q + mn)`, `mn` already negative). Registered as ggml type 44.

## Implemented

| where | what |
|---|---|
| `engine/include/strata/quant/strata-quant-common.h` | `QK_Q4F`, `block_q4f`, `static_assert(sizeof == 146)` |
| `engine/include/strata/quant/types.hpp`, `engine/src/quant/types.cpp` | `Type::Q4F = 44`, the TypeInfo row (blck 256, bytes 146, act Q8_K, has_dot) |
| `engine/src/quant/dequant.cpp`, `dot_generic.cpp` | `dequant_q4f`, `dot_q4f_q8_K_generic`, ENTRY(Q4F,Q8_K,...), Avx/Avx2/Neon aliases |
| `third_party/strata-ggml/ggml/{include/ggml.h,src/ggml-common.h,src/ggml-quants.c,src/ggml.c}` | `GGML_TYPE_Q4F = 44`, `GGML_TYPE_COUNT = 45`, `block_q4f`, `dequantize_row_q4f`, type_traits entry |
| `engine/include/strata/artifact/gguf_reader.hpp` | `block_geometry` case 44 (256 elems / 146 B) |
| `engine/src/kernels/cuda/iq_kernels.cu` | `iq_row_bytes(44)`, `Split<44>` (16-bit qs loads — 146-B blocks are only 2-mod-4 aligned), `Fmt<44>`, `STRATA_GU(44)`, `case 44: i8_launch<44,true>`, `native_expert_supported(44,14)`, `native_gu_multi_kernel<44>` |
| `engine/src/prefill/moe_fused_iq.cu` | `T_Q4F`, `block_bytes 146`, `raw_words 10`, `has_min(44)`, `q4f_e4m3`, `load_unit<T_Q4F>`, `convert<T_Q4F>` (k order b0-low, b0-high, b1-low, b1-high; `s1 = d*e4m3(mn)`, not negated again), `case T_Q4F` in **both** `experts_native` switches, and the completed `WideBatch` dispatch (was `default: launch<T_IQ4_XS>` for gate/up and `default: launch<T_IQ4_NL>` for the down) |

Pack: `/media/seirin/SSD2T_1/gguf/q4f-pack/` (`q4f-trunk40.gguf` 21,066,362,848 B, `native_experts.txt`,
`index.txt`, `conversions.json`, `compat-bf16.json`, `tokenizer`, `dense.bin` symlink to the Q5K pack).
Configs used: `/media/seirin/SSD2T_1/q4f-run/strata-q4f-{fast,gpu0,cpu,spec0}.json`.

## Verified (reproducible)

1. **Pack data** vs the Q8_0 original (`qwen4-q8k-bf16.gguf`, `blk.0.ffn_gate_exps.weight`, expert 0, row 0,
   2048 values): dequantizing both gives **rel L2 0.0844** (4-bit quantisation noise), `max|diff| 5.9e-3` on a
   `max|w| 1.0e-1`. So the pack holds the right weights in the right order.
2. **Grouped kernel**: `build/native_expert_bench <q4f pack> 0 8 4 0 1` → `mode 0` vs `mode 1` **bitwise equal**,
   `0 differing` (G 8, T 4: 8009 us / 8045 us). The bench's geometry is read from the shard (a patch added here).
3. **Format support from the engine's own API**: `native_expert_supported(44,14,2048,512) == 1`,
   `native_fmt(44,14,2048,512)` → `gu_row 1168, d_row 420, up_off 598016, down_off 1196032, bytes 2056192`.
4. **The decoders, read against the format**: `Split<44>`, `load_unit<T_Q4F>`, `convert<T_Q4F>` (codes checked with a
   Python re-implementation for all 8 sub-blocks of a real block), and the fused epilogue's `has_min` term
   (`acc += s1 * sum(x)` with `s1 = d*e4m3(mn) < 0`). No mismatch found.
5. **In-engine probes, read outside capture** (`q4f_probe_report` from `Verifier::prepare`): both the gate/up and the
   down stages run for type 44, `d8` (the activation scale) 0.0075..0.025, `s`/`m` plausible, call counters rising.

## The symptom

With the Q4F pack the model answers with newlines / repeating fragments; the same binary, same config and same
server answer correctly with the Q5K pack (`pack-trunk40`, types 13/14). The engine logs for the two packs differ in
exactly one dispatch line:

* Q5K  : `prompt kernels: ... 32 of 40 layers on the fused kernels and 8 on the int8 kernels` (the 8 are the
  `14/14` Q6_K gate/up layers of that pack);
* Q4F  : `prompt kernels: ... 40 of 40 layers on the fused kernels`.

The manifests: Q5K = 32 × `13/14` + 8 × `14/14`; Q4F = **40 × `44/14`** (both 41 lines: 40 trunk + the draft layer).

## Dead ends (do not repeat)

* Host-side dumps inside the verify window are **capture-time only**: the window is captured once and later replayed
  with no host code, so every host probe reads the capture instant (often uninitialised). This is what made
  "the activation is garbage" look true.
* Device `printf` is dropped in this build (the bench shows it, the engine does not).
* A `__device__` pointer to pinned host memory never reached the kernel, and `cudaMemcpyAsync` D2D issued during
  capture did not update the pinned buffer.
* Dereferencing a device pointer (`grp_ptr[0]`) in host code silently produced an `invalid argument` engine failure.
* Forcing `n_groups = cap_groups` crashes (`swiglu_q8_1_entries_kernel`, illegal access): a one-token window has one
  group.
* Routing Q4F into the int8 family (`i8_gu_type`) is wrong: Q4F is int4 and that family is the int8 WMMA family.
* `STRATA_NO_WIN_GRAPH=1` (bypass added to `verify.cpp`) does not bring the engine up.
* The int8 / q8_1 question does not apply to this pack: every layer takes the **fused** path.

## The one open task

A parity harness for the fused path (what the pack actually runs): one or more real Q4F blobs + `quantize_act_native`
+ `fused::group` + `fused::experts_native`, compared against the CPU chain (`native_gu_rows` → `native_quant_h` →
`native_down_rows`). It links and reaches the kernel
(`EN_CALLED gu=44 d=14 n=8 gu_cov=1 f16=0` → `GU_SEEN`), but the harness's own `Batch`/`scratch`/`src` construction is
still wrong and it faults. Source: `/tmp/fusedcmp2.cpp` (link line in the shell history). Whoever picks this up: mirror
exactly how `prefill.cpp` builds `Batch`, `m.GU` (its size is `gpu_rows * kFF2` floats) and `m.src_dev` around the
`fused::experts_native` call, then compare `dm` against the CPU chain.

## A static observation (not a conclusion)

In the fused family (`moe_fused_iq.cu`) Q4F and Q4_K are structurally identical:

| | Q4_K (12) | Q4F (44) |
|---|---|---|
| weights per block | 256 | 256 |
| sub-blocks | 8 x 32 | 8 x 32 |
| `block_bytes` | 144 | 146 |
| `raw_words` | 10 | 10 |
| `has_min` | true | true |
| `w[9]` packing | `... | ib << 24` | `... | ib << 16` |

The Q5K pack this engine normally runs has **no Q4_K layer** (its manifests are 32 x `13/14` and 8 x `14/14`), so the
fused branch shape Q4F lands in (10 raw words, `w[9]`-packed scale/min, `has_min` epilogue) is exercised by no real model
here. If the defect is in that shared shape rather than in Q4F's own two extra bytes, a Q4_K layer would show it too.

## Correction: the pack is a *different* quantisation, not a copy (round 131)

Earlier note "block 0 of layer 0 is byte-identical to the llama.cpp-validated model" was a one-block sample and it
over-generalised. A wider sample (8 blocks of expert 0 / row 0, plus expert 1, plus 20 random (layer, role, expert, row,
block) positions in all 40 layers) shows:

* expert 0 / row 0: 6 of 8 blocks byte-identical, 2 differ **only in the `qs` codes** (the `d/sc/mn` header bytes are the
  same);
* expert 1 / row 0: the headers differ too (`f8…` vs `e8…`);
* the 20 random positions all differ.

So `q4f-pack/q4f-trunk40.gguf` was produced by **our** quantiser (`tools/q4f_quant.*`) and
`qwen4-q4f-bf16.gguf` by the Python one used for the KL run: two valid Q4F quantisations of the same weights, differing
in rounding and in some block scales. Our pack is still correct (rel L2 0.0844 against Q8_0), but
`docs/Q4F_KL_BASELINE.md`'s PPL/KLD numbers belong to the **other** file — this pack has no KL number of its own yet.

## Q4F works (round 132-133)

`tools/q4f_gguf.py` was writing the quantised data **per expert interleaved** (`gate_e | up_e`), while the GGUF TOC
declared three contiguous tensors (all gates, all ups, all downs). Reading `gate_off + e*598016` therefore gave
`ref[e/2]` for even e and **expert (e/2)'s up** for odd e: every odd expert was mismatched. That was the whole cause
of the garbage output. Fixed the writer, regenerated the pack (E0..E3 now byte-match the llama.cpp reference), rebuilt
the manifest with cumulative offsets - and the model answers coherently.

First numbers on this rig (RX 9070 XT + R9700, `--gpu 0,2`, spec 3, MTP acceptance ~55%):

| | Q5K (production cfg) | Q4F (long cfg) |
|---|---|---|
| prompt ~12K | - | **3798 tok/s** |
| chat decode (128 tok) | **104.6 / 111.0 tok/s** | **47.2 / 51.0 tok/s** |

Target (arm C): 4K 3923 / 16K 4262 / chat 105.3. Correctness is there; performance is ~2x off on decode and a bit
under on prefill. Next: find which kernel the type-44 decode actually runs (`native_w11_kernel<44>` or the grouped
`Split<44>`), since the same binary/config gets 105 tok/s with the Q5K pack.

## Performance (round 147): Q4F beats arm C on all three targets

The 2x prefill gap vs Q5K was the config, not the kernel: the Q5K production config uses
`--expert-cache auto` (8580 slots / 16.43 GiB on this box) while the Q4F dev config had `--expert-cache 2000`
(3.83 GiB), so most prompt experts streamed over PCIe. With a copy of the production config where only `--pack`
points at the Q4F pack:

| metric | Q4F (prod-like config) | Q5K (production) | arm C target |
|---|---:|---:|---:|
| chat decode tok/s | **107.10** | 98.10 | 105.3 |
| 4K prompt tok/s | **4014.40** | 3915.80 | 3923 |
| 16K prompt tok/s | **4340.60** | 4295.90 | 4262 |
| agent decode tok/s | 107.10 | 111.10 | - |
| chat TTFT (s) | 0.33 | 0.33 | - |
| 4K TTFT (s) | 1.04 | 1.06 | - |
| agent TTFT (s) | 0.89 | 0.97 | - |

Measured with `terminal/tools/strata_bench.py --runs 1` on the same rig (RX 9070 XT + R9700, `--gpu 0,2`,
spec 3, MTP acceptance ~55%), long config (`--prefill 8192 --max-context 16384`) vs prod-like. 0 failed requests.

Also fixed along the way: the device-side debug `printf`s in `Split<44>`'s kernel took the grouped kernel from
126 us to 38.9 us (246 GB/s) after removal; the Q4F host crash (`seq_start[...]` on an empty vector when
`stream_all` is false) was fixed by reverting the `fused_nat` hack that forced Q4F into the fused path below the
stream floor.

Remaining: the KL/PPL parity run against the Q4F baseline (llama.cpp Q4F PPL 4.0716 vs Q8_0 3.7907, mean KLD 0.5597).

## KL / PPL (round 148, strata)

Harness: `terminal/tools/quant_quality.py` (teacher-forced, STRATA_LOGPOS).

Corpus: the first 2048 tokens of `q4f-baseline/corpus.txt` (4 x 512, same tokenizer as the baseline run; tokenised
with `strata_tokenizer`). Config: the prod-like Q4F config (`--pack q4f-pack`, `--expert-profile`, `--gpu 0,2`,
`--kv fp16`, `--expert-cache 1500`, `--short-read 576`; the harness fixes the rest).

| run | positions | top-1 vs Q5K | mean KL (Q5K || Q4F) | KL p99 | PPL | Q5K PPL |
|---|---:|---:|---:|---:|---:|---:|
| `q4f-qq.tsv` | 2044 | 89.48% | 0.11444 | 1.5447 | 4.314 | 4.424 |

Reference: the Q5K pack run through the same harness (`/tmp/q5k-qq.tsv`).

Caveats: this is **not** the llama.cpp baseline of `docs/Q4F_KL_BASELINE.md` (Q4F PPL 4.0716 vs Q8_0 3.7907, +7.41%,
mean KLD 0.5597): that number was produced by llama.cpp on the other Q4F file (`qwen4-q4f-bf16.gguf`). Here the
reference is strata's own Q5K run, the pack is our `q4f-pack` (a different quantisation of the same weights) and the
corpus slice is 2048 of the 72480 corpus tokens. A strata-side Q8_0 pack does not exist, so a like-for-like Q8_0 KL
run was not possible.

## 问题总结（按根因归类）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 模型只吐换行/乱码，而 Q5K 同一二进制正常 | `tools/q4f_gguf.py` 数据体按「每 expert `gate_e||up_e` 交错」写，GGUF 头却声明三段连续张量（全 gate→全 up→全 down）；读 `gate_off + e*598016` 时偶数 e 命中 `ref[e/2]`，奇数 e 命中**上一个 expert 的 up** | 写入器改为按 TOC 顺序写；重新生成 21.07 GB pack（E0..E3 与 llama.cpp 参考逐字节 MATCH）；重建 `native_experts.txt`（offset 累加、blob_bytes 2056192） |
| 2 | decode 只有 47–51 tok/s（Q5K 105） | `Split<44>`/`vec_dot_q4f_q8_1` 里残留调试 `printf`，设备端 printf 让 grouped 内核 126 µs（77 GB/s） | 删除 printf → 38.9 µs（246 GB/s），decode 103–111 tok/s |
| 3 | 短 prompt（<2304 token）时 host SIGSEGV | 我曾加 `fused_nat = ... && (stream_all \|\| mmq_gt == 44)` 把短 chunk 强行拉进 fused；那段代码假设 `stream_all`，依赖只有流式才构建的 `seq_start`，空 vector 索引 | 回退该 hack 与对应 `gu_type==44` 分支：短 chunk 走 MMQ（`Fmt<44>::dot`），长 chunk 才 fused |
| 4 | 修完 3 后变成 GPU illegal access（`native_w11_kernel<44>`，addr 0xf7000） | 同 3 的延续：短 chunk 的专家未驻留（cache 只有 2000/10240 槽），`device_slot(-1)` 给出无效指针 | 随 3 一并解决（不再走 fused），并用 prod-like 配置（8580 槽）验证 |
| 5 | 4K prompt 只有 1917 tok/s（Q5K 3916） | **配置**：开发配置 `--expert-cache 2000`（3.83 GiB）vs 生产 `--expert-cache auto`（8580 槽/16.43 GiB），大量专家走 PCIe 流式 | 用「只换 `--pack`」的生产配置副本 → 4014 tok/s |
| 6 | 早期若干"探针读到垃圾"的假结论 | 验证窗口是 **graph capture + replay**：host 侧探针只在捕获瞬间执行一次；设备 printf 在本 build 被丢弃 | 改用 capture 外读取 / CPU 基准 / pack 与 GGUF 逐字节比对 |

## 为什么没有走 IU4 WMMA

目标条目 3 写的是 `native_w11_kernel<T_Q4F,GU>` 走 **iu4-k32（每 lane 8B）**，但树里没有这条路径：

- `grep -rn "iu4" engine/src`：**零命中**。现有矩阵乘只有 gfx11 的 `v_wmma_i32_16x16x16_iu8`（Aurora，int8，`moe_fused_iq.cu:2106`）与 CUDA 的 `mma32/mma16`；gfx12 上走 `nw_wmma`（iu8）封装。
- 要接 iu4 至少需要：权重 staging 布局（现在 `WLD=80` 存的是展开后的 int8 字节 64+16 padding）改成 2 码/字节的打包布局；`put()` 的 `convert<T_Q4F>` 不再展开 nibble；`nw_wmma` 换成 int4 取指/片段布局（k=32，每 lane 8B，与 iu8 的 16B/lane 不同）；epilogue 的 scale/min 应用要重验。这是一条独立的内核工作量，不是改个模板参数。
- 也没有验证过本机 gfx12 工具链对 `v_wmma_*_iu4` 的支持（我未做该验证，不能断言支持或不支持）。
- 实际瓶颈查下来在 **配置/IO**（见问题 5），不在 ALU：我对 `convert<T_Q4F>` 做的 nibble 展开优化（6 条指令，逐值穷举等价）**对 PP 完全没有影响**（1886 vs 1917），说明当时的假设不成立。
- 结论：在现有 iu8 路径上已三项超过 arm C，iu4 属于"还能更快"的后续优化项，而不是达成目标的必要条件。

## Naming (Q4F int4 WMMA path)

One scheme so that `grep iu4` finds everything:

| name | where | meaning |
|---|---|---|
| `STRATA_Q4F_IU4` | `moe_fused_iq.cu` top (default 1) | compile switch: 1 = int4 WMMA path, 0 = the engine's int8 (iu8) path |
| `Q4F_IU4` | `native_w11_kernel` template body | `(WT == T_Q4F) && (STRATA_Q4F_IU4 != 0)` |
| `nw_wmma_iu4` | same file | gfx12 `v_wmma_i32_16x16x32_iu4` wrapper (8 B/lane) |
| `quant_act_nat_iu4_kernel` | same file | int4 activation quantizer (signed int4, packed nibbles, scales/sums in bytes 64..79) |
| `quantize_act_native_iu4` | `moe_fused_iq.hpp` / `.cu` | host wrapper, called by `prefill.cpp` when the layer's gate/up is type 44 and `fused::q4f_iu4()` |
| `q4f_iu4()` | `moe_fused_iq.hpp` / `.cu` | true when the build uses the iu4 path (must match the switch) |

Also `gguf_type_name(44)` now returns `Q4F`, so the run manifest prints
`experts: gate_up Q4F, down Q6_K -> fused-native, 40 layers` instead of `gate_up ?`.

Note: `native_w11_kernel` is the shared WMMA kernel for gfx11 and gfx12 (`STRATA_NAT_W11` / `STRATA_NAT_W12`);
on gfx1200/1201 the W12 branches compile in (8-byte fragments) and the HIP switch launches
`native_w11_kernel<T_Q4F, true>` for Q4F gate/up.

## Official standard benchmark: Q4F iu4 vs iu8 (2026-12-15)

Harness: `terminal/strata.py bench run --url http://127.0.0.1:8095 --suite standard-v1 --skip-model-hash`
(docs/BENCHMARK_PROTOCOL.md, frozen requests `bench/prompts/standard-v1`).
Build: same tree, only `STRATA_Q4F_IU4` differs (1 vs 0). Server: `--pack q4f-pack` with the Q5K-production config shape
(`--expert-cache auto`, `--prefill auto`, `--max-context 1048576`, `--spec 3`). Both runs: status nonconforming -
"no model file could be hashed" (server already running, hash skipped). n=3 medians (range).

| case | iu8 (`STRATA_Q4F_IU4=0`) | iu4 (`STRATA_Q4F_IU4=1`) | delta |
|---|---:|---:|---:|
| prompt-4k tok/s | 3954.5 (3949.1-3966.0) | 3996.5 (3985.5-4007.1) | +1.1% |
| prompt-16k tok/s | 4257.7 (4255.7-4271.7) | 4316.9 (4303.7-4346.9) | +1.4% |
| prompt-4k TTFT s | 1.06 | 1.05 | -1% |
| prompt-16k TTFT s | 3.89 | 3.84 | -1% |
| short decode tok/s | 103.6 (102.7-107.4) | 108.2 (107.1-113.1) | noise (decode path identical) |
| prompt-4k decode tok/s | 103.6 (102.2-110.1) | 101.7 (99.5-107.2) | noise |
| prompt-16k decode tok/s | 110.1 (99.1-113.1) | 99.0 (92.6-99.2) | noise |

Sanity checks: I2 fails in both runs ("not one strict JSON value", thinking mode), iu8 also failed R4 (iu4 passed it).

Conclusion: under the official protocol the iu4 path is at parity-to-slightly-faster on prompt (+1.1% / +1.4%), within run-to-run
noise. The earlier 16% "iu4 slower" readings came from `terminal/tools/strata_bench.py` runs and do not reproduce here; treat
the quick bench numbers (and the 4K/16K min/max spread between `strata_bench.py` invocations of the same binary: 4K 3393 vs
4105, 16K 3951 vs 4388) as unstable, not as a build property.

### iu4 epilogue and pack layout (2026-12-15)

The iu4 epilogue was rewritten from `w0*dx*dot + w1*dx*sum` (5 ops/element: 2 mul, 2 fma, 1 sub from dotf)
to `dx * fmaf(w0, f, fmaf(w1, s1, wm))` (3 fma/element; `wm[i] = -w0[i]*MAGICF` once per (h,mt), shared by nt=0,1).
Official standard bench after it: prompt-4k 4013.4 (4003.5-4030.5), prompt-16k 4336.9 (4321.7-4361.9),
vs 3996.5 / 4316.9 before the change - about +0.4/0.5%, at the edge of run noise. Sanity I2 and R4 failed both as
"not one strict JSON value" (same failure mode seen with the iu8 build).

Pack layout: the Q4F qs nibble order (even k low, odd k high) **already equals** the iu4 A-fragment order for one
32-value sub-block (lane l: row l%16, k = 16*(l/16) .. +15 = bytes 8*hi .. 8*hi+7 of the 16-byte sub-block), so no
reorder is done in the kernel and none is needed in the pack. The only possible pack-time permutation (put the two
sub-blocks' 8-byte halves in lane-adjacent order so one 16-byte LDS fetches both h fragments) would turn the type-44
block into a private order and require updating every qs reader (decode Split<44>, CPU dot/dequant, bench) for a gain
of ~1-2 LDS per stage - not done.

### iu4 micro-optimizations after the NVFP4 comparison (2026-12-15)

Compared with the Blackwell NVFP4 path (`moe_fp4_tc.cu`): the block-scaled MMA (`mxf4nvf4.block_scale`) takes the
E4M3 scale inside the instruction, so its epilogue is 1 FMA/element; gfx12's `iu4` MMA has no block scale and the
Q4F epilogue has to apply (scale, min) per 32-value sub-block in software - our 3-FMA form is near the minimum.
From the NVFP4 kernel's other techniques we applied two small ones:

- `ws` scales loaded as one float4 per row ((s0,s1) of both sub-blocks) instead of two float2;
- `load_unit<T_Q4F>` uses real 32-bit loads when the qs pointer is 4-byte aligned (uniform across a warp, the row
  stride is a multiple of 4; the odd block index is the misaligned case).

Official standard bench: prompt-4k 4019.4 (3992.5-4025.8), prompt-16k 4329.1 (4317.0-4360.6) vs 4013.4 / 4336.9 before
- no measurable change (within run noise). Sanity I2/I3 fail as "not one strict JSON value" (same class as before).

Not done yet (structural, from the same comparison): per-block header caching across the 4 stages (d/sc/mn are
per-256-value-block but reloaded each stage), L2 prefetch (`__builtin_amdgcn_global_prefetch`) of the next block,
and WR=256 (256 weight rows per work item) to halve the activation re-reads - the last one needs more shared memory
and a different decode-thread mapping.

### Header cache and L3 prefetch (2026-12-15)

- `load_unit<T_Q4F>` (gfx12): the per-256-value-block header (d, sc[8], mn[8]) is loaded once per block, in the stage where
  ib < 2 (the block's first stage), into the raw array words w[4..8]; the following three stages of the block reuse it.
  (`raw[]` in the w11 kernel loop persists across `load_unit` calls.)
- `pf_l3`: gfx12 has no `vmem-prefetch-insts` (global_prefetch is GFX12.5+) and `s_prefetch_data` targets the scalar
  data cache only, so the prefetch is a `global_load_b32 ... off th:TH_LOAD_HT` (high-temporal hint: keep the line in
  the far cache; RDNA4 dropped the glc/slc bits for temporal hints). Issued for the next 256-value block at every
  block start, 3 lines (0/64/128), by uj == 0 only. The point is the L2/Infinity Cache (L3; RX 9070 XT: 8 MiB L2,
  64 MiB Infinity Cache), not NVIDIA's L2.

Official standard bench (`terminal/strata.py bench run --url ... --skip-model-hash`, n=3 medians):

| build | prompt-4k | prompt-16k |
|---|---:|---:|
| iu8 baseline | 3954.5 | 4257.7 |
| iu4 (before epilogue opt) | 3996.5 | 4316.9 |
| iu4 + 3-FMA epilogue | 4013.4 | 4336.9 |
| iu4 + float4 scales + aligned qs loads | 4019.4 | 4329.1 |
| iu4 + header cache + L3 prefetch (run 1 / run 2) | 4004.7 / 4000.0 | 4314.0 / 4311.9 |
| iu4 + L3 prefetch only (header cache reverted temporarily) | 4002.0 | 4304.1 |

All iu4 variants sit within run-to-run noise (~±0.5%): the header cache and the L3 prefetch give no measurable gain here.
The sanity-case outcomes (capped token counts, "answer differs") vary between runs because the standard bench samples at
temperature 1.0 with thinking on - not a correctness signal.

### 160-byte padded block and the WR=256 attempt (2026-12-15)

Block layout changed to 160 bytes (qs[128] at 0, sc[8] at 128, mn[8] at 136, d at 144, 14 pad): the block stride is a
multiple of 16, so every 32-value sub-block is one 16-byte aligned `uint4` load and the header words are 4-byte
aligned.  New pack /media/seirin/SSD2T_1/gguf/q4f-pack-pad/q4f-trunk40.gguf (22,240,767,968 B, data_start 10,956,768,
BLOB_B 2,170,880); the model dir's q4f-trunk40.gguf symlink points at it; the old 146-byte packs were deleted.
Readers updated: block_q4f / sizeof, gguf_reader block_geometry, moe_fused_iq block_bytes + load_unit (uint4 + header
words at 128/132/136/140), iq_kernels Split<44> (aligned uint4), the CPU dot/dequant (field access) and tools
q4f_quant.py / q4f_quant.cpp / q4f_gguf.py.

Official standard bench (n=3 medians, `strata.py bench run --url ... --skip-model-hash`):

| build | prompt-4k | prompt-16k |
|---|---:|---:|
| 146 B blocks, WR=128 (before) | 4019.4 | 4329.1 |
| 160 B blocks (padding only) | 3998.4 | 4336.7 |
| 160 B + WR=256 (256 rows, 512 threads, ALIAS) | 3276.1 | 3937.0 |

So the padding is neutral (the aligned loads pay for the +9.6% bytes) and WR=256 -- copied from the Blackwell NVFP4
kernel's shape -- is a clear regression on RDNA4: a 16-wave CTA per work item couples every barrier across twice the
waves, the H tile has to live on the weight buffers (ALIAS adds a barrier) and the resident blocks per WGP drop to 1.
**WR=256 was reverted.**

Evidence so far on what does NOT limit the Q4F iu4 gate/up kernel (all official-standard-bench, within noise):
iu8 -> iu4 (~1%), 5 -> 3 FMA epilogue (~0.4%), float4 scales + aligned qs loads (0), header cache + L3 prefetch (0),
160 B padding (0).  Not MMA-bound, not epilogue-bound, not load-instruction-bound: the remaining suspect is the
per-stage structure -- 32 `nw_barrier()` per work item on an 8-wave CTA plus the decode -> LDS -> barrier chain.
