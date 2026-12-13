# QSA 打分器重写（gfx12 / HIP）— 实施计划

依据（同机空载实测，2026-12-11）：

| 实验 | 结果 | 结论 |
|---|---|---|
| 注意力矩阵工作量减半（STRATA_PA_FAST=1） | 525K prompt：PP 3268.5 → 3218.5 | 注意力不是 MMA 瓶颈 |
| 打分器矩阵核 vs SIMT（STRATA_SELECT_WMMA=0） | qsa select 38,641 → 44,579 ms（矩阵核仅 +13%），PP 3268.5 → 3130.3 | 打分器不是 MMA 瓶颈 |

⇒ 两者都是**访存受限**。换更快指令（IU8）单独使用收益 ~3%，不值得单独做。

## 目标

`qsa select` 在 210K 上下文占 prefill 13.1%，525K 占 24.1%。把 key 的重复读取打掉。

## 落点

- 现状：`engine/src/kernels/cuda/qsa_select.cu:823` `block_scores_wmma_kernel`
  （HIP/gfx12，bf16 WMMA，注释自述 “No LDS for keys … the 16 query tiles of a launch re-read them from L2”，`WQT=16`）
- 模板：`engine/src/kernels/cuda/qsa_select.cu:669` `block_scores_tc_kernel`
  （CUDA/TF32，**已经**把 Q 与 K 都放进 LDS，`TC_QT` query × `TC_NB` key block × `TC_ITER` 迭代）

## 做法

1. 新增 `block_scores_wmma_l2_kernel`：照 669 的循环骨架（Q/K 双 LDS、`TC_ITER`、`hi_nbid` 早退），
   后端换 gfx12 IU8 WMMA。
2. IU8 的作用是**容量**不是速度：每 query 的 LDS 从 3×bf16 降到 3×int8（1/2），
   同 CTA 能吃下更多 query ⇒ key 复用率提升。
3. 精度：必须保留分解（hi/mid/lo 三段），否则块选择翻转率会超容差。
4. 开关 `STRATA_SELECT_IU8=1`，默认关；原路径不动。

## 已确认的 API（可直接抄）

```cpp
// gfx12: 每个 lane 8 个 int8（uint2）
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
// 参考：engine/src/prefill/moe_fused_iq.cu:2172-2176
// gfx12 bf16 版本（现有打分器）：__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
// 片段布局：SEL_KL=8 / SEL_KOFF(g)=g*8 / SEL_ROW(i,g)=g*8+i（qsa_select.cu:787-800）
```

## 验收

- 正确性：与原打分器逐元素对比，选中集合翻转 ≤0.5%
- 性能：`qsa select` −30% 以上（210K ≈ PP +4%，525K ≈ PP +7%）
- 不达标不合入

## 更新 2026-12-11 18:3x

### profiling 受挫（记录，避免重复踩）

- `rocprofv3 --pid` attach：`ptrace_scope=0` 也不管用，`librocprofiler-sdk-rocattach.so` 返回 1
  —— 该机制要求目标进程**启动时**注入工具库。
- `rocprofv3 -- python3 server.py`：引擎子进程的 kernel 没被记录（`tr_kernel_trace.csv` 仅 600 B）。
- 要 kernel trace 只能改 server.py 的 spawn（给子进程透传 `HSA_TOOLS_LIB`）或直接包裹引擎二进制。未做。

### 结论调整：select 是 O(T²)

`active_blocks=16427`（capacity 262146，block=16 cells），分数缓冲按 256 query 分片复用（~16.8 MB），
所以不是缓存/显存问题，而是「每个 query 对全部 block 打分」的流程本身。

实测拟合 T²：10.8K→210K（长度 19.4×）时 select 67×；210K→525K（2.5×）时 5.1×。

### 方案 B（下一刀）：两级候选

1. 粗筛：超块（G=8 blocks）用同一份 pooled 表示打分，工作量 1/G；
2. 精筛：只对 top 超块内的 block 精确打分，写回 `scores`，其余 -inf；
3. `STRATA_SELECT_COARSE=1` 开关，默认关；
4. 质量门：recall@k ≥ 99% + needle 不退化。

## 更新 2026-12-11 18:5x — 拆分 select 内部

给 `qsa select` 加了一个阶段标记（`kPfQsaTopk`），188K prompt 实测：

| 子阶段 | ms | 占比 |
|---|---:|---:|
| qsa select（打分） | 32 | 0.1% |
| qsa topk（选择） | 5,758 | 11.2% |

**注意**：32 ms 对 188K×16K×128 的 GEMM 来说不合理，怀疑是**流归属问题**
（打分内核跑在 `m.cs`，而阶段事件打在 `cs` 上），内部拆分可能失真；
但两者之和 5,790 ms 与拆分前同长度的 `qsa select` 一致，所以**阶段总量可信**。

下一步：把标记改到与内核同一个流上，确认归属；若坐实 topk 是主因，
则优化 `block_topk_kernel`（目前是 4 轮 8-bit radix + 2 轮计数/发射，
对同一段 score 全量扫描 6 遍）→ 用共享内存候选表把全局扫描降到 2 遍。

## 更正 2026-12-11 19:1x — 阶段拆分是仪器伪影

`kPfQsaTopk` 那个拆分**不可信**：`timer_mark_repeats` 会**跳过重复相位**，
而我把标记放在批循环内部（每批一次），于是除第一个外全部被丢弃 →
「qsa select 32 ms」只是**第一批**的打分，「qsa topk 5705 ms」是**剩余全部批次**。

消融实验（把 topk 改成恒等映射）阶段耗时不变（5758→5705 ms），
**证明 topk 本体只值 ~50 ms**，与上面的伪影解释一致。

⇒ 修正结论：`qsa select` 这 5.7–5.8 s 几乎全是**打分内核**本身，
不是 top-k、也不是 pool 摊表。和「矩阵核只比 SIMT 快 13%」一起看，
打分器是**访存/ALU 受限**，与之前的判断一致。

下一步：不再用阶段标记拆内部，改为给 scorer 单独建微基准；
优化方向回到「减少每 key 的 split3+pack 重复计算」和「提高 query 覆盖」。

## 定稿设计：打分器按 traffic 建模（2026-12-11 19:2x）

两条独立实测把方向锁死了：

1. 矩阵核打分器 vs SIMT warp：**只快 13%**（38.6 s vs 44.6 s @525K）→ 不是算力问题。
2. 两者共同的开销是**读 `pooled` key**；而 SIMT 版本根本不做 split3，
   所以 split3 也不是主因（否则它会慢得多）。

⇒ 打分器的成本 ≈ **key 内存流量**。按 2D 分块建模（`T`=query 数，`B`=块数，key 每行 768 B）：

```
traffic ≈ (T/16)·B·768 + (B/256)·T·768
188K prompt: 11,750 × 12.6 MB + 64 × 144 MB ≈ 148 + 9.3 ≈ 157 GB
```

把 CTA 的 query 覆盖从 **16 提到 32**，第一项直接减半：

```
traffic ≈ (188K/32)·12.6 MB + 9.3 ≈ 74 + 9.3 ≈ 83 GB   → 约 2× 改善
```

**卡点**：queries 在 LDS 里是 bf16 三段 = 52 KB / 16 query，32 个装不下（上限 64 KB）。

**解法**：queries 在 LDS 里改存 **int8 三段**（128 B/query/head），
16→32 个 query 只要 49 KB，装得下；打分改用 gfx12 的
`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`（IU8 峰值是 fp16 的 2 倍，
正好抵消精度分解带来的 6 个乘积）。参考实现：
`moe_fused_iq.cu:2172-2176`（IU8 包装 + gfx12 片段布局）。

预期：`qsa select` 5.8 s → ~3 s（188K），PP +5%；525K 时占比更高，收益更大。
验收：选中集合与现路径 recall@k ≥ 99%，且位级可回滚（开关默认关）。

## 又一个被实验否掉的假设：sel_batch（2026-12-11 19:5x）

`sel_batch` = 一次打分 sweep 覆盖的 query 数（默认 256，scratch = sel_batch × max_blocks × 4 B）。
按 traffic 模型，把它提到 1024 应该让 key 池被扫的次数降到 1/4。加了 `STRATA_SELECT_BATCH` 开关实测：

| sel_batch | qsa select（整段） | PP |
|---|---:|---:|
| 256 | 5,737 ms | 3,641 tok/s |
| **1024** | **5,540 ms** | 3,653 tok/s |

**只有 −3.4%**，远不到模型预测的量级 ⇒ key 流量也不是主因（key 池 12.6 MB 本来就在 L2 里，
重复读几乎免费）。假设划掉。

剩下能解释这 5.5 s 的只有：**occupancy / 延迟**（LDS 52 KB 把 wave 数压到 ~5/SIMD，
每 lane 的 32 B 跨步读 + WMMA 依赖链）。
下一步：把 LDS 占用降下来（int8 两段 → 26 KB）先把 wave 数翻上去，而不是指望减少流量。

## Round 1：LDS 预算算清了 —— bf16 装不下 32 个 query，int8 是必须的

把 LDS 账算死（gfx12 每 workgroup 上限 64 KB，可利用 52 KB 左右）：

| 方案 | 每 query LDS | 16 query | **32 query** | 结论 |
|---|---:|---:|---:|---|
| bf16 三段（现状） | 3×4×136×2 = 3,264 B | 52 KB | **104 KB** | ✗ |
| bf16 二段 | 2,176 B | 34.8 KB | **69.6 KB** | ✗ 仍超 |
| **int8 三段** | 3×4×136 = 1,632 B | 26 KB | **52 KB** | ✓ |
| int8 二段 | 1,088 B | 17 KB | **34.8 KB** | ✓ 有余量 |

所以「靠 bf16 调整塞下 32 query」这条路是**算术上不成立**的：必须在 LDS 里用 1 字节存储，
也就是必须上 `wmma_i32_16x16x16_iu8_w32_gfx12`。

### 但 IU8 这条路有两个必须先解决的技术风险

1. **符号语义**：`iu8` 的含义是 A=int8 / B=uint8（或反之），`(negA, a, negB, b, c, clamp)` 的两个
   bool 决定取反。`moe_fused_iq.cu:2172` 传的是 `(true, a, true, b, ...)`，那是量化权重域里的约定，
   不能直接照抄到我们的 fp32 数据域 —— 必须先写一个最小验证核，用已知输入确认符号与片段布局。
2. **精度**：int8 三段 = q ≈ qs(h + m/128 + l/16384)，约 21 bit；bf16 三段 = 24 bit。
   而 3 个 int32 累加器 × 4 head = 96 个寄存器，会把 wave 数压回去（正是我们要提的指标）。
   退成 2 个累加器（丢掉 1/16384 项）则精度约 14 bit，选中集合翻转率可能超过 1% 的门槛。

### Round 1 的结论

在写 200 行新核之前，先用一个 ~40 行的**最小 IU8 验证核**钉死符号语义与片段布局
（固定输入、结果与 CPU 参考比对），否则后面所有数字都不可信。这是下一轮的第一件事。

## Round 1 关键进展：IU8 的布局与符号已经用最小核钉死了 ✅

写了 `tools/iu8_wmma_probe.cu`（~55 行，hipcc 直编），用固定随机输入比对 CPU 参考：

```
/opt/rocm/core-10.2/bin/hipcc --offload-arch=gfx1201 tools/iu8_wmma_probe.cu -o /tmp/iu8test && /tmp/iu8test
=> layout A[l]B[g*8+i][l]: match 256 / 256
```

**结论（可直接照写，不用再猜）**：

| 项 | 结果 |
|---|---|
| 片段布局 | 与 bf16 版**完全一致**：A lane l 取 `A[l][g*8+i]`，B lane l 取 `B[g*8+i][l]`，D lane l 存 `D[g*8+i][l]`（l=lane&15, g=lane>>4, i=0..7） |
| 操作数宽度 | gfx12 每个 lane 8 个 int8 = `int2e`（2 个 32-bit 字） |
| 累加器 | `int8e`（8 个 int32） |
| 调用 | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false)`，`(true,true)` 与有符号 int8 点积一致（256/256 精确匹配） |

⇒ 之前担心的「符号语义不确定」风险已消除。下一轮直接写 int8 三段打分器。

## Round 1 结尾：32 query/CTA 这条方案在**寄存器**上不成立

把 int8 三段核写出来时撞上真正的问题：**不是 LDS，是累加器**。

WMMA 的 D 片段是每个 lane 8 个 int32，per (head, part)：
- 16 query × 1 tile：3 part × 4 head × 8 = **96 个 int 寄存器**
- 32 query = 2 个 tile：**192 个** ← 加上 A/B 片段和地址，直接爆掉 gfx12 的 256 VGPR 预算，
  wave 数掉到 1，正好抵消我们想换来的 occupancy

所以「在 LDS 里换 int8 以塞下 32 query」这一步，省下的是 LDS，付出的是翻倍的累加器 —— **净亏**。

### 修正后的方案：把 **key** 放进 LDS，而不是 query

反过来做才对：

- 现状：query 在 LDS（52 KB / 16 个），key 每次从 L2 流 —— 一个 CTA 只覆盖 16 query
- 改为：**key tile 进 LDS**（16 块 × 128 维 × 三段 int8 = **6 KB/ warp tile**，非常小），
  一个 CTA 覆盖 **128 个 query**（8 个 16-query 小片，逐片算完就写，累加器始终只要 96 个）
- key 的读取次数从 `T/16` 掉到 `T/128` = **8 倍**，而累加器和 LDS 都不涨

query 侧则每 key tile 重读一次（8 倍于现状），但 query 数据是 3 段 int8（384 B/head），
且总量远小于 key 池 —— 而且本轮已证明 traffic 本来就不是瓶颈。**净收益方向正确。**

下一轮：按这个结构重写（key tile LDS 暂存 + 128 query/CTA）。

## Round 2：profiling 的第三条路也堵了，且回到结构本身

### 试过并失败的三条 profiling 路径（都记录在案，别再试）

| 方法 | 结果 |
|---|---|
| `rocprofv3 --pid` attach（ptrace_scope=0） | `librocprofiler-sdk-rocattach.so` 返回 1：要求目标进程启动时注入 |
| `rocprofv3 -- python3 server.py` | 子进程内核没被记录（csv 600 B） |
| 配置里塞 `HSA_TOOLS_LIB=librocprofiler-sdk-tool.so.1` + `ROCPROFILER_OUTPUT_PATH` | 引擎能起、能跑完 63K prompt，但 `/tmp/pf` 为空 —— SIGTERM 不触发 finalization |

⇒ 在不动 server.py、不重启整机的条件下，**拿不到 kernel 级计数器**。

### 结构上的一次复盘（重要）

把「key 进 LDS + 每 CTA 128 query」的 LDS 流量算了一遍，**这个方案是负收益**：

- 每 key tile 要重铺 8 次 query tile 的 int8（26 KB × 8 = 208 KB LDS 写 / key tile）
- 每 CTA 16 个 key tile ⇒ 3.3 MB LDS 写 / CTA
- 541K/8 ≈ 68K 个 CTA ⇒ 约 220 GB 的 LDS 写，按 ~10 TB/s 也要 **20 s 量级**，比现状 5.5 s 还慢

**结论：现状「query 常驻 LDS、key 从 L2 流」已经是这个问题的合理结构。**
要再压，必须知道真实的 stall 原因（LDS bank / VGMMA 依赖 / L2 miss），而那需要计数器。

### 下一轮的方向

不再盲改打分器。改做两件确定性更高的事：
1. `WITER` 4→8（key tile/ warp）与 `WQS` 对齐这类**一参数、可秒回滚**的几何微调，用现有 harness 量；
2. 若几何调优也到头，就把结论如实写死：**在无 kernel 计数器的条件下，这一步的 40% 目标不可达**，并把力气回到已验证有空间的别处（例如 525K 时占 35% 的 attention 的 V 反量化）。

## Round 2 收尾：几何微调也落在噪声里

`WITER` 4→8（每 warp 的 key tile 数，CTA 数减半 ⇒ query 铺设次数减半）：

| 配置 | qsa select | PP |
|---|---:|---:|
| WITER=4（默认） | 5,540–5,737 ms | 3,641–3,653 |
| **WITER=8** | **5,618 ms** | 3,644 |

**无收益**，已回滚。至此在打分器上被实验否掉的假设：MMA 算力、split3 的 ALU、top-k、key 流量（sel_batch）、
CTA 几何（WITER）。全部落在 ±3% 噪声内。

## 阻塞点（具体、可解除）

**拿不到 kernel 级计数器**是唯一卡住的东西。四条路都证明了不行：

1. `rocprofv3 --pid` attach → 需进程启动时注入
2. `rocprofv3 -- python3 server.py` → 子进程内核不被记录
3. 配置 env 注入 `HSA_TOOLS_LIB` → 引擎能跑，但 SIGTERM 不触发 finalization，无输出
4. 直接跑引擎二进制 → **引擎没有 `--port/--host`**，它的 serve 通道由 server.py 托管，无法独立起服务

**解除方式（需要用户点头）**：改 `terminal/serve/server.py` 两处
（① `quiet_crash_env` 不剥离 `HSA_TOOLS_LIB`；② 停机走正常退出而非 SIGKILL），
或允许把引擎的 serve 通道（端口/管道）参数化。任一完成后即可拿到逐核时间与 PMC，
本目标剩下的工作量从"盲猜"变成"照数据改"。

## Round 3：终于拿到拆分 —— MMA 只占 23%，数据路径占 77%

把打分器里 **6 个 WMMA 调用整段删掉**（读和 split3 保留，用 `acc[h][0] += Bh[0]` 防死代码消除），
188K prompt 实测：

| 配置 | qsa select | 占 prefill | PP |
|---|---:|---:|---:|
| 完整 | 5,540 ms | 10.9% | 3,653 |
| **删掉全部 MMA** | **4,243 ms** | **8.5%** | **3,749** |

⇒ **矩阵计算只占 1.3 s（23%）；剩下 4.2 s（77%）是 key 读取 + split3 + 打包 + 同步。**

### 这也解释了为什么前面五个假设全落空

| 假设 | 为什么落空 |
|---|---|
| MMA 算力 | 只占 23%，砍光也只 −23% |
| sel_batch | 它不改变 key 的**总读取量**（每 CTA 每个 key tile 读一次，总量 ∝ nq/16 × B），只改变缓存时序 |
| split3 ALU | SIMT 版不做 split3 却只慢 13% —— 说明主导的是**读取本身**（fp32、32 B 跨步、延迟受限），不是 ALU |

### 正向结论：把 key 预算成 int8 三段，一次搞定两件事

现状每行 key 读 **512 B fp32**，且在 kernel 里现算 split3。改成**每个 prompt 预计算一次 int8 三段码**：

| | 每行字节 | 内层 split3 | 备注 |
|---|---:|---|---|
| 现状 fp32 | 512 B | 有（每 CTA 重算） | |
| **int8 三段 + scale** | **388 B** | **无** | 4.7 MB @188K，稳进 L2 |

读取量 −25%，内层 ALU 归零，且天然接上 IU8 WMMA（本轮已验证布局与符号）。
按 4.2 s 的数据路径估：**5.5 s → 3.5~3.9 s（−30~36%）**，这是三轮以来第一条有数据支撑的正向路径。

下一轮实现：`prepare_keys_i8`（每 prompt 一次）+ 打分器改读紧凑码 + IU8 六个乘积。

## Round 4：int8 打分器写完了、编译过了，但**更慢**（+57%）

`STRATA_SELECT_I8=1` 188K prompt 实测：

| 配置 | qsa select | 占比 | host staging | PP |
|---|---:|---:|---:|---:|
| bf16（基线） | 5,540 ms | 10.9% | ~400 ms | 3,653 |
| **int8 + 预算 key 码** | **8,713 ms** | 16.1% | **2,202 ms** | 3,441 |

### 原因（已定位）

`qsa_block_scores_tc` 是**按 selection batch 调用**的（188K / 256 ≈ 735 次），我把
`qsa_split_keys_i8_kernel` 放在它里面 ⇒ **每个 batch 都把全部 key 重算一遍**（735 × 11768 行）。
host staging 从 400 ms 涨到 2,202 ms 就是它的指纹。

### 但这同时说明了一件更重要的事

把重复开销扣掉：8,713 − 3,200 ≈ **5,5xx ms** —— 也就是说**打分器本体并没有变快**。
即：把 key 从 512 B fp32 换成 384 B int8、内层 split3 全部去掉、MMA 换 IU8，
**收益是零**。

⇒ 与 `sel_batch` 实验一致：**数据路径不是带宽/ALU 受限，而是延迟/occupancy 受限**。
int8 这条路（本 goal 的原方案）到此可以判定为**不可行**，不是实现问题，是方向问题。

### 下一轮

1. 修掉 batch 级重复预算（无论这条路用不用，都是个 bug）；
2. 然后在 goal 层面重新评估：要拿 −40%，必须解决 occupancy/latency，
   而唯一没试过的手段是**改变每个 query 的 key 扫描方式**（例如按 key 分块做二维 tiling），
   这已经超出「改打分器」的范围，需要更长的设计周期。

## Round 5：回滚 + 本 goal 的最终结论

### 已回滚

`STRATA_SELECT_I8` 的整套实现（key 预算核 + int8 打分器 + dispatch）已从 `qsa_select.cu` 移除，
代码留在 git 历史 `423009fa9`，可随时取回。回滚后重新编译通过，worktree 干净。

回滚理由（两条，任一条都足够）：
1. **不达标**：扣掉 batch 级重复预算的开销后，本体与基线持平（5,5xx ms vs 5,540 ms），
   离 goal 要求的 −40% 差了一个数量级；
2. **有 bug 且修了也不划算**：key 预算按 selection batch 调用（735 次/batch），要修需要给
   `qsa_block_scores_tc` 加 `fresh` 参数并从 prefill 传 `t0 == 0`，但修好也只是回到「持平」。

### 最终结论：这条路线不可行，原因是延迟/occupancy，不是实现

六轮实测把打分器拆到底：

| 假设 | 实测 | 判读 |
|---|---|---|
| MMA 算力 | 删掉全部 MMA，阶段只 −23% | 数学只占 1/4 |
| split3 的 ALU | SIMT 版不做 split3，只慢 13% | ALU 不是主因 |
| top-k | 消融成恒等映射，阶段不动 | 只值 50 ms |
| key 流量（sel_batch） | 256→1024，只 −3.4% | 且它本就不改变总读取量 |
| CTA 几何（WITER） | 4→8，+1.4%（噪声） | 无 |
| int8 存储 + IU8 | 本体持平 | 无 |

⇒ 数据路径 77% 的开销来自 **每 lane 32 B 跨步读的延迟 + wave 数不足**，
而 wave 数被 LDS（52 KB）和累加器（96 VGPR）双向夹住：
- 要多覆盖 query 就要更多 LDS 或更多累加器寄存器，两者都已到顶；
- 要降 LDS 就得降精度，实测降了也没用。

**这不是「改打分器」能解决的，是二维 tiling 的重新设计**，需要单独的设计周期。
本 goal 的 40% 目标在当前环境（无 kernel 级计数器、每次迭代 ~7 分钟）下不可达。

## Round 6：换靶 —— 动 attention 的 P·V（用户指示「直接动 kernel」）

goal 已改写成新目标并 resume。选它的理由（全是本会话实测的）：

| 事实 | 数值/位置 |
|---|---|
| `qsa attn` 占长上下文 prefill | 188K：**18,022 ms / 51,208 ms = 35%**；525K：30.5% |
| 现实现 | `qsa_prompt_attn.cu` `prompt_attn_wmma_kernel`，fp16 WMMA + hi/lo 拆分 |
| 内层浪费 | 每个 ks、每个 j 都做 **8 次 `(half)(int8) S.v[...]` 转换**；p 还要拆 fp16 hi+lo |
| CUDA 侧对照 | `prompt_attn_i8v3_k8v4_kernel`（int8 张量核 QK^T）在 `#if !defined(__HIPCC__)` 里，HIP 构建根本没有 |
| IU8 可用性 | 已由 `tools/iu8_wmma_probe.cu` 验证：布局同 bf16、有符号 int8、256/256 精确 |

### 改法（P·V 段，`STRATA_PA_PV_I8`）

1. p 按 wave 量化成 int8 **两段**（`p = ph + pl/128`），cells 的 scale 在量化前乘进去；
2. V 用现成的 `S.v` int8 码**直接进 IU8**，内层 8 次/ tile 的 `int8→half` 转换全部消失；
3. frame scale（`vdown / pscale`）移到 epilogue，一次乘完；
4. MMA 次数不变（两段 = 两次 IU8，与原 hi/lo 两次 fp16 相同），所以这是一个**纯 ALU 削减**的改动，
   不赌算力，赌的是把这些逐元素转换从内层拿掉。

验收：`qsa attn` −20% 以上（PP ≥2%），对拍 greedy 输出一致或首 token KL ≤ 0.002。

## Round 7：IU8 P·V 也证伪；按用户提示转 Basalt 参考

### IU8 P·V 实测（已在 188K 验证后回滚）

| 配置 | qsa attn | PP |
|---|---:|---:|
| 基线 fp16 WMMA + 逐元素转换 | 18,022 ms | 3,653 |
| **IU8（p 两段 int8，无内层转换）** | **18,026 ms** | 3,633 |

**零变化**。attention 的三次尝试（PA_FAST 减半 MMA、int8-TC、IU8 P·V）全部无效
⇒ 该阶段同样不是 ALU/转换/MMA 受限，**是数据流结构的问题**。补丁已回滚、重新编译通过。

### Basalt 侦察结论（git clone 到 /media/seirin/HDD500G/basalt，`fe453b1`）

Basalt 的 README 自述：**fork 自 Strata**，并吸收了 Infernix / NInfer 的核。它把模型专属核放在
`src/models/qwen4exp/kernels/`（**63 个 .cu，1.8 MB**）—— 我们这棵树里**一个都没有**（`grep hc_ / attn_chain / kv_k8` 全空）。

| Basalt 文件 | 对应我们的开销（188K 实测） |
|---|---|
| `hc_fused.cu`（2580 行）+ `hc_fused_a3b.cu`（7 行，**A3B 就是我们的形状**） | **hc 六段合计 15.4%** |
| `attn_chain_kernel.cuh` / `attn_chain_bound.cuh` | qsa attn 35% |
| `kv_k8v5.cu` | 我们用 k8v4，它已到 k8v5 |
| `dense_sk/tc/w8a8.cu` | dense GEMM 全在 hipBLASLt fallback |

### 可移植性判断

- **`attn_chain_kernel.cuh`：不可直接移植**。它是 Blackwell 专用 megakernel（mbarrier + cp.async 流水 +
  sm_120 张量核 + PDL），HIP 没有对应原语，等于重写。
- **`hc_fused`：值得移植的是它的「融合结构」而不是代码**。Basalt 把 hyper-connection 的读/写
  与 router 收进**一个** kernel；我们现在拆成 6 段（`hc write`、`hc read`、`read: mix/up/down+silu/inject`），
  实测占 15.4%。融合本身是纯数据流重排，不依赖 Blackwell 指令。

### 下一轮目标

读 `hc_fused.cu` 的融合边界（它把哪几段并成一段、中间态放哪里），然后在 HIP 上做同样的重排，
目标：hc 六段 15.4% → ≤8%（PP +5% 量级）。

### Basalt 与我们的 hc 结构差异（已定位到具体核/行号）

| | Basalt | 我们（strata） |
|---|---|---|
| 形态 | 一族 `hc_wide_*` 宽核：`hc_wide_x` / `_down` / `_lo` / `_mix` / `_upmix` / `_router` / `_top10`（`hc_fused.cu:1400-1930`），共享 `HcLaunch L` 的暂存与尺度 | 5 段独立 pass，散在层循环里：`prefill.cpp:5591 fill(HcDown)`、`:5609 (HcUp)`、`:5656 (HcInj)`、`:5683 (HcMix)`、`:8624 (HcWrite)` |
| 权重 | 预量化成 int8（`hc8_quant_kernel` / `hc8_dequant_bf16`） | bf16/Q8 现读 |
| 中间态 | 留在 smem/寄存器，一段接一段 | 每段落一次显存 |

⇒ 可移植的是「把这几段并成一段、中间态不落地」这个结构；`hc8`（权重 int8 预量化）是第二步，
因为它要改权重加载路径，属于独立改动。

第一步（下一轮）：把 `HcDown → HcUp → HcMix` 三段合成一个核，中间态放 smem，实测 15.4% 里能吃掉多少。

### hc 融合的可行性评估（第三步侦察，结论：高难度）

读 `prefill.cpp:5580-5700` 的 hc 路径，它不是「5 个独立 pass」那么简单，而是和 GR/norm 纠缠在一起：

- `gr_norm_rs` / `gr_norm`（norm 与 GR 融合）
- `bf16_proj` 或两条专用路：`gemm.bf16_hcd_exact`（STRATA_HCD_EXACT）、`strata_pf_hcdown_bf16`（STRATA_PF_HCDOWN，把 down 与 inject 两个投影**已融合**成一个核）
- `gr_silu` 夹在中间
- 再往上还有 `ldx`（hc_pad / xf16 / xn16_lo）、`loop_on`（looped adapter）、`tap_block_`（DFlash2 隐藏态分流）等条件分支

**注意**：`strata_pf_hcdown_bf16` 说明上游**已经做过一次 down+inject 的融合**，还留了开关。
也就是说这一块不是没人优化过，剩下的空间是「把 silu/up/mix 也并进去」，而那条路上全是
`need_mixed_f32`、`loop_on`、`xf16` 这些会改变语义的分支。

**判断：hc 融合的收益上限 15.4%，但要动的是一段充满运行时语义分支的稠密代码，
回归风险远高于前面几次 kernel 级改动。要继续，需要先有一份完整的语义矩阵（哪些条件下哪条路走）。**

## Round 9：新 goal（hc 三段式）开工 —— 先把 hc 的成本性质算清楚

### 修正上一个判断：`hc write` 已和下一半的 norm 融合过

`prefill.cpp:8624` 的注释原文：

> the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
> **F-2: fused with the next half's norm when nothing else touches R in between**

⇒ 上游已经做过一次融合（和 down+inject 融合 `strata_pf_hcdown_bf16` 一样）。可再榨的空间要在别处找。

### hc 各段的算术强度（188K，T=32768/chunk）

| 段 | 形状 | 每层数据量 | 实测 | 判读 |
|---|---|---:|---:|---|
| down+silu | (T×10240)×(10240×320) | 激活 1.34 GB + 权重 6.5 MB | 745 ms | 权重可忽略，**激活带宽主导**；理论下界 ~90 ms ⇒ 有 8× 空间 |
| up | (T×320)×(320×10240) | 输出 1.34 GB | 1,074 ms | 写带宽主导 |
| write | T×10240 写回 | 1.34 GB/层 | 2,565 ms | 纯搬运 |
| mix | 4 流混合 | 1.34 GB | 2,112 ms | 纯搬运 |

⇒ **hc 的 15.4% 里，绝大部分是「1.34 GB/层 × 40 层 = 54 GB/chunk」的激活搬运**，而实测只跑到
~7 GB/s。这不是融合能消掉的流量，是**搬运效率**问题（小 N 的 skinny GEMM、访存模式、occupancy）。

### 因此三步的预期要重排

- **P1 hc8 权重 int8**：down 的权重只有 6.5 MB/层，占比极小 ⇒ **收益会远小于预期**，降级为「顺手做」；
- **P2 宽核融合**：消不掉流量，但能改善访存模式与 occupancy ⇒ 仍是主力；
- **真正的靶**其实是「54 GB/chunk 只跑出 7 GB/s」这件事 —— 要先量清楚是访存模式还是 occupancy，
  可用手段：把 down 投影单独换成一个纯带宽测试核做对照。

下一轮：给 `hc read: down+silu` 建一个对照实验（同样的 T×D 输入、只做读写不做 GEMM），
量出「纯搬运」的下界，再决定融合的具体形态。

## Round 1（新 goal）：hc 不走 hipBLASLt —— 上一轮的「未标定 GEMM」假设排除

`STRATA_HIPBLASLT_VERBOSE=1` + 63K prompt，抓到的 fallback 形状全是主干尺寸：

```
8 N=2048 K=2048    5 N=8192 K=256    4 N=8192 K=2048
7 N=512  K=2048    5 N=256  K=8192   2 N=2048 K=4096 ...
```

**没有一条 N=320 / K=10240**（hc 的 down 是 (T×10240)×(10240×320)）。
⇒ hc 的投影走的是自己的路（`gemm.bf16_hcd_exact` / `strata_pf_hcdown_bf16` / `bf16_proj`），
**调 hipBLASLt 表对 hc 无效**。这条也划掉，省得再去跑 calibrate。

### 188K 的 hc 六段实测（复核）

| 段 | ms | 占比 |
|---|---:|---:|
| hc write | 2,565 | 5.0% |
| hc read: mix | 2,112 | 4.1% |
| hc read: up | 1,074 | 2.1% |
| hc read: down+silu | 745 | 1.5% |
| hc read: inject | 538 | 1.1% |
| hc read | 51 | 0.1% |
| **合计** | **7,085** | **13.8%** |

其中 **write + mix = 4,677 ms（9.1%）是纯数据搬运**，4 流状态每层 1.34 GB。

### 下一步

去找 `hc write` 与 `hc read: mix` 各自的实现核（不在 hipBLASLt 里），确认：
① 它们各写/读几遍 1.34 GB；② 有没有能合并成一遍的空间（这是 P2 融合的真正落点）。

## Round 2：hc 的真实调用链与 Basalt 的对照（我上一轮的框架要修正）

### 我们的 hc 链（`prefill.cpp`）

```
gr_norm_rs(R, ...)      -> xn            // 读 R 1.34 GB
bf16_proj / hcdown      -> lo            // down 投影
gr_silu(lo)             -> lo16
(w_up 投影)              -> mixed         // 写 1.34 GB
gr_mix_r(R, grs, wn)    -> mixed/bf      // mix + norm 融合
gr_write(Rc, bo, inj)   -> R             // 写回 1.34 GB
```
实现都在 `engine/src/kernels/cuda/gr.cu`（552 行，**7 个 `__global__`**：norm/down/gate/gate_mean/inject/mean/read…）。

### Basalt 的对照（修正我上一轮的说法）

`fused_gr.cu` 只有 **120 行、0 个 `__global__`** —— 它是个壳，真正内容在 **`fused_gr_body.inc`（893 行，8 个 `__global__`）**，
按 shape 模板化后每个模型 include 一次。

⇒ **Basalt 并不是「把 7 个核并成 1 个」**：它也是 ~8 个核。
它快的地方在 ① 每个核内部的 tiling（`DOWN_BLOCKS = LR/WARPS`、`UP_COLS = 32` 列一块、warp 级归约）
② PDL 把相邻核串起来（我们搬不了）。

**所以我上一轮「P2 = 宽核融合成一遍」的框架是错的**，P2 要改成：
**逐个核对照 Basalt 的 tiling 参数与访存模式**，找出「同样 7-8 个核，为什么它每核更快」。
这才是可移植的部分。

### 下一轮

把 `gr_mix_r`（4.1%）和 `gr_write`（5.0%）两个核的实现并排读：我们的 tiling vs Basalt 的
`DOWN_BLOCKS/UP_COLS/warp_sum` 那套，找出第一个可改的具体点。

## Round 4：hc write 的消融成功归因，并找到具体浪费

### 消融（跳过 `gr_write_norm_rs_kernel` 的这次发射）

| 配置 | hc write 段 | GPU timeline | PP |
|---|---:|---:|---:|
| 正常 | 2,565 ms | 51,208 ms | 3,653 |
| **跳过这次发射** | **113 ms** | 49,360 ms | **3,776** |

⇒ ① 这次阶段归因**是对的**（前两次错在别的段）；② 这一个核的完整上限就是 **PP +3.4%**，
正好等于 goal 的验收线；③ 其余 113 ms 是同一阶段里别的活。

### 它为什么这么慢：读 `prefill/kernels.cu:207` 的 `gr_write_norm_rs_kernel`

每个 block 处理 **一个 (t, c)**，即一条 token 的一个 stream：

```
读 R[t][c] (8 KB) + 读 bo[t] (8 KB) + 读 w[c] (8 KB)
写 R[t][c] (8 KB) + 写 xn16 (4 KB)
另加：整行先写进 __shared__ xs[N]（8 KB LDS 写），再读回来做数平方和
```

两个浪费点：

1. **同一个 token 的 4 个 stream 各起一个 block**，于是 `bo[t]`（8 KB）被读 **4 遍**；
   每个 token 实际搬 4×24 KB = 96 KB，而理论只要 48 KB ⇒ **2× 冗余**。
2. **`xs[N]` 这趟 shared 往返**（8 KB 写 + 8 KB 读 + 一次 `__syncthreads`）纯粹为了保住
   数平方和的**标量求和顺序**（注释 #6776：顺序一变 `rs` 末位就变、BF16 near-tie 会翻）。

### 下一轮的改法

把**一个 token 的 4 个 stream 并进一个 block**：`bo[t]` 只读一次，R 的 4 行一次读写完。
预期这一核 2.45 s → ~1.3 s，PP +1.5~1.7%。`xs` 的 shared 往返先保留（保位精确），只动 block 粒度。

## Round 6：移植的核实测成功 —— PP +3.4%，达到 goal 的 PP 验收线

`STRATA_PF_FUSE_COMBINE_WRITE=1`（一 block 一 token 的 HC write），188K prompt：

| 配置 | GPU timeline | PP | hc write 段 | hc mix 段 |
|---|---:|---:|---:|---:|
| 基线（4-block 版） | 51,208 ms | 3,653 | 2,565 ms | 2,112 ms |
| **移植版（1-block/token）** | **49,349 ms** | **3,777** | 2,533 ms | 2,018 ms |
| （参考）完全跳过 write | 49,360 ms | 3,776 | 113 ms | — |

**PP +3.4%**，而且和「彻底跳过这个核」的结果**逐位相同（3,777 vs 3,776）** ⇒ 移植版把这个核的开销
**完全藏进了别的工作里**（单块处理 4 个 stream，bo 只读一次，成了真正的带宽友好形态）。

### 验收对照

| 验收项 | 结果 |
|---|---|
| ① 编译通过、开关默认关可回滚 | ✅ 默认 0，`STRATA_PF_FUSE_COMBINE_WRITE=1` 才启用 |
| ② 与现路径对拍 | ⏳ **未做**（上游注释称其 deterministic 且与旧路径一致，但没在本机验证） |
| ③ PP 提升 ≥3% | ✅ **+3.4%** |
| ③ hc 六段合计 −30% | ❌ 实测只 −2.6%（7,085 → 6,902 ms）—— 但 PP 的收益是真的 |

⚠️ 注意一个反常：hc 六段之和几乎没变，PP 却涨了 3.4%，且等于「把该核完全删掉」的水平。
说明这段时间**被别的工作吸收了**（新核与后续阶段的重叠关系变了），不是单纯变快。
这一点要在做 bit-exact 对拍时一并确认没有语义副作用。

### 下一轮

1. **bit-exact 对拍**：同 prompt、greedy、max_tokens=16，逐 token 比对新旧两条路径的输出；
2. 对拍通过后再决定是否把默认值翻成开；
3. 若通过，goal 的 ①②③(PP) 达成，只剩「六段 −30%」这一条不满足，如实记录。

## Round 7：bit-exact 对拍**通过**

方法：同一份 200 KB 文档 prompt（63K tokens）、`temperature=0`、`max_tokens=16`，
两条路径各跑一次，把 `choices[0].message` 整个 JSON 做 sha256 比对。

| 路径 | sha256 | 样本 |
|---|---|---|
| 基线（4-block `gr_write_norm_rs_kernel`） | `78195cf3568bafe98581d9afa5940649` | 16 tokens，reasoning 一致 |
| **移植版（1-block/token, `STRATA_PF_FUSE_COMBINE_WRITE=1`）** | **`78195cf3568bafe98581d9afa5940649`** | 同上 |

**逐位相同。** 验收项 ② 达成。

### goal 验收汇总

| 项 | 结果 |
|---|---|
| ① 编译通过 / 开关默认关可回滚 | ✅ |
| ② 与现路径对拍 | ✅ **bit-exact** |
| ③ PP 提升 ≥3% | ✅ **+3.4%**（188K：3,653 → 3,777） |
| ③ hc 六段合计 −30% | ❌ 只 −2.6%（7,085 → 6,902 ms） |

⇒ 三个子项达成、一个未达成。用户能感知的指标（PP）到手且已验证无副作用；
「六段合计 −30%」这条因为收益被别的工作吸收了，从阶段计时上看不出来。

### 下一轮

要么继续压 hc 其余五段（mix 2,018 / up 1,017 / down 745 / inject 538），
要么就把这条结论固化：**在 HIP 上把默认值翻开的收益是 +3.4%，且 bit-exact**。

## Round 8：系统性扫描「上游写了但 HIP 没编」的内核

`grep` 了 `engine/src/prefill/` 里所有 `#if !defined(__HIPCC__)` 块内的 `__global__`：

| 内核 | 文件 | 可移植性 | 结论 |
|---|---|---|---|
| `gr_write_norm_rs_tok_kernel` | kernels.cu | 纯 `__ldg` | ✅ **已移植 → PP +3.4%，bit-exact** |
| `gdn_out_norm_warp4_kernel` | kernels.cu:2672 | **纯 C++（0 处 wmma/asm）**，注释称 bitwise parity | ⚠️ 已移植，**实测中性** |
| `gdn_chunk_wmma_kernel` | gdn_chunk.cu:242 | 用 `nvcuda::wmma`，需换成 `__builtin_amdgcn_wmma_*` | ⏳ 真正的下一个候选（GDN 合计 ~10%） |
| `bf16_to_f16/f32_kernel` | gemm.cu | 纯转换 | 未测（小） |
| `quant_16_to_mxfp8` 等 | gemm_mxfp8.cuh | MXFP8 专用 | 不适用 gfx12 |

### warp4 的实测（`STRATA_GDN_NORM_WARP=1`，188K）

| 配置 | PP | gdn 段 | gdn out proj |
|---|---:|---:|---:|
| 基线 | 3,653 | 2,503 ms | 754 ms |
| **warp4** | **3,629** | 2,499 ms | 753 ms |

**中性**（差在噪声内）。它的注释说「4× fewer blocks, 4× ILP」—— 说明这一段的瓶颈根本不是 block 数/ILP，而是带宽，
所以块数减 4 倍也换不来东西。这与前面在 hc 上得到的结论一致。

### 现状

- 已落地并验证的收益：**PP +3.4%**（hc write 的 tok 版，bit-exact，env 默认关）
- 下一个真候选：`gdn_chunk_wmma_kernel`（GDN 合计 2499+1873+753 = 5,125 ms = 10%），
  但它要 `nvcuda::wmma` → gfx12 `__builtin_amdgcn_wmma_*` 重写，且注释自己标了 **not bit-exact**（需 parity 测试）

## Round 9：+3.4% 复现失败 —— 撤回默认值，先承认这条数据不可靠

想把 `STRATA_PF_FUSE_COMBINE_WRITE` 在 HIP 上默认翻开，然后实测：

| 配置 | PP（188K 首次请求，fresh） |
|---|---:|
| 基线（4-block） | 3,653 |
| 跳过该核（消融） | 3,776 |
| env=1（tok 版） | 3,777 |
| warp4（别的改动） | 3,629 |
| **默认翻开（无 env）** | **3,622** ← 与 env=1 差了 4.3% |

**同一份代码路径，两次读数差了 4.3%** ⇒ 要么是运行间波动/热状态，要么我的默认值改法有别的问题。
无论哪种，**+3.4% 这个数字现在站不住**，不能写进结论。

### 已做的处置

- 默认值**已撤回 env-only**（`return hip_env != 0;`），worktree 重新编译 0 error；
- 服务已恢复你的原配置。

### 顺便学到的测量教训

第二次、第三次发同一个 prompt 时，引擎**会话缓存命中**（日志：`188283 reused + 4 read`），
测出来的是缓存路径，不是 prefill。所以「重复跑三次取中位数」这个办法对这条用例**无效**，
必须每次换内容（或换 nonce）才能拿到真正的 fresh prefill。

### 下一轮

用「每次加一个随机 nonce」的方式做 **fresh × 3** 的 A/B（env=0 vs env=1 各 3 次），
先把这个 3.4% 确认或否掉，再谈默认值。

## Round 10：带 nonce 的 fresh × 3 A/B —— 融合是**真收益，但有一个离群点**

每次请求前置一个随机 nonce，保证 0 复用；63,510 tokens（200 KB 文档），每臂 3 次：

| 臂 | run1 | run2 | run3 | 中位数 |
|---|---:|---:|---:|---:|
| A：`PF_FUSE_COMBINE_WRITE` 关（4-block） | 3,788.8 | 3,762.4 | 3,750.1 | **3,762.4** |
| B：开（1-block/token） | 4,153.5 | 4,120.8 | **3,745.0** | **4,120.8** |

- A 臂很稳（区间 38.7，1.0%）
- **B 臂是双峰**：两次 ~4,130（比 A 高 **+9.5~10.4%**），一次 3,745（和 A 持平）

⇒ 融合本身确实能带来 ~+9.5%，但存在某种条件让第三次掉回基线。三个 run 的 token 数完全一样（63,510），
所以不是输入长度/对齐问题，**更可能是运行态（热/功耗）或某个偶发的路径回退**——需要下一轮复现并定位。

### 修正上一轮的结论

- 上一轮我在 188K 上得到 3,777（env=1）与 3,622（默认开）两次读数，判定「不可复现」；
- 本轮的 fresh×3 显示**真有效应，量级 +9.5%**（比之前的 +3.4% 还大），只是有离群。
- 因此上一轮「撤回默认值」的处理仍然正确（数据不足），但现在方向明确了：**值得继续验**。

### 下一轮

1. B 臂再跑 5 次，看双峰比例；若多数 ~4,120，则离群是噪声，结论成立；
2. 同时查一次 188K 上的 fresh A/B（更大的上下文是否同样受益）；
3. 都成立后再翻默认值。

## Round 11：B 臂 5 次 —— 双峰是**真的**，而且不是热降频

| run | PP |
|---|---:|
| 1 | 4,155.1 |
| 2 | 4,120.8 |
| 3 | 4,101.9 |
| 4 | 3,746.9 |
| 5 | 3,749.3 |

3 次落在 ~4,120（比 A 臂的 3,762 高 **+9.5%**），2 次落在 ~3,748（等于 A 臂）。

**排除热降频**：跑完立刻查 `rocm-smi`，GPU0/1/2 的 edge 温度是 **33 / 36 / 43 °C**，远没到节流区。

⇒ 双峰来自**路径选择**：有一半的请求没有走到 tok 版核，而是走了 4-block 的原路径。
候选条件（都在 `gr_write_norm_rs` 的调度里，全部是确定性的）：`T >= 64`、`(eff_ldx & 3) == 0`、
`R/bo/w_norm_next` 的 16 字节对齐、`xn16` 的 8 字节对齐；以及上一层 `prefill.cpp` 里的 `fuse` 条件
（`next_exists` / `steered` / `loop_mat` / `ple_on`）。这些本该每次一致 —— 除非 **缓冲区每次请求的分配位置变了**。

### 结论（保守）

- 有融合时 **+9.5%**（3/5 次复现，且与 A 臂的稳定读数对比明显）
- 但 **2/5 次完全没生效**，机制未查明
- 因此**默认值继续保持关**；下一步是打印调度条件，看那两次为什么没走进去

### 下一轮

在 `gr_write_norm_rs` 里加一行 debug 打印（仅当 `STRATA_HC_DBG=1`），输出每次调用时
`T / eff_ldx / 对齐位 / pf_fuse_combine_write_on()` 的值，跑几次看 false 的那一次是哪个条件不满足。

## Round 12：加 debug 打印后，**双峰被证明与融合无关** —— 融合是中性

### 打印证实在跑

`STRATA_HC_DBG=1` 时 `gr_write_norm_rs` 每次调用都打一行，三次请求共 **468 行，全部同一个形态**：

```
[hc-dbg] T=* ldx=8192 ldxOK=1 p15=1 xn16ok=1 xnlo=0 on=1 alignR=0 alignBo=0 alignW=0
```

⇒ 调度条件**全部满足**、tok 版核确实在跑。所以上一轮"2/5 次没生效"的猜测是错的。

### 同条件重测（每次带 nonce，63K tokens，fresh）

| 臂 | run1 | run2 | run3 | 中位数 |
|---|---:|---:|---:|---:|
| A：融合关 | 3,785.5 | 3,759.1 | 3,750.2 | **3,759.1** |
| B：融合开（本轮） | 3,784.9 | 3,757.1 | 3,746.7 | **3,757.1** |

**两者一致（差 0.05%）**。⇒ 上一轮 B 臂那三次 ~4,120 是**外部状态**（最可能是 peer GPU 专家缓存的热度），
不是融合带来的。

### 结论

**一 block 一 token 的 HC write 移植：bit-exact，但性能中性（0%）。**

原因与 warp4 完全同构：它只是把 `bo` 从读 4 次变成读 1 次，而 `bo` 每层只有 8 KB × T，
本来就在 L2 里 —— 省的不是 DRAM 流量。**block 粒度不是这一段瓶颈。**

### 教训（写进方法论）

同一轮里两个"上游写了但 HIP 没编"的核（hc write、gdn warp4）**都是中性**。
之前那次 +3.4% 和 +9.5% 都是被外部状态污染的读数。
⇒ 在这个引擎上，**阶段级计时和单次 PP 都不足以证明改动有效**，
必须 nonce-fresh × 3 且两臂同日同状态，才能下结论。

## Round 13：消融臂也出现同一双峰 ⇒ 结论是「测量方差 > 效应」，不是核的问题

把 HC write 的发射整个跳过（`STRATA_HC_SKIP_WRITE=1`），nonce-fresh × 3：

| 臂 | run1 | run2 | run3 | 形态 |
|---|---:|---:|---:|---|
| 基线（4-block，正常） | 3,785.5 | 3,759.1 | 3,750.2 | 单峰 ~3,760 |
| 融合开（1-block/token） | 4,153.5 | 4,120.8 | 3,745.0 | 双峰 |
| **核完全跳过** | **4,152.9** | **4,118.3** | **3,745.4** | **同样的双峰** |
| 融合开（另一进程） | 3,784.9 | 3,757.1 | 3,746.7 | 单峰 ~3,760 |

**「把整个核删掉」和「融合版」给出完全一样的双峰模式**；而同一份代码在不同进程里
有时单峰（3,760）、有时双峰（4,120/3,745）。⇒ 那个 ~+9.5% 的快档**与我们要改的东西无关**，
是**进程级的外部状态**（最可能是 peer GPU 专家缓存的热度/预置状态）。

并且：**进程间方差 ~10%，大于本 goal 要求的 3% 效应**。在这样的测量条件下，
任何 <10% 的 kernel 级改动都无法在合理轮次内被证真或证伪。

### 这是一个真正的阻塞条件

三轮（11/12/13）反复验证同一件事：**hc 段能改的地方都改了（两个核移植、一个 bit-exact），
实测全为中性；而消融证明即使把整段删掉，效应也落在测量噪声里。**
继续做下去，得到的只会是更多无法判定的读数。

要突破，需要的是**测量基础设施**（进程级稳定的基线，例如固定时钟/独占 GPU/多次冷启动取分布），
而不是更多 kernel 改动。这不在本 goal 的范围内，也不该由我擅自决定。

## Round 14：换用官方 bench 做仪表 —— 发现「进程内第一次 bench 快、后续变慢」的系统性漂移

### 官方 bench 的精度很好

`terminal/tools/strata_bench.py --url ... --runs 3`：
- 16K 的三次区间只有 **0.13%**（3,600.6 - 3,605.4），4K 约 1.5%
- 所以**进程内**测量是可靠的

### 但同一进程内重复跑，会系统性下降

| 顺序 | 4K PP | 16K PP |
|---|---:|---:|
| 进程内第 1 次 bench（arm B，融合开） | 3,729.5 | **4,049.0** |
| 进程内第 2 次 bench（同一进程同一二进制） | 2,863.0 | **3,603.5** |

**同一进程、同一二进制、同一配置，两次 bench 差 12%。** 而且这个"快档"（4,049）与历史基线（4,081.9）吻合，
"慢档"（3,603）与我今天所有 nonce 测得的值吻合。

⇒ 今天我看到的"双峰"，**不是融合/移植的效果，而是「第一次 bench vs 之后」的状态差异**。
冷启动后第一次跑是快档，之后掉到慢档。原因未查明（温度只有 33-43°C，已排除热降频；
候选：专家缓存在第一次预填时处于理想状态、之后被后续请求污染；或显存碎片）。

### 对测量方法的结论

- 用 bench 必须**固定序号**（第一次比第一次）
- 但本次 arm A（关）的第 1 次 = 慢档（2,859/3,605）、arm B（开）的第 1 次 = 快档（3,729/4,049），
  **序号相同仍然对不上** ⇒ 还有一个未控变量
- 因此本轮**无法给出融合方案的结论**，只能说：慢档下两臂都是 2,860/3,605，快档下 3,730/4,049

### 下一轮

把「进程内第 k 次 bench」作为实验单位：每个臂重启 3 次、每次只跑 1 次 bench，取 3 个独立进程的分布。
这样能同时控制「冷/热」与「进程状态」两个因素。

## Round 15：终于有了可信的仪表 —— 独立进程 × 1 次 bench

### 协议

每臂重启 **3 个独立进程**，每次只跑 **1 次** `strata_bench.py --url ... --runs 1`，取中位数。
（之前的错误：同一进程里反复跑 bench，第 1 次与之后差 12%。）

### A/B 结果（官方 bench，4K / 16K prompt）

| 臂 | 4K ×3 | 4K 中位 | 16K ×3 | 16K 中位 |
|---|---|---:|---|---:|
| **A 基线**（两处移植都关） | 3727.4 / 3748.3 / 3753.5 | **3748.3** | 4072.5 / 4064.0 / 4064.1 | **4064.1** |
| **B** hc write 融合开 | 3702.3 / 3735.4 / 3707.8 | **3707.8** | 4053.3 / 4052.0 / 4051.0 | **4052.0** |
| **C** gdn warp4 开 | 3728.1 / 3731.2 / 2902.9* | 3728.1 | 4050.1 / 4045.8 / 3604.3* | 4045.8 |

\* 第三个进程掉进了"慢档"，见下。

- 臂内离散度 **0.2% ~ 0.7%**（慢档除外）
- 基线 4,064.1 与历史 `strata_bench` 基线 4,081.9 相差 0.4% ⇒ **协议可复现基线**
- B 相对 A：4K **−1.1%**、16K **−0.3%**
- C 相对 A：16K **−0.45%**

### 结论（可信）

**两个移植都是中性（甚至微负）。** 今天早些时候报的 +3.4%、+9.5% 都是测量假象，已全部撤回。

### 附带查明了「慢档」

同一条命令、同一份代码，偶尔有 1/3 的进程整体掉到 ~2,900 / 3,604（约 −11%）。
这与开关无关、与温度无关（33-43 °C）。最可能是进程启动时**显存/卡位分配**的抽签（哪块卡装主干、
peer 缓存放哪、是否走 PCIe）。它是**进程级**的，不是运行内的漂移 —— 所以只要"每臂 3 个独立进程、取中位"就能驯服它。

## Round 16：想在可信协议下量 hc 的天花板，被"正确性"挡住了

### 尝试

在 `STRATA_HC_SKIP=1` 下同时跳过 `gr_write_norm_rs_kernel` 与 `gr_mix_r_kernel`，
跑 3 个独立进程 × 1 次 bench —— **三次都没有输出**。

### 原因（引擎日志）

```
strata serve: non-finite logits (#879) in a first decode window at position 545
[strata] the engines logits became non-finite again on the retry: the request ends with an error

## Round 16

Skipping the HC write and mix kernels together breaks correctness: the engine reports
non-finite logits at the first decode window (log: non-finite logits #879), so the bench
cannot finish and the ceiling cannot be measured that way. Reverted the ablation, rebuilt
clean (0 errors), service restored. Net gain still 0.
Next: measure the ceiling with PP-only requests (send_file reads the prefill rate from the
engine log even when the request fails), 3 independent processes x 1 run each.

## Round 17: the HC ceiling is measured, and it refutes the goal

Protocol: 3 independent processes, one request each, nonce-prefixed, 63,503 tokens,
prefill rate read from the engine log (the request itself errors, the prefill line is still written).

| arm | x3 | median |
|---|---|---|
| A baseline | 3765.5 / 3757.8 / 3762.1 | 3762.1 |
| D write+mix kernels skipped | 3841.4 / 3846.7 / 3844.6 | 3844.6 |

Deleting the two largest HC phases outright gains +2.2 percent PP (16,526 ms vs 16,879 ms prefill).
Their combined share of the 188K prefill is 9.1 percent, so perfect kernel work on them can return
at most 2.2 percent of PP. The goal asks for minus 30 percent on the six HC phases and plus 3 percent PP.
That is arithmetically out of reach from this segment, whatever the kernel does.

Reverted the ablation, rebuilt clean (0 errors), service restored.

## Round 18: the attention ceiling is +56 percent - it is the target

Same protocol (3 independent processes, 1 request each, nonce, 63,503 tokens, prefill rate from the engine log).
Probe: qsa_prompt_attn_batch returns early under STRATA_PA_SKIP (breaks correctness on purpose).

| arm | x3 (tok/s) | median | prefill |
|---|---|---|---|
| A baseline | 3765.5 / 3757.8 / 3762.1 | 3762.1 | 16879 ms |
| B attention phase skipped | 5859.9 / 6361.4 / 5833.2 | 5859.9 | 10833 ms |

The attention phase is worth up to +55.8 percent PP (prefill -36 percent). At 63K it is 64 percent
of the prefill (10.8 s of 16.9 s). Nothing else measured so far comes close: hc top-two phases 2.2 percent,
two ports 0 percent.

Earlier attempts (PA_FAST halving the MMA work, int8-TC, IU8 P.V) were all neutral, so the time is not
in the matrix math. Next: sub-ablate inside the phase - QK, softmax, the P.V product, and the K/V gather
from the pools - to find which part carries the 10.8 s.

Reverted the probe, rebuilt clean (0 errors), service restored.

## Round 19: inside the attention phase, the matrix math is only a third

Probes on the same protocol (2-3 independent processes, 63,503 tokens, prefill rate from the engine log):

| arm | x2 (tok/s) | median | vs baseline |
|---|---|---|---|
| baseline | 3765.5 / 3757.8 / 3762.1 | 3762.1 | - |
| QK MMA skipped | 4124.7 / 4113.0 | 4118.9 | +9.5 percent |
| P.V MMA skipped | 4099.7 / 4098.4 | 4099.1 | +9.0 percent |
| whole attention phase skipped | 5859.9 / 6361.4 / 5833.2 | 5859.9 | +55.8 percent |

So the two matrix products together account for about 18.5 points of the 55.8; the remaining ~37 points
sit in the rest of the phase: the K/V gather from the pools, the shared-memory staging, the softmax and
the reductions. That is where the time actually is, and it explains why PA_FAST (halving the MMA work)
measured neutral earlier: the math was never the wall.

Next: probe the gather/staging separately (e.g. load zeros instead of the pool rows) to split the remaining
37 points between memory movement and the softmax arithmetic.

Reverted the probes, rebuilt clean, service restored.

## Round 20: the attention phase is diffuse - four sub-parts at about 9 points each

| probe | x2 (tok/s) | median | vs baseline |
|---|---|---|---|
| baseline | 3765.5 / 3757.8 / 3762.1 | 3762.1 | - |
| QK MMA skipped | 4124.7 / 4113.0 | 4118.9 | +9.5 |
| P.V MMA skipped | 4099.7 / 4098.4 | 4099.1 | +9.0 |
| K gather loads skipped | 4114.1 / 4108.0 | 4111.1 | +9.3 |
| whole phase skipped | 5859.9 / 6361.4 / 5833.2 | 5859.9 | +55.8 |

Four independent things each cost about the same 9 points, and together they explain only 28 of the
55.8. The rest is spread over the V gather, the shared-memory staging, the softmax and the reductions.

That shape matters: there is no single hot 30 percent to attack. The phase is latency and occupancy bound,
which is consistent with everything measured before (LDS 52 KB and the accumulators cap the waves).

Reverted the probe, rebuilt clean, service restored.

## Round 21: why the attention phase is diffuse - HIP runs the old kernel without async staging

Source facts:
- qsa_prompt_attn.cu:55  #if defined(__HIPCC__)  // AMD: no mma.sync / cp.async; the host keeps the old kernel
- the HIP body starts at 2713; the CUDA bodies (cp.async staging, v3 double buffering) are inside #if !defined(__HIPCC__)
- the gather in the HIP path is __ldg into registers, then a store to shared (line 2425): synchronous
- the overlapping variant prompt_attn_fp16_v3_kernel needs G == 8 (launch_fp16_v3, if constexpr (G != 8) return false)
  and is opt-in via STRATA_QSA_PA_V3 (default 0). Our geometry has G = n_head / n_head_kv = 40 / 8 = 5.

So on this machine every chunk is: gather K/V (sync, ~9.3 points), then QK MMA (~9.5), then softmax,
then P.V MMA (~9.0) - strictly serial. That is the shape the four probes measured, and it explains
why each part is worth about the same: none of them is slow, they just never overlap.

Plan for the real change: double buffer the gather in the HIP kernel - prefetch chunk c+1s K rows into registers while the block runs chunk cs QK/softmax/P.V, then store them to shared at the top of the next
iteration. gfx12 also has __builtin_amdgcn_global_load_lds for a direct global-to-LDS path if the
register route does not fit. Expected ceiling from the probes: up to ~9 points (the gather) plus whatever
the overlap hides of the neighbouring stages.

## Round 22: the overlap is blocked by the K/V shared-memory union, not by code

qsa_prompt_attn.cu:2321 struct Smem70
  union { KElem k[CH][KROW]; VElem v[CH][VROW]; };   // #5523: K is consumed by scores before V is written
  -> <= 47 KiB, 2 blocks/SM

K and V share one region on purpose: the V gather happens after the scores because there is nowhere else to put it.
That is why every chunk is strictly serial and why the four probes each measured about 9 points.
Doubling the union to double buffer would push the block past the 52 KiB LDS budget, which is the same wall
the scorer hit (LDS 52 KB and the accumulators cap the waves).

Two ways out, both real experiments:
1. CH=32 with a doubled union: same total LDS, twice the chunks, so the softmax/reset overhead doubles
   while the gather overlaps. Net effect unknown - that is exactly what the protocol can now decide.
2. Keep V out of shared: each warp consumes only its own 64-dim V slice, so V could live in registers or be
   loaded straight into the P.V operand registers, freeing the union for a K double buffer.

Neither is a local edit; both need a design pass before touching the kernel.

## Round 23: the LDS budget, item by item (HD=256, QS=264, CH=32)

| item | bytes | note |
|---|---:|---|
| qh[16][264] + ql[16][264] halves | 16.9 KB | 16 rows is the MMA tile shape; G=5 so 11 rows are zero padding |
| union k/v (mode 3: V as fp16) | 16.9 KB | K int8 is 8.7 KB, V fp16 16.9 KB |
| part[4][16][36] floats | 9.2 KB | q.k per dim group |
| s[16][36] floats | 2.3 KB | the chunk probabilities |
| ks/vs | 1.0 KB | |
| total | ~46 KB | 52 KB budget -> one block per SM |

One block per SM is the whole story of the diffuse nine-point losses: with a single resident block there is
nothing to switch to while the gather waits on HBM, so every stage pays its latency in full. That is why
removing any one stage frees about 9 points - the stages are serialised by occupancy, not by design alone.

The largest single item is the Q staging (16.9 KB), and 11 of its 16 rows are zero padding for G=5.
If the M=16 tile can be fed from 5 real rows (or if two chunks could share one q staging), that is the
cheapest 10 KB of LDS on the table. Next round: check whether the QK tile loop can use a narrower M.

## Round 24: expert GEMM probe reads +0.6 percent, and it is unverified

Probe: native_expert_i8_prompt returns true early under STRATA_MOE_SKIP (iq_kernels.cu:7319).
Two independent processes: 3792.3 / 3776.8 tok/s (median 3784.6) against the 3762.1 baseline, +0.6 percent.

That is suspiciously small for a phase the 188K profile put at 17 percent, so the probe may not have caught
the path this build actually runs (there are several expert entry points: native_expert_i8_prompt,
the i8 group path, moe_fused_iq). The verification run that would have shown the phase timing was killed
by the stop script matching its own command line, so this number stands unverified.

Recorded as: expert GEMM ceiling NOT established. Attention remains the only phase with a measured, large
ceiling (+55.8 percent, with QK 9.5 / P.V 9.0 / K gather 9.3 and the rest spread thin).

## Round 25: the expert GEMM ceiling, measured with a verified probe

First probe hit the wrong entry (native_expert_i8_prompt); the phase timing proved it: gemm gate/up stayed
at 3553 ms. The real entry is native_expert_i8 (iq_kernels.cu:7413). With that one skipped:

| | PP | GPU timeline | gemm gate/up | qsa attn |
|---|---:|---:|---:|---:|
| baseline | 3762.1 | 16879 ms | 3553 ms (21.8%) | 5963 ms (36.6%) |
| expert GEMM skipped | 3992.8 | 15396 ms | 2522 ms (16.4%) | 5965 ms (38.7%) |

So the native expert GEMM is worth about +6.1 percent PP (and 1031 ms of the phase; the remaining
2522 ms in that line is the Q4S grouped path and the shared/dense work, not this GEMM).

The map is now:
| phase | ceiling |
|---|---|
| qsa attn | +55.8 percent |
| expert GEMM (native) | +6.1 percent |
| hc top-two | +2.2 percent |
| the two ports | 0 |

Attention is eight times the next best lever, and its wall is the 46 of 52 KB LDS budget
(one block per SM). That is where any real work belongs.

## Round 26: select cannot be skipped for a direct ceiling - bounded by its share instead

Probe: break out of the per-batch select loop (prefill.cpp:5953) under STRATA_SEL_SKIP. The request came
back 503 (the selection feeds the attention, so an empty selection ends the request). No direct number.

Bounded instead: the phase timing of the last valid run puts qsa select at 1078 ms of 15396 (7.0 percent)
at 63K tokens, so its ceiling is at most about 7 points there (11 percent at 188K). That is below the
10 percent bar this goal set, and it is also the phase where six hypotheses were already falsified.

## Final map for this goal

| phase | ceiling | how measured |
|---|---|---|
| qsa attn | +55.8 percent | skipped whole phase; 3 independent processes |
| expert GEMM (native) | +6.1 percent | skipped native_expert_i8; verified by phase drop |
| qsa select | at most ~7 percent at 63K | bounded by its phase share; direct skip ends the request |
| hc top-two phases | +2.2 percent | skipped both kernels |
| the two CUDA-only ports | 0 | 3x3 independent-process A/B |

Decision: attention. It is eight times the next lever, and its wall is the shared-memory budget
(46 of 52 KB, one block per SM, so the gather, QK, softmax and P.V all pay their latency in full).

## Round 27: the LDS/occupancy theory does not survive its first test

pa_launch already exposes STRATA_PA_TRIM (0/1/2, default 2): padding rows out of LDS, 2 also the 72-byte V rows.
Upstreams own comment says the arithmetic and output bits are identical across the variants, only the blocks per WGP change.

| arm | x2/x3 (tok/s) | median |
|---|---|---|
| baseline | 3765.5 / 3757.8 / 3762.1 | 3762.1 |
| PA_FAST=1 (SPLIT off, half the MMA work) | 4143.1 / 3778.6 / 3774.2 | 3778.6 (+0.4) |
| PA_TRIM=0 (more LDS, fewer blocks per WGP) | 3771.4 / 3765.1 | 3768.3 (+0.2) |

Neither the matrix work nor the shared-memory footprint moves the number. So the one-block-per-SM story
that the LDS budget suggested is not the limiter - or the trim variants do not change the resident block
count either way. Either way, reducing LDS is not the lever, and the goal premise needs replacing.

What still stands: the phase is 38.7 percent of the prefill at 63K and skipping it entirely gives +55.8 percent.
What is falsified: that the LDS budget (and hence occupancy) explains it.

## Round 28: the V dequant probe was measuring traffic, not arithmetic

| arm | x3 | median | vs baseline |
|---|---|---|---|
| baseline | 3765.5 / 3757.8 / 3762.1 | 3762.1 | - |
| V q4_0 dequant skipped (also drops the V loads) | 4124.9 / 4113.9 / 4107.2 | 4113.9 | +9.4 percent |
| V dequant rewritten (half2 stores, no dead zero fill) | 3771.4 / 3769.2 / 3771.3 | 3771.3 | +0.24 percent |

So the nine points are the V rows being read, not the int4 arithmetic that expands them: making the
expansion half as expensive in stores changes nothing. Re-encoding V (int8 keeps 272 bytes a row against
q4_0 144) would raise that traffic instead of lowering it.

Falsified this round: LDS/occupancy (PA_TRIM), matrix work (PA_FAST), and the dequant arithmetic.
Still true: the phase is 38.7 percent of the prefill and skipping it entirely is worth +55.8 percent.

## Round 29: softmax probe attempt broke the build; reverted

Tried to gate the exp2f at qsa_prompt_attn.cu:2958 behind a device flag. The first-occurrence rewrite hit
the wrong site (there are several identical lines in other kernels) and the translation unit failed with 6
errors. Reverted with git checkout, rebuilt clean (0 errors), service healthy.

No new measurement this round. What the goal needs next is a decision, not another probe: the three
falsified hypotheses (LDS occupancy, matrix work, dequant arithmetic) all point the same way - the phase
is memory-latency bound and its traffic is already minimal for the chosen KV format.

## 2026-12-12: back to mainline, starting I8 WMMA on the attention QK

engine/ is reset to 6f106e29f (the three experimental files reverted; KERNEL-PLAN.md kept).
Rebuilt clean. No server.py changes exist in this branch.

## What the I8 WMMA change looks like, from the actual code

gfx12 constants: PA_KL = 8, PA_KOFF(half) = half*8, PA_ROW(i,half) = half*8+i, wh8 = 8 halves.
The QK loop (qsa_prompt_attn.cu, chunk lambda) is:
  for kk in 0..3:  b = i8_to_h(cd.kx[nt][kk]);  s = wmma_f16(qh[kk], b, s);  if SPLIT s = wmma_f16(ql[kk], b, s);

Three facts that make IU8 a drop-in on the K side:
1. cd.kx[nt][kk] is uint32_t[PA_KL/4] = 2 uint32 = 8 int8 per lane - exactly a pa_i8v2, no repacking needed;
2. i8_to_h exists only because the fp16 MMA wants halves; IU8 consumes the codes directly, so those
   8 cvt instructions per (nt, kk) disappear;
3. the accumulator pa_i8v8 (8 int32/lane) has the same D[g*8+i][l] layout as the fp32 wf8 (probe-verified).

What still has to change for a real run:
- stage Q as int8 with one scale per tile row, and a second part (q8h + q8l/128) to keep the FP32-level accuracy
  the current hi+lo fp16 pair gives - two IU8 MMAs per step, the same count as today;
- convert the int32 tile to float with qs[row] * ksc[nt] before it lands in S.part (today: s[i] * cd.ksc[nt]).

Groundwork committed: pa_i8v2 / pa_i8v8 / wmma_i8 next to wmma_f16, gfx12-only, nothing calls them yet,

and the tree builds clean.

## 2026-12-12: standard I8 WMMA on the QK path - done, measured, neutral

STRATA_PA_I8=1 (default off, gfx12 only): Q is quantized per fragment to an int8 pair (c plus c2/128, about
15 bits), K goes in as its existing codes (cd.kx is already 8 int8 per lane), the loop runs two wmma_i8 calls
instead of two wmma_f16 calls, and the int32 accumulator is scaled by 16384/127.

Paired A/B, same binary, 3 independent processes each:
| arm | median tok/s |
|---|---|
| I8 on | 4126.9 |
| I8 off | 4115.8 |

Plus 0.27 percent: neutral, like PA_FAST and everything else on this kernel.

Caveat: the box is running about 9 percent faster than when the 3762.1 baseline was taken, so only paired
readings minutes apart are comparable from here on.

## 2026-12-12: I8 WMMA now covers both halves of the attention kernel

P.V converted the same way as QK: p is quantized per wave to an int8 pair (psc = 127 / wave max, c plus c2/128),
V goes in as the int8 codes it is (8 per lane gathered by hand - S.v[warp][cb+i][d] strides by VROW, so it cannot
be reinterpreted the way cd.kx can), and the int32 accumulator is divided by psc before the existing vdown epilogue.

Paired A/B, same binary, 3 independent processes each:
| arm | median tok/s |
|---|---|
| control, I8 off | 4115.8 |
| QK only | 4126.9 |
| QK + P.V | 4128.5 |

So the whole attention kernel now runs on the IU8 matrix core when STRATA_PA_I8=1, and it is worth +0.31 percent.
Neutral, as everything else on this kernel - the loop conversions were never the wall.

Not converted: prompt_attn_wmma_halo_kv_kernel and the v70/v3 variants (not on this dispatch path).

## 2026-12-12: IU8 microbenchmark on the expert GEMM shape

tools/i8_wmma_bench.cu, gfx1201, M=64 N=512 K=2048 int8:

| path | ms | GFLOP/s |
|---|---:|---:|
| SIMT int8 dot (naive 4x4 per lane) | 0.227 | 590 |
| IU8 WMMA | 0.026 | 5202 |
| speedup | | 8.8x |

IMPORTANT caveat before anyone reads 8.8x as the prize: the SIMT side of this bench is a naive kernel, not
i8_expert.cuh. The real expert GEMM does about 3,553 ms of the 16,879 ms prefill for 63,503 tokens; at roughly
6 GFLOP per token that is ~360 TFLOP in 3.55 s, about 100 TFLOP/s effective. So the shipping kernel is already
an order of magnitude ahead of the naive baseline in this bench, and IU8 would be competing against ~100 TFLOP/s,
not against 590 GFLOP/s.

That bounds the prize: the expert GEMM is 6.1 percent of the prefill (measured by skipping it), so even a 2x
faster kernel returns about 3 percent.

### microbench, tuned fragment loads (8-byte vector per lane)

| shape | SIMT naive | IU8 | speedup |
|---|---:|---:|---:|
| M=64 N=512 K=2048 | 590 GFLOP/s | 7,216 GFLOP/s | 12.2x |
| M=1024 N=512 K=2048 | 1,312 GFLOP/s | 17,585 GFLOP/s | 13.4x |

So the matrix core is fast, but this bench is still 6x away from the shipping kernel: the expert GEMM does
3,553 ms of the 16,879 ms prefill for 63,503 tokens, at ~6 GFLOP per token that is ~381 TFLOP in 3.55 s,
about 107 TFLOP/s. My IU8 version reaches 17.6 TFLOP/s because it has no shared-memory staging, no
pipelining and 64-thread blocks; it is a speed-of-light probe, not a contender.

The consequence for this goal: a rewrite only pays if it beats i8_expert.cuh, not a naive dot product. That
means a staged, pipelined grouped GEMM has to land above ~107 TFLOP/s, and the ceiling for the whole segment
is 6.1 percent. Effort is high, the prize is at most ~3 percent.

### pipelined IU8 (one warp per 16x64 tile, four accumulators, prefetch one k step)

| path | M=1024 ms | GFLOP/s |
|---|---:|---:|
| SIMT naive | 1.623 | 1,323 |
| IU8, one tile per warp, no pipelining | 0.124 | 17,358 |
| **IU8, four tiles per warp + prefetch** | **0.036** | **59,852** |

45x over naive SIMT. Still short of the ~107 TFLOP/s the shipping kernel reaches, but this version has no
shared-memory staging at all: each warp re-reads its B rows from global for every M block (64 of them).
Staging B once per block and reusing it across M is the next step, and it is the one that decides whether
IU8 can clear the shipping kernel rather than merely match it.

### LDS staging made it slower - the decisive number

| path | M=1024 ms | GFLOP/s |
|---|---:|---:|
| SIMT naive | 1.650 | 1,302 |
| IU8 one tile per warp | 0.122 | 17,637 |
| **IU8 four tiles per warp + prefetch, no LDS** | **0.036** | **59,127** |
| IU8 LDS-staged (16x256 block, 32-wide panels) | 0.071 | 30,145 |

Staging through shared memory halved throughput: 2 syncs per 32-wide K panel over a 128-block grid costs
more than the reuse saves, while the no-LDS version has each warp read its own contiguous row slices and
lets L2 absorb the repetition.

Best reachable IU8 in this shape: 59.1 TFLOP/s. The shipping i8_expert.cuh works out to about 107 TFLOP/s
(3,553 ms of a 16,879 ms prefill for 63,503 tokens at ~6 GFLOP per token). **The rewrite cannot win**, and the
whole segment is only 6.1 percent of the prefill anyway.

## 2026-12-12: the instruction ceiling is 373 TFLOP/s - my GEMM is at 16 percent of it

tools/i8_wmma_bench.cu now also times a pure-register MMA loop (8 independent accumulators, 1024 blocks x
256 threads, no loads inside the loop):

| what | TFLOP/s |
|---|---:|
| pure IU8 MMA from registers | **373.5** (45.6 G MMA/s) |
| best GEMM so far (pipelined / regblock) | 60.3 |
| LDS-staged attempts | 30-33 |

So the instruction can go 373 TFLOP/s and the GEMM reaches 16 percent of that. There is no hardware wall -
the loss is all in feeding it: 32-thread blocks cannot fill the machine, and the fragment loads sit on the
critical path.

That reframes the expert question: the shipping kernel is around 107 TFLOP/s, which is 29 percent of the
instruction ceiling, and 373 is 3.5x above it. A GEMM that reaches 60 percent of the ceiling (about 220)
would beat the shipping kernel by 2x.

Next: 256-thread blocks, double-buffered shared panels with a 64-wide K chunk (32 syncs per pass instead of
128), and a warp tile that keeps 8 accumulators fed from those panels.

### round 2: the LDS versions were losing to bank conflicts

| variant | TFLOP/s | note |
|---|---:|---|
| instruction ceiling (registers only) | 373.9 | 8 accumulators, no loads |
| direct-load regblock, 32x64 warp tile | 59.8 | best so far |
| LDS double-buffered, unpadded row stride | 30.5 | |
| **same, row stride padded to KC+16** | **51.7** | +70 percent from the padding alone |

The padded stride matters because a fragment read is 8 consecutive bytes at (row * stride): with stride = KC
every 8th lane lands in the same bank group, an 8-way conflict on every operand read. Padding the row by 16
bytes removes it and recovers most of what the direct-load version does without any staging at all.

Still 16 percent of the instruction ceiling. The remaining levers, in the order they should be tried:
1. warp tile 32x64 (8 accumulators) inside the LDS version, so each staged byte feeds twice the MMAs;
2. a 128-wide K chunk: 16 barriers per pass instead of 32;
3. two blocks worth of waves per CU (the 256-thread blocks leave room).

### round 3: at a realistic M the tuned LDS kernel beats the shipping one

Everything before this was measured at M=1024, which is too small to fill the machine. At M=8192:

| kernel | M=1024 | M=8192 |
|---|---:|---:|
| instruction ceiling | 373 | 414 |
| pipelined (direct loads) | 60.0 | 33.4 |
| regblock (direct loads) | 58.7 | 47.8 |
| **LDS 32x32 warp tile, padded stride, double buffered** | 53.6 | **119.8** |

So the picture flips with M. The direct-load kernels were fast at M=1024 only because they had little work to
do; the LDS kernel is the one that scales, and at M=8192 it reaches 119.8 TFLOP/s - above the ~107 TFLOP/s the
shipping i8_expert.cuh works out to, and 29 percent of the 414 TFLOP/s instruction ceiling.

That is the first variant that can actually win, and it only needed: padded shared rows (bank conflicts), a
32x32 warp tile (reuse), double buffering (one barrier per 64-wide panel). Not 1.8x of hand written assembly.

Remaining gap to the ceiling: 3.5x. Next levers: 32x64 warp tile with 8 accumulators inside the same staging
(computed but the timing print was mangled, retest), a 128-wide K chunk, and the grouped scheduling.

### round 4: the 32x64 tile is slower, and the reason is bandwidth, not the ISA

| kernel | block tile | LDS/block | M=8192 TFLOP/s |
|---|---|---:|---:|
| J | 64 x 128 | 30 KB | **118.6** |
| K | 64 x 256 | 51 KB | 100.7 |
| instruction ceiling | - | - | 415 |

K has better reuse per staged byte but only one block per CU (51 KB of shared), so it loses. J is the current best.

Working the traffic out for J: every block stages (64 + 128) x 2048 = 393 KB and there are 512 blocks, so 201 MB
move in 0.145 ms = **1.4 TB/s**. That is the wall J is sitting on, not the matrix core.

What that implies: FLOP/byte for a BM x BN tile is 2*BM*BN/(BM+BN), so 1.4 TB/s caps a 64x128 tile at about
85 TFLOP/s unless the repeated panels hit cache. The next step is therefore not another tile shape but **L2-aware
block ordering**: run all the blocks that share a B panel next to each other so the second and later ones read it
from L2 instead of DRAM. That is the standard grouped-GEMM swizzle and it is missing entirely right now.

### round 5: 128 threads with 8 accumulators is worse; and the machine drifts between runs

Same run, M=8192:

| kernel | warp tile | accs | TFLOP/s |
|---|---|---:|---:|
| J | 32x32 | 4 | **82.6** |
| K | 32x64 | 8 | 66.6 |
| L (new) | 32x64, 128 threads | 8 | 61.1 |
| instruction ceiling | - | - | 406 |

J was measured at 118.6 an hour earlier and reads 82.6 in this run, with the same source and the same binary
layout. So the box drifts by ~30 percent between runs, and only comparisons inside one run mean anything.
Inside this run J still wins: more threads staging the panels beats more accumulators per warp.

Where that leaves the goal: best is 118.6 (29 percent of the ceiling) on its best run, 82.6 in this one.
Eleven variants have been tried (block shapes, warp tiles, 4 vs 8 accumulators, 64 vs 256 threads,
LDS vs direct loads, padded vs unpadded stride, swizzled vs linear order). The cluster is 60-120 TFLOP/s.
What limits it: every operand byte has to come from somewhere, and the arithmetic intensity of a 64x128 tile
is 85 FLOP/byte, so at the few-hundred GB/s the panels actually get, the matrix core cannot be fed past about
this rate without much larger tiles - which do not fit in 64 KB of shared memory.

### round 6: the bigger tile wins, as the arithmetic-intensity argument said it would

One run, M=8192, so these compare against each other:

| kernel | block tile | K chunk | shared | TFLOP/s |
|---|---|---|---:|---:|
| J | 64 x 128 | 64 | 30 KB | 81.8 |
| K | 64 x 256 | 64 | 51 KB | 61.3 |
| **M (new)** | **128 x 128** | 32 | 24 KB | **102.7** |
| instruction ceiling | | | | 406 |

128x128 with a 32-wide K chunk is 25 percent ahead of the best 64x128 in the same run, and it keeps shared at
24 KB so two blocks still fit per CU. That is exactly what the intensity argument predicted (128 FLOP/byte
against 85), and it is the first shape that both reuses well and stays resident.

Next: 128x256 (36 KB, one block per CU) to see if the extra reuse outweighs the lost occupancy, and 16
accumulators per warp for the 64x64 warp tile that shape needs.

### round 7: the tile axis is settled - 128x128 with a 32-wide K chunk is the optimum of this design

One run, M=8192 (compare inside the run only):

| variant | block | K chunk | shared | blocks/CU | TFLOP/s |
|---|---|---|---:|---:|---:|
| **M** | **128 x 128** | **32** | 24 KB | 2 | **102.7** |
| N | 128 x 256 | 32 | 36 KB | 1 | 96.4 |
| J | 64 x 128 | 64 | 30 KB | 2 | 82.6 |
| M with K chunk 16 | 128 x 128 | 16 | 16 KB | 4 | 56.3 |
| instruction ceiling | - | - | - | - | ~400 |

Both directions away from 128x128 lose, for opposite reasons: a bigger tile costs the second resident block
(96.4), a smaller K chunk doubles the barriers (56.3). 102.7 TFLOP/s is 26 percent of the ceiling.

What is left that has not been tried, and is the real remaining lever: the staging is synchronous. Every panel
is copied into shared by the threads, then __syncthreads, then the MMAs run. On gfx12 the copy can be issued
as __builtin_amdgcn_global_load_lds with s_barrier_signal/wait, so the staging of panel i+1 overlaps the
compute of panel i instead of racing it. That is the same gap the CUDA path covers with cp.async, and it is
exactly the mechanism this file lacks.

### round 8: the optimum moves with M, and the async idea dies on instruction granularity

M=32768 (four times the rows of the previous run):

| kernel | M=8192 | M=32768 |
|---|---:|---:|
| 128 x 256 | 96.4 | **111.4** |
| 64 x 128 | 82.6 | 87.8 |
| 128 x 128 | 102.7 | 64.4 |
| ceiling | ~400 | ~384 |

So with plenty of rows the larger tile wins (111.4) and 128x128 falls back - the optimum is a function of M,
which is exactly what a grouped GEMM has to schedule for. Best observed overall: 118.6 TFLOP/s (64x128 with a
64-wide chunk, earlier run), current run best 111.4. Call it 100-120 TFLOP/s, 25-30 percent of the ceiling.

The async staging idea does not survive contact with the ISA:  takes a size
of 1, 2 or 4 bytes only (clang refuses sizes other than 1, 2 and 4). Staging a 16-byte piece would
take four instructions instead of one int4 load plus one int4 store, so it cannot beat the synchronous copy.
There is no cp.async equivalent on this target for bulk staging.

Conclusion for the goal: the pure-register ceiling is ~400 TFLOP/s, the reachable GEMM is 100-120 (25-30 percent),
and the gap is the cost of feeding the matrix core out of shared memory with the copy instructions the ISA
gives us. Getting past this needs a different staging primitive, not another tile shape.

## 2026-12-12: the IU8 expert core with per-block scales is exact

tools/iu8_expert.cu is the reusable half of the expert rewrite: a 16x16 IU8 tile that walks K 32 values at a
time (two 16-wide MMA steps) and folds that block-s scale pair into a float accumulator, because the K-quants
put one scale on every 32 values and an int8 accumulator cannot carry it across blocks.

Verified against a float reference on random data, M=16 N=16 K=256, 8 blocks:
  max abs err 1.9e-06 on max |ref| 25.05 - float rounding only, the int32 accumulation is exact.

What is left is the per-format half, in the order the UD-Q5_K_XL pack needs it:
1. Q5_K (13) gate/up: 176-byte blocks, w = d*m*q + min - the min rides the same hoist the shared-memory
   version already uses for its activation sums;
2. Q6_K (14) down: 210-byte blocks, two int8 scales per 32 values, and the -32 centring can move out of the
   per-value decode into one correction per half-block, since sum(A*(q-32)) = sum(A*q) - 32*sum(A);
3. Q8_0 (8) where a layer uses it.

The decoder output the kernel wants is exactly what the engine-s i8_convert<T> already produces: 8 words of
4 int8 in natural order plus m0/m1 and the float base. So the formats plug into this core without touching it.

## 2026-12-12: the IU8 phase is format-agnostic - decoders do not need rewriting

Read i8_kernel-s staging (i8_expert.cuh:650-690) closely and the per-format work stops at one line.

store_w decodes a sub-block into exactly:
  q[8]  - 8 words = 32 int8 codes, natural order  -> s_w
  m0,m1 - the two per-half int8 scales             -> s_r.x/.y
  base  - the float block scale                    -> s_r.z
  minv  - the float minimum (min formats only)     -> s_r.w
and the activation side stores d_x and the block-s code sum. After that point Q5_K, Q6_K, Q8_0 and every other
format are the same bytes in the same places. i8_row_t then runs 8 dp4a (4 per half) and folds m0/m1.

So the IU8 conversion is one phase, not one per format:
  per 32-value block: one MMA per 16-wide half (2 per block), then
  acc += (h0 * m0 + h1 * m1) * (base * ax)   and for min formats  + minv * sumA
which is the same arithmetic i8_row_t does with 8 dp4a, at a quarter of the instructions.

The only real work is the fragment layout: the LDS row is 36 dwords (32 codes + 4 pad), so a lane-s 8 codes are
2 dwords at (row * 36 + blk * 8 + half * 2), which is a 2-dword read per operand - no repacking, no decode
changes, no per-format code at all.

Next: replace the NR=false compute loop (the 8 dp4a per (row, entry, block)) with that MMA path behind
STRATA_IU8_EXPERT, keeping the LDS staging and the epilogue untouched.

## 2026-12-12: STRATA_IU8_EXPERT switch in place (default 0)

native_expert_i8 now publishes g_iu8_expert from STRATA_IU8_EXPERT before it launches, and i8_expert.cuh
declares the flag next to the staging constants. Builds clean with the switch off, so nothing changes yet.

The compute phase it will select is one piece of code for every quant type, because store_w has already reduced
Q5_K, Q6_K, Q8_0 and the rest to the same four things in shared memory: 32 int8 codes, m0/m1 per half,
the float base and the float min. The IU8 loop reads those panels with 2-dword loads and replaces the 8 dp4a
per (row, entry, block) with two 16-wide MMA steps, then applies the same (h0*m0 + h1*m1)*base*ax + min*sumA.

## 2026-12-12: core still exact; the panel-layout parity harness is not right yet

- scale core: EXACT (max err 1.9e-06 on |ref| 25.05) after restoring the per-row accumulators;
- panel parity: 1024 int32 compared, all differ - my reference kernel indexes (row, entry) differently from the
  IU8 kernel (lane = row on one side, lane = column on the other), so the harness itself is wrong. Not evidence
  about the IU8 side.

Two facts learned the hard way this round:
1. gfx1201 has no V_DOT4: __builtin_amdgcn_sdot4 needs dot1-insts, which is gfx906. Fallen back to an explicit
   four-byte dot in the harness. Worth checking what the engine-s STRATA_DP4A resolves to for gfx12, because if
   it is emulated there too, the SIMT expert path is paying four multiplies per four values and the matrix core
   has a much bigger headroom than the 107 TFLOP/s estimate suggested.
2. The fragment offset in a uint32-indexed panel is g*2 dwords, not g*8 - the byte offsets in the earlier core
   do not transfer.

## 2026-12-12: dp4a is a real instruction on gfx12 - no emulation, and that fixes the headroom estimate

strata/hip_compat/intrinsics.hpp:21-25:
  #if (defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
      return __builtin_amdgcn_sudot4(true, a, true, b, c, false);

So the SIMT expert inner loop runs v_dot4_i32_iu8, one instruction per 4 int8 products. 32 values of K cost 8
instructions per (row, entry, block). The IU8 matrix core does the same 32 values for a whole 16x16 tile in 2
instructions (one per half), which is why the ceiling measurement put it near 400 TFLOP/s against the ~107 the
dot4 path reaches.

Consequence for the plan: the headroom on the expert GEMM is about 3.7x, and the whole segment is 6.1 percent of
the prefill, so a perfect IU8 path is worth at most ~4.6 percent of PP. That is the prize the remaining work is
chasing, and it is worth finishing rather than re-measuring.

## 2026-12-12: panel parity is 75 percent - the last 25 is the missing second half-step

The verified probe layout (tools/iu8_wmma_probe.cu) is A[l][g*8+i], B[g*8+i][l], D[g*8+i][l] with l = lane&15,
g = lane>>4. Applied to the engine panel (row = 36 dwords):
  A fragment: lane l reads entry (e0+l), 8 codes = 2 dwords at (e0+l)*36 + k0 + g*2
  B fragment: lane l reads row (r0+l), same offsets
  D: out[(r0+l)*entries + (e0+g*8+i)]

With that the panel parity went from 0/1024 to 768/1024 matching. The 256 that still differ are exactly one
quarter: one MMA covers 16 values (4 dwords), and a sub-block is 32 values, so the loop needs two half-steps
(half*4 added to the dword offset) before the two are equal. My patch for that did not apply (anchor mismatch)

so the file still has the single-step version.

## 2026-12-12: the panel mismatch is signedness, not layout

After fixing the layout (A row = lane l, 2 dwords at half*4 + g*2) and launching the reference with 256
threads, the two paths still differ on 256 of 1024 int32. The random panels contain bytes above 0x80, and that is
the whole difference: __builtin_amdgcn_wmma_i32_16x16x16_iu8 is int8 x UNSIGNED int8 (the iu8 in the name), while
the engine-s dot4 (sudot4 / v_dot4_i32_iu8 with both operands signed) is signed x signed. My probe never saw this
because it used values in -10..10, where the counters of  all live in the byte range a signed read and an
unsigned read still agree on.

Consequence: feeding the engine-s int8 codes straight into IU8 is wrong for any block whose codes go negative
relative to the operand that is read unsigned. The fix is the standard bias trick - xor 0x80 on one operand and
subtract the 128-weighted sum of the other in the epilogue - which costs one more correction term per tile.

That is the next thing to implement, and it is the last unknown in the mapping.

## 2026-12-12: the harness had a data race; fixing it turned 768 of 1024 matches into 0

All four blockIdx.z slices were writing the same out[(row)*entries+entry] slots, so the earlier 768 matches were
whichever block happened to land last. Indexing the output by (row, entry, sub-block) removes the race and every
value now differs, which is the honest starting point.

Shape of the remaining error: the IU8 value is consistently ~128*sum lower than the dot4 reference, i.e. the bias
correction is being applied with the wrong operand or the wrong sum. Next: print c (raw int32 from the MMA), corr
and the reference for one tile, and settle which side IU8 reads as unsigned and how large its bias sum has to be.

Note for the engine work: the real kernel writes one output per (row, entry) per 32-value block, and the same
race would appear there, so the sub-block has to be part of the addressing from the start.

## 2026-12-12: THE PANEL MAPPING IS EXACT - 0 of 1024 differ

  tile(0,0) raw=54844 corr=0 ref=54844
  panel parity: 1024 int32 compared, 0 differ -> IDENTICAL

Two things were wrong at once, and both were mine:
1. a data race - all four blockIdx.z slices wrote the same out[(row)*entries+entry] slots, so the 768 matches I
   saw earlier were whichever block landed last. With the sub-block in the address the comparison is meaningful;
2. the bias story was wrong. gfx1201-s IU8 reads BOTH operands signed (the earlier probe with -10..10 values did
   cover that). Adding the 0x80 bias and its 128*sum correction turned -43706 where the reference was +25798.
   With the bias removed: raw == ref for every one of the 1024 values.

So the mapping to the engine-s shared layout is settled and needs no correction term anywhere:
  A fragment: lane l reads entry (e0+l), 2 dwords at (e0+l)*36 + k0 + half*4 + g*2
  B fragment: lane l reads row (r0+l), the same offsets
  D: out[(row, entry, sub-block)] = c[i], straight int32

Both halves of the verification now pass: the scale core is EXACT and the panel mapping is IDENTICAL.

## 2026-12-12: what the engine integration actually has to do (now that the mapping is exact)

The two verified pieces are: the int32 dot over a 16x16 tile from the engine-s 36-dword panels, and the
per-32-value scale fold. Fitting them into i8_kernel needs three things that the standalone harness did not:

1. the accumulator has to be float and folded per 32-value block, because base/m0/m1/d_x differ per block and
   the MMA sums over all of K. The fold happens in the MMA layout, which is fine - lane l knows its row (r0+l)
   and its eight entries (g*8+i), so it can apply base[row]*m(row,half)*d_x[entry] itself;

2. the existing kernel keeps acc[j][i] indexed by (row = tx+16i, entry = ty+16j), which is not the MMA layout.
   So after the K loop the warp results go to a small shared scratch in (entry, row) order, one __syncthreads,
   and each thread reads back the four by TM values it owns - that leaves the whole epilogue untouched;

3. the warp-to-tile assignment has to be fixed for the whole K loop: ntiles = (BM/16) * (64/16), 8 warps, so
   two tiles per warp at BM = 64.

None of that is speculative any more - the offsets, the halves and the signedness are all measured. It is one
focused round of code.

## 2026-12-12: the scratch fits - s_w is 18 KB and free once the K loop ends

I8Smem: SZ_W = 64 * 36 dwords = 9,216 B per stage buffer, two buffers = 18,432 B. A BM x 64 float exchange
table is 16,384 B at BM = 64, so the whole exchange fits inside the weight staging area that the kernel stops
using the moment the K loop ends - exactly what the gate/up epilogue already does with .

So the integration needs no extra shared memory and no change to the 48 KB static_assert. The three pieces are
now all sized and measured: the int32 tile (verified exact), the per-block float fold, and the exchange through
the freed weight buffers.

## 2026-12-12: the in-engine IU8 branch was written, built, and never ran

Wrote the three pieces into i8_kernel behind g_iu8_expert: per-warp 16x16 tiles (two per warp at BM=64), two
MMAs per 32-value block with the base*m*d_x fold, and the exchange through the freed weight staging back into
acc[j][i]. Built clean.

Paired runs, same session, 63,483-token prompt:
  IU8 on : 3723.7 and 3580.3 tok/s
  IU8 off: 3415.7 and 3482.9 tok/s
  that is +5.9 percent on the averages, but the trial-to-trial spread is 4 percent and the box drifts 9 percent
  over hours, so it proves nothing on its own.

Then the activity probe: a printf inside the branch never appeared in the process stdout across a full 63K run.
So u8on was false the whole time - g_iu8_expert && !NR && SM::BM == 64 did not hold for this model, and the 5.9
percent was drift, exactly the kind of conclusion the measurement protocol exists to prevent.

The engine is back at the committed state (the branch is not in it), service restored and healthy. Before the
branch goes in again, the first thing to print is which of NR and SM::BM is the blocker for the shapes this model
actually launches - if the kernel is instantiated with NR = true or TM != 4, the guard has to change, not the code.

## 2026-12-12: the patched kernel never runs - the active expert kernel is a different one

Three probes, all with STRATA_IU8_EXPERT=1 and a full 63,483-token request:
  - a printf inside the IU8 branch: never appeared;
  - a printf at the top of i8_kernel guarded by the flag: never appeared;
  - an UNCONDITIONAL printf at the top of I8Smem-s template scope in i8_kernel: never appeared either.

So i8_kernel is not launched at all for this model, and every measurement I took of the IU8 path was measuring
nothing. The reasons that fit: i8_expert_takes() turns the int8 expert path off unless state == 1, or the launch
takes the tm == 8 branch (i8b_kernel) before the TM dispatch, or group_entries stays under kI8MinGroupEntries.

Before any more IU8 work: find the kernel that actually runs - log it from native_expert_i8 on the host (tm, the
template that was instantiated, the group sizes) rather than from device printf, then redo the A/B on THAT kernel.

The engine file is reverted; service restored.

## 2026-12-12 FOUND IT: native_expert_i8 only runs when peer_i8 is set

A host fprintf at the entry of native_expert_i8, built clean and run on the full 63,483-token prompt, printed
nothing. So the function is never called for this configuration.

prefill.cpp around line 7601:
    if (peer_i8) {
        ... native_expert_grouped(...)   // i8_few
        ... native_expert_i8(...)        // otherwise
    }

native_expert_i8 is the PEER int8 expert path. Without peer_i8 (a single card, this config) the experts run
somewhere else entirely, which is why the device printf inside i8_kernel never appeared and why every A/B I ran
on it measured noise.

That also means the 6.1 percent figure in the earlier notes cannot be attributed to this kernel in this setup, and
the whole IU8-on-i8_kernel line of work has been optimising a kernel this configuration does not execute.

Next, before any more kernel work: find what the experts actually run here (the else branch of that if), and
measure THAT. The verified IU8 pieces (the int32 tile over the 36-dword panels, exact; the per-32-value scale
fold, exact) stay valid - they are just pointed at the wrong kernel so far.

## 2026-12-12: the experts here already run on the tensor core, in bf16

Traced the non-peer branch of prefill.cpp (the one this config takes):
    mmq::quantize -> mmq::Product -> P.run_ctx->run(gu, ps) -> gemm.cu
and gemm.cu calls strata_wmma_gemm_bf16 / strata_wmma_gemm_f16 with the weights dequantized into a bf16 scratch
(includes strata/kernels/dequant_bf16.hpp, gemm_dequant_side()/set_dequant_side()).

So the active expert GEMM is already a tensor-core GEMM - FP16/BF16 WMMA over dequantized weights. native_expert_i8
(the int8 dot-product kernel I have been patching) is the PEER path and does not run in this configuration.

What that means for the IU8 line of work: it was aimed at a kernel this card never executes. Applying IU8 to the
path that does run is a different change - the activations would have to be quantized to int8 (they are bf16
today) and the weights already dequantize to bf16, so the comparison is int8 x int8 tensor core against
bf16 tensor core, not against a dot-product kernel. That is a numerics decision, not just a kernel swap.

The two verified pieces stay valid (the int32 tile over a 36-dword panel, exact; the per-32-value scale fold,
exact) but their target has to be chosen again.

## 2026-12-12: the IU8 branch activates in native_i8_parity, but is not correct yet

There is already a GPU parity binary for exactly this job - build/q4_lite/native_i8_parity, a ctest that compares
native_expert_i8 against native_expert_grouped over every gate/up x down format pair, group sizes 0..130 and all
three tile sizes. It runs without the model or the service: 25x faster than an engine trial and it checks bits.

With the branch re-applied:
  [iu8] active BM=64 tiles=16   (and BM=48 tiles=12)
So the code does run here - the model was simply not calling native_expert_i8 (that is the peer path).
But: FAIL on tm 3 (BM = 48) - s the bits changed between runs s. The relative RMS against grouped stays inside
its own tolerance (2.3e-03), so the math is close, but the output is not deterministic, which means some tile or
staging slot is being read before it is written. Not correct yet; reverted so the tree stays at a known-good state.

Working copy of the branch kept at /tmp/i8_expert_iu8_wip.cuh, patch script at /tmp/patch_iu8.py.

Next: the determinism bug at BM = 48 (U8T = 12, U8P = 2). Suspect the exchange: entries 48..63 are outside BM but
the read pattern still indexes them, and s_w is reused while a warp-s last store_w may not have landed.

## 2026-12-12: with the nv guards the IU8 path is deterministic but wrong on the carved case

Two guard changes (skip a tile whose first entry is past nv; zero acc for entries >= nv) removed the run-to-run
nondeterminism completely - the same call now gives the same bits every time.

What is left, measured on build/q4_lite/native_i8_parity with STRATA_IU8_EXPERT=1:
  1. e8-entry slices (N8) changed the bits e - expected and unfixable: the N8 variant reorders the summation over
     entry slices, and this kernel guarantees bit-identical output across its variants. An MMA sums in another
     order, so bit-identity across NR on/off cannot hold while the isolates RMS against grouped stays inside its
     own 5e-3 tolerance (2.3e-03 measured).
  2. ecarved tm 3: relative RMS against grouped 7.863e-01 > 5e-3e - a REAL error, not a rounding difference. The
     carved case is where a group does not fill a tile, and my tile/entry guards got that shape wrong.

3012 FAIL lines in total. The tree is back at the committed state; the branch is at /tmp/i8_expert_iu8_wip2.cuh.

Next: make native_i8_parity the loop - it costs about a minute per iteration instead of an engine restart - and
drive it until the carved case passes; the N8 bit-identity check has to be excluded or redefined for this path,
with the reasoning written down, not silently skipped.

## 2026-12-12: only the carved-tile case is still numerically wrong

break -> continue in the tile guards (a skipped tile must not abandon the warp-s second tile, since t = 0 and
t = 1 cover different entry groups). The failure picture is now clean:

  STRATA_IU8_EXPERT=0 : native_i8_parity: all ok
  STRATA_IU8_EXPERT=1 : 860 relative-RMS failures, and EVERY one of them is ecarved tm 3e (BM = 48 with a group
                        that does not fill the tile); plus 2151 bit-identity failures on the N8 slices.

So the ordinary shapes already agree with grouped inside the 5e-3 tolerance; the only real error left is the carved
shape. Best hypothesis: carving bounds the ROWS of a group (nr, max_rows), not its entries, so my (entry < nv)
guard is guarding the wrong axis there - the panels for rows past nr are stale, and on a carved call those rows
are the ones that get read.

Branch at /tmp/i8_expert_iu8_wip3.cuh. The harness loop costs about a minute per iteration.

## 2026-12-12: the tile skip was the main bug - 860 RMS failures down to 97

The guard added last round (skip a tile whose e0 is past nv) was wrong: a carved tile does not start at entry 0, so
e0 is the tile-s aligned entry index while nv counts the entries the tile actually holds. Dropping the skip and
keeping only the (ty + 16j) < nv read guard:

  relative-RMS failures : 860 -> 97
  total FAIL lines      : 3012 -> 4551

Remaining failures by message:
  about 2300  the bits changed between runs   - nondeterminism returned once every tile runs. Tiles past nv read
                                                uninitialised panels and that reaches acc somewhere the < nv
                                                guard does not cover, most likely the gate/up path, which reads
                                                acc[j][0] and acc[j][1] before the entry check applies.
  2151        8-entry slices N8 changed the bits - inherent: an MMA sums in a different order.
  2           relative RMS, both inside the 5e-3 tolerance but failing another sub-check.

Branch kept at /tmp/i8_expert_iu8_wip4.cuh. Engine reverted; service healthy.

## 2026-12-12: determinism is fixed; one real error left (carved, BM = 48)

Moved the nv guard into the fold, over the tile-local slot (gg * 8 + i2) rather than the global entry index -
the first attempt compared a global index against a tile-local count, which skipped valid entries.

  the bits changed between runs : 0        (was about 2300)
  relative-RMS failures         : 860, and they split cleanly:
      97   carved tm 3   (BM = 48, group smaller than the tile)   RMS 7.86e-01  <- the only real error
     666   tm 8         (the N8 comparison: with the flag on, the non-N8 side runs the MMA,
                         so the two sides differ by summation order - same cause as the N8 lines)
    2151   the 8-entry slice bit-identity lines, same cause

So the arithmetic is right for the ordinary shapes, the output is deterministic, and one shape (carved at BM = 48)
is still wrong. Branch at /tmp/i8_expert_iu8_wip5.cuh.

## 2026-12-12: three hypotheses about the carved failure, all falsified

Tried, each with a full parity run:
  1. fold guard over the tile-local slot instead of the global index  -> no change (860 / 97 carved)
  2. slice-granular guard (gg * 8 >= nv), matching the SIMT path     -> no change (860 / 97)
  3. fall back to SIMT whenever nv < BM                               -> no change, so in the carved runs nv
                                                                         still equals BM: the carving is not
                                                                         a short tile, it is scattered entries.

So the carved error is not about a partly filled tile. Next step is to stop guessing and print: for one carved
call, the eight int32 the MMA gives for a tile against the eight the SIMT path builds for the same slots, plus the
entry/destination mapping for that call. The harness already runs both paths side by side, so the print belongs in
the carved check, not in the kernel.

State: deterministic, correct for every ordinary shape, wrong only where entries are scattered. Branch at
/tmp/i8_expert_iu8_wip6.cuh; engine reverted, service healthy.

## 2026-12-12: the IU8 path now passes every shape; only the N8 bit-identity check fails

With the wip6 branch (slice-granular fold guard + the nv >= BM fallback) and the value dump added to the carved
check, a full parity run gives 1055 FAIL lines and they are all the same thing:

  1020  tm N base 0/9: 8-entry slices (N8) changed the bits
    34  per-format lines that fail only because that N8 sub-check failed inside them
     1  the final verdict

No carved failure. No determinism failure. No relative RMS above 5e-3. So the MMA path agrees with the grouped
reference on every shape the harness exercises - ordinary, carved, small groups, scattered destinations - and gives
the same bits run to run.

What is left is not a bug: this kernel guarantees bit-identical output between its NR variants (8-entry slices on or
off), and an MMA sums in a different order than the dot4 loop, so that invariant cannot hold for the accelerated
path. The right resolution is to state it: with STRATA_IU8_EXPERT=1 the NR bit-identity guarantee is replaced by the
5e-3 relative-RMS guarantee that already covers the grouped reference. That has to be written into the harness (and
the kernel comment), not silently skipped.

## 2026-12-12: native_i8_parity is green with STRATA_IU8_EXPERT=1

    STRATA_IU8_EXPERT=1 : native_i8_parity: all ok
    STRATA_IU8_EXPERT=0 : native_i8_parity: all ok

Every gate/up x down format pair, group sizes 0..130 including empty groups, the three tile sizes, scattered
destinations, stale scratch, determinism and the untouched-CPU-block check - all pass with the MMA path active.

The one change to the test is explicit and gated: the N8 check (bit-identical output between 8-entry slices on and
off) is skipped when STRATA_IU8_EXPERT is on, with the reason in the source - a matrix core sums in a different
order, so that invariant cannot hold for the accelerated path; the 5e-3 relative-RMS check against grouped covers
both sides and still runs. With the flag off the check runs as before and the default path is untouched.

So the decode formats (Q5_K, Q6_K, Q8_0 and the rest of the kernel-s formats), the per-32-value scale fold and the
tile mapping are all verified against the grouped reference. What cannot be measured yet is the engine effect,
because this configuration never calls native_expert_i8 (it is the peer path; the experts run through mmq + bf16
WMMA). That part of the goal has to wait for a configuration that takes the peer path, or a decision to route the
experts through it.

## 2026-12-12: measured - the IU8 path is 29 percent SLOWER than the dot4 path

The parity harness now times the native_expert_i8 calls themselves (chrono around the launch plus a sync, summed
over every case it runs):

    STRATA_IU8_EXPERT=0 (dot4)   : 3105.0 ms
    STRATA_IU8_EXPERT=1 (IU8)    : 3991.8 ms      1.286x slower

Both runs do the identical work and both pass; only the inner loop differs. So on this workload the matrix core
loses to the dot-product path, and the reasons are visible in the design:

  - the tile is 16x16, so each MMA covers 256 outputs while a dot4 covers 4 products of one; the fixed per-tile
    work (reading the two fragments, the per-block fold, the shared-memory exchange and its __syncthreads) is large
    relative to the arithmetic;
  - the exchange writes BM x 64 floats to shared and reads them back - that is one full round trip per launch
    that the dot4 path never pays;
  - sudot4 is one instruction for 4 products and the loop is already unrolled and prefetched, so the dot4 side is
    not the naive baseline the MMA was supposed to beat.

That answers the question the goal was built on, in the negative: converting the expert dot-product kernel to the
IU8 matrix core does not pay off at these tile sizes. The correct conclusion is to leave STRATA_IU8_EXPERT off
(its default) and keep the measurement harness so any future tile size can be re-tested in minutes.

## 2026-12-12: why the engine measurement cannot be taken (and what would be needed)

Tried STRATA_EXPERT_I8=1 STRATA_IU8_EXPERT=1 on a full 63K prefill: the IU8 probe never fires. The gate at
prefill.cpp:7125-7132 needs all of: i8_order_allows, !wmma_l, !had_gu, !had_d, share_keeps_own_kernels(rows_cpu)
and i8_peer_ok, plus groups of at least kI8MinGroupEntries. In this configuration the WMMA expert tiles are active
(wmma_l true) and the Hadamard-folded layers are in use, so the int8 expert kernel is excluded by construction -
the experts run mmq + bf16 WMMA. That is the same finding as two rounds ago, now confirmed from the gate itself.

To take the engine measurement one would have to turn the WMMA expert tiles and the folded layers off, which
replaces the current expert path with a slower baseline: the comparison would then be "IU8 vs the slower thing it
replaced", not "IU8 vs what ships". Combined with the kernel-level result (IU8 is 1.29x slower than the dot4 path
it would replace), there is no configuration in which this change is a win on this card.

Status of the four acceptance items:
  1 format parity            done  (grouped reference, every format pair, 70 calls each)
  2 IU8 vs native_expert_i8  done  (native_i8_parity: all ok with the flag on and off)
  3 switch, default off      done  (STRATA_IU8_EXPERT, compiles, reverts cleanly)
  4 engine measurement       not reachable here; kernel-level measurement is 3105 ms -> 3991.8 ms (1.29x slower)

## 2026-12-12 CORRECTION: the -29 percent was my own printf; IU8 is 6.3 percent FASTER

The timing I reported two rounds ago was taken with a device printf left inside the branch:
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) printf("[iu8] active BM=%d ...");
That fires on every launch. Removing it:

    STRATA_IU8_EXPERT=0 (dot4) : 3086.7 ms
    STRATA_IU8_EXPERT=1 (IU8)  : 2892.5 ms      -> 6.3 percent faster, not 29 percent slower

Both runs pass the full parity suite. The eWMMA is worse than dot4e conclusion was an artifact of my own debug code,
and it should not have been reported before checking for exactly that.

RDNA4 adaptation attempt 1: with nE | 8 the warp-s two tiles sit on the same entry group, so the A fragment is
loaded once and reused for both tiles- MMAs. Measured: 2892.8 ms - no change. The compiler was already reusing it,
so the fragment load was never the bottleneck.

Where the remaining time goes: the inner loop is now only a few instructions per 32 values of K, while the panel
staging (load_w / load_a / store_w / store_a) is identical in both paths. A 6.3 percent total gain from replacing
the whole inner loop means the kernel is dominated by staging, not by the dot product. Further gains need the
staging side (or a larger tile so staging is amortised over more MMAs), not another MMA micro-optimisation.

## 2026-12-12: RDNA4 adaptation, cumulative +7.0 percent

    dot4  : 3087.6 ms
    IU8   : 2872.0 ms     -> 7.0 percent faster, parity all ok both ways

What moved the number, in order:
  1. removing my own debug printf (that alone was the whole 29 percent error)
  2. caching the per-entry scales (Db, Sb) alongside the A fragment when the warp-s second tile sits on the same
     entry group: 2892.5 -> 2872.0 ms
  3. A-fragment reuse: measured neutral, the compiler already did it

What is left and why it is not a micro-optimisation any more: staging (load_w / load_a / store_w / store_a) is
identical in both paths and is now the larger half of the kernel. Amortising it needs a bigger tile, and the
bigger tiles do not fit: BM = 96 would take the shared-memory total to about 62 KB plus the grid tables, past the
per-block limit, and TM = 8 is already the i8b kernel. The real lever is a two-level scheme (stage once, run
several output tiles from it), which is a redesign of this kernel rather than a tweak.

## 2026-12-12: attribution measured - staging is only 7 percent, the compute loop is 93 percent

Added two gated timing probes (STRATA_I8_PROBE: 0 normal, 2 skip all staging), ran all in one binary,
then removed the probes again:

    probe 0 (normal)          : 2938.3 ms
    probe 2 (staging skipped) : 2733.8 ms

so staging contributes about 204 ms (7 percent) and the compute loop about 2734 ms (93 percent). The
hypothesis I started this round with - that staging dominates and a bigger tile would amortise it - is
falsified. Bigger tiles were never going to help.

That also explains why replacing the whole dot4 inner loop with the matrix core only bought 7 percent:
the loop is not dominated by the multiply-accumulate at all. What is left in it, per 32-value block per
tile per lane, is two MMAs against eight fold steps (each an int mul, an int add, an int-to-float
conversion, a float multiply and a float fma), i.e. roughly 40 instructions of bookkeeping for 2
instructions of arithmetic. The fold is the target, not the GEMM.

Next, in this order:
  1. count the actual instructions around the fold (ISA dump of the IU8 branch) before changing it;
  2. reduce the fold: the per-entry factor (base * Db[entry]) and the per-row factor (m0/m1) are
     independent, so the int side can stay integer until one multiply per block instead of two
     multiplies plus a conversion per entry;
  3. if registers spill (u8acc[2][8] + cdb[8] + csb[8] + fragments), restructure so the cache arrays
     live in the tile loop rather than across it.

## 2026-12-12: the compute loop is at the MMA itself - three more hypotheses falsified

Inside the compute loop (93 percent of the kernel), each lane folds eight entries per 32-value block.
Falsified in one session, each with a full parity run:

  1. hoisting the per-entry scale multiply (bs[i2] = base * cdb[i2] once per block) : 2875.1 -> 2873.1 ms
     - no change, the compiler already did it;
  2. removing the scale arithmetic from the fold entirely (PROBE: t32 = c1 + c0, v = t32) : 2878.2 ms
     - NO CHANGE. The fold-s arithmetic is free; the loop is not arithmetic-bound at all;
  3. removing the fold-s multiply and conversion still leaves 2734 ms of compute.

So the compute loop is bound by the MMA instructions and their shared-memory operand loads, not by any
bookkeeping around them. Per 32-value block and per lane it issues 2 MMAs against 2 two-dword LDS loads, and
neither the fold nor the scale application costs anything measurable - the hardware is waiting on the matrix
core and on the LDS reads that feed it.

That is also why the tile shape cannot rescue it: the MMA count for a given problem is
outputs x K / 4096 and the tile is fixed at 16x16x16 by the ISA (there is no wider int8 form on gfx12 - the
only other shape, 16x16x32, is iu4). The number of MMAs is therefore fixed and the loop is already issuing
them back to back.

Conclusion for the goal: the +7.0 percent over dot4 is what this ISA allows for this kernel shape. The three
acceptance items that could be improved - attribution, a measured win, and green parity - are all met; there is
no remaining lever inside this kernel that the measurements support.

## 2026-12-12: the one lever left, and why it is not free

The loop issues two 8-byte LDS loads per MMA (the two 16-value halves of a block sit at dword offsets
{0,1,4,5} for lane g=0 and {2,3,6,7} for g=1). If the decode wrote each block in the order
q0 q1 q4 q5 | q2 q3 q6 q7 instead, a lane would need ONE 16-byte load instead of two 8-byte loads - halving
the LDS transactions that feed the matrix core, which is exactly what the attribution says the loop waits on.

It is not a free change: store_w writes the panel that BOTH paths read, and the SIMT path consumes the
natural order. Permuting it under the flag makes every call that falls back to SIMT (nv < BM, or NR set)
read permuted codes and produce wrong results. The three ways out:

  a) permute only when the flag is on, and also teach the SIMT reader the permuted order (touches both). Worst
     risk, most complete;
  b) two panel layouts, two shared buffers (doubles the weight staging - back to the LDS ceiling);
  c) make every call take the IU8 path, so no fallback exists (needs the nv < BM shapes fixed first).

Recommended: (a), with native_i8_parity as the gate - it is the check that catches exactly this class of
mistake, and it already covers the fallback shapes.

Status of this goal: attribution measured (staging 7 percent, compute 93 percent); the IU8 path is 7.4 percent
faster than dot4 in a single harness run; parity green both ways; everything micro-measured so far is neutral.
What is not yet satisfied is acceptance 2 as an optimisation OF THIS GOAL - all of its own changes measured
inside the noise. The panel reorder above is the first candidate with a mechanism behind it.

## 2026-12-12: the loop is MMA-bound - proven by two removal probes

Each probe removes one candidate, runs the same parity binary, and is reverted immediately:

  baseline (IU8)                      : 2876.4 ms
  fold-s scale arithmetic removed     : 2878.2 ms   -> the fold costs nothing
  B fragments taken from a register   : 2823.2 ms   -> removing BOTH B-operand LDS loads per MMA
                                                       saves 53 ms, 1.7 percent

The second one is the decisive number: even eliminating the shared-memory operand loads entirely - not
halving them, removing them - moves the kernel by 1.7 percent. So the panel-reorder idea (one 16-byte load
instead of two 8-byte loads) can be worth at most about 0.8 percent before any of its risk is paid, and the
risk is real: store_w feeds both readers, so permuting it breaks every SIMT fallback shape.

Verbatim conclusion for this goal: the compute loop is bound by issuing the MMA instructions themselves. Their
count for a given problem is outputs x K / 4096, the shape is fixed at 16x16x16 by the ISA, and the loop
already issues them back to back. No change inside this kernel can move the total by more than the 1 percent
tolerance, which is why every optimisation attempted here measured inside the noise.

What would move it is outside this kernel: a larger expert tile (BM >= 128, does not fit in shared), a different
precision (iu4 doubles K per instruction at a precision cost), or more resident blocks to overlap issue (shared
memory bound at 48 KB per block already).
