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
