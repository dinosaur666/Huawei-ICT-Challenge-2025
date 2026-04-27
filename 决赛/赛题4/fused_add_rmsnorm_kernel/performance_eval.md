# Triton 性能评估总结

## 基本信息

| 项目 | 值 |
|------|-----|
| 算子名称 | `fused_add_rmsnorm_kernel` |
| 输入规模 | `shape=(256, 1024), dtype=float16` |
| 测试硬件 | Ascend 910B1 |
| 测量方法 | `msprof` + `msprof op` |
| 预热次数 | `warmup=5` |
| 采样次数 | `active=20` |

## 测试命令

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

msprof --application="python3 profile_case.py --backend torch --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20" --output=msprof_torch

msprof --application="python3 profile_case.py --backend triton --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20" --output=msprof_triton

msprof op --kernel-name=fused_add_rmsnorm_kernel --output=msprof_op_triton --aic-metrics=Default \
  python3 profile_case.py --backend triton --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20
```

## 性能指标

### 函数级对比

| 指标 | torch baseline | triton | triton_optimized_v1 | triton_optimized_v2 | 对比 |
|------|----------------|--------|---------------------|---------------------|------|
| 执行耗时 | `102.61248 us` | `21.10 us` | `7.895 us` | `5.323 us` | 最优版相对 torch `19.28x`，相对初版 triton `3.96x` |
| 热点占比 | 多个离散算子 | `87.995%` 时间集中在 `fused_add_rmsnorm_kernel` | `73.436%` 时间集中在 `fused_add_rmsnorm_kernel` | `63.161%` 时间集中在 `fused_add_rmsnorm_kernel` | 优化后单 kernel 占比持续下降，端到端开销继续被压缩 |

### 算子级指标

| 指标 | 初版 triton | 优化后 v1 | 优化后 v2 | 变化 |
|------|------------|------------|------------|------|
| 执行耗时 | `21.020420 us` | `8.000160 us` | `5.620112 us` | v2 相对初版 `3.74x` 改善，较 v1 再提升 |
| 内存带宽（GM->UB） | `2.3415 GB/s` | `5.6298 GB/s` | `8.9132 GB/s` | 持续提升 |
| 内存带宽（UB->GM） | `1.1708 GB/s` | `5.0043 GB/s` | `8.3889 GB/s` | 持续提升 |
| Cube 利用率 | `-` | `-` | `-` | 无变化，仍是 vector 算子 |
| Vector 利用率 | `10.2231%` | `23.6752%` | `31.9165%` | 从“明显偏低”提升到略高于 30% 关注线 |
| L2 Cache 总命中率 | `56.67%` | `27.94%` | `24.10%` | 下降 |
| Bank Conflict 比例 | `0.1991%` | `2.6414%` | `3.9970%` | 上升，但仍不是主矛盾 |
| Vector 等待比例 | `34.4188%` | `38.7775%` | `31.5920%` | v2 明显回落 |

## 瓶颈诊断

- **瓶颈类型**：优化前后都偏 `Latency-Bound`，但 v2 已显著提高工作密度、带宽利用率和 Vector 利用率
- **判断依据**：
  - v2 `Vector` 利用率提升到 `31.9165%`
  - v2 `GM->UB` 带宽利用率提升到 `4.0514%`
  - v2 `UB->GM` 带宽利用率提升到 `4.5101%`
  - v2 `Vector wait ratio` 回落到 `31.5920%`
  - 算术强度仍低，优化前 `AI ~= 0.918`，v1 `AI ~= 0.880`，v2 `AI ~= 0.877`
- **关键证据**：
  - `msprof op` 直接提示：
    - `MTE2 bandwidth utilization lower than 80% when active`
    - `MTE3 bandwidth utilization lower than 80% when active`
    - 初版/`v1` 仍有 `aivector compute usage lower than 20%`
    - `v2` 这条提示已消失
  - 优化前 `OpBasicInfo.csv`：`Task Duration(us)=21.020420`，`Block Dim=256`
  - `v1` `OpBasicInfo.csv`：`Task Duration(us)=8.000160`，`Block Dim=64`
  - `v2` `OpBasicInfo.csv`：`Task Duration(us)=5.620112`，`Block Dim=32`
  - `v2` `ArithmeticUtilization.csv`：`aiv_vec_ratio` 平均约 `0.3192`
  - `v2` `Memory.csv`：`GM_to_UB_bw_usage_rate(%)` 平均约 `4.0514`，`UB_to_GM_bw_usage_rate(%)` 平均约 `4.5101`
  - `v2` `ResourceConflictRatio.csv`：`aiv_vec_total_cflt_ratio` 平均约 `0.1126`

## 性能问题清单

| 优先级 | 问题 | 证据 | 优化方向 |
|--------|------|------|----------|
| P0 | MTE2/MTE3 带宽利用率仍明显偏低 | `v2` 下 `GM->UB≈4.05%`，`UB->GM≈4.51%`，profiler 仍提示低于 80% | 深挖访存组织、对齐和缓存复用，减少无效搬运 |
| P0 | 虽然 Vector 利用率已过 30%，但仍有继续提升空间 | `v2` `aiv_vec_ratio≈31.92%` | 继续优化 rows/block 映射，争取更高有效工作密度 |
| P1 | L2 命中率下降 | 从 `56.67%` 降到 `24.10%` | 继续优化数据局部性，避免多行 program 带来的缓存稀释 |
| P1 | 资源冲突仍在上升 | `aiv_vec_bank_cflt_ratio` 从约 `0.20%` 到 `4.00%` | 后续调优时关注 bank/group 冲突，避免收益被冲突抵消 |
| P2 | 仍然偏向 memory/latency 侧而非算力上限 | AI 仍低于 1，MTE 提示仍存在 | 如果再优化收益变小，再考虑 AscendC |

## 优化建议

1. **当前这版 `ROWS_PER_PROGRAM=8`（针对 `hidden<=1024`）应保留为主版本**  
   它已经把 kernel 从 `21.02 us` 压到 `5.62 us`，是目前最优实现。

2. **下一轮继续围绕访存与核内复用调**  
   当前最主要矛盾仍然是带宽利用率远低于硬件上限。下一轮优先继续减少无效搬运和提高连续访问效率。

3. **保持 FP32 reduction，不要为了吞吐牺牲精度**  
   当前瓶颈不是 FP32 reduction 本身。归约精度是正确性底线，不建议先拿掉。

4. **针对 `(256,1024)` 继续做 steady-state 特化，但保留泛化**  
   可以继续调 rows/block 的组合和 hidden size 分档逻辑，但不能破坏非对齐 shape 与现有 dtype 支持。

5. **Triton 仍值得再挖 1 轮；若收益开始低于 10%-15%，再转 AscendC**  
   现在 Triton 已经能稳定带来显著收益，还没到必须切 AscendC 的时点。

## 数据来源

- 函数级 torch：`msprof_torch/PROF_000001_20260417131908824_IKHRNCNDKGHJQRLA/mindstudio_profiler_output/op_statistic_20260417131919.csv`
- 函数级 triton：`msprof_triton/PROF_000001_20260417131944139_COALPLHOLCILIFCC/mindstudio_profiler_output/op_statistic_20260417131953.csv`
- 算子级 triton：`msprof_op_triton/OPPROF_20260417135011_XYDEJHHCFGJRSMDJ/`
- 函数级 triton_optimized_v1：`msprof_triton_opt2/PROF_000001_20260417140313987_NDHLOEPAECAGNHBB/mindstudio_profiler_output/op_statistic_20260417140324.csv`
- 算子级 triton_optimized_v1：`msprof_op_triton_opt2/OPPROF_20260417140302_VMOPJIWXGCQATEQJ/`
- 函数级 triton_optimized_v2：`msprof_triton_opt3/PROF_000001_20260417141140790_ACEOKKMRKDKIKFEA/mindstudio_profiler_output/op_statistic_20260417141149.csv`
- 算子级 triton_optimized_v2：`msprof_op_triton_opt3/OPPROF_20260417141251_NQTKMEKKKLRWZITK/`
