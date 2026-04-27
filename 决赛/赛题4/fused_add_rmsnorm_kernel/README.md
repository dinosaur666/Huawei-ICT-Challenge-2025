# Triton Fused Add RMSNorm on Ascend NPU

## 1. 项目概览

本目录提供 `fused_add_rmsnorm` 在 Ascend NPU 上的 Triton 原型实现、正确性脚本、单 case 精度评估脚本以及性能测试脚本。

算子语义与 FlashInfer 对齐：

1. `residual += input`
2. 对更新后的 `residual` 做 RMSNorm
3. 将归一化结果写回 `input`

对应公式：

```text
residual[i, j] = residual[i, j] + input[i, j]
input[i, j] = residual[i, j] * rsqrt(mean(residual[i, :]^2) + eps) * weight[j]
```

当前目录定位是“实验原型 + 调优记录”，不是通用安装包目录。

## 2. 目录说明

| 文件 | 说明 |
|---|---|
| [kernel.py](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/kernel.py) | Triton kernel、PyTorch baseline 和 reference 实现 |
| [test_correctness.py](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/test_correctness.py) | 基础正确性测试 |
| [profile_case.py](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/profile_case.py) | 统一性能压测入口 |
| [performance_eval.md](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/performance_eval.md) | Triton 多轮性能评估总结 |
| [result.csv](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/result.csv) | 结构化性能结果 |
| [reslut.md](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/reslut.md) | `result.csv` 的 Markdown 表格版 |
| [triton_single_case_precision_eval.py](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/triton_single_case_precision_eval.py) | 单 case 精度评估脚本 |
| [triton_single_case_precision_report.md](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/triton_single_case_precision_report.md) | 单 case 精度报告 |

## 3. 实现说明

当前 Triton 实现的核心特点：

- 融合完成 `add + rmsnorm + 双原地回写`，避免拆成多个小算子。
- 计算路径统一在 `fp32` 中完成平方和归约与 `rsqrt`，最后再写回目标 dtype。
- 针对 hidden size 做 `ROWS_PER_PROGRAM` 分档：
  - `hidden <= 1024` 使用 `8 rows/program`
  - `hidden <= 2048` 使用 `4 rows/program`
  - `hidden <= 4096` 使用 `2 rows/program`
  - 更大 hidden 使用 `1 row/program`

这些分档逻辑定义在 [kernel.py](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/kernel.py)。

## 4. 相比最基础版本的优化点

本实验一共保留了 3 个具有代表性的 Triton 阶段：

| 版本 | 关键优化 |
|---|---|
| `triton` | 基础 fused kernel，单 program 处理较少行 |
| `triton_optimized_v1` | 针对 `hidden<=1024` 引入 `4 rows/program` 的多行并行 |
| `triton_optimized_v2` | 将 `hidden<=1024` 进一步提升到 `8 rows/program`，提高 steady-state 工作密度 |

已经落地的主要优化包括：

- 多行 program 映射：不是一行一个 program，而是按 hidden size 分档让一个 program 处理多行。
- 保持 fused two-pass 语义：在一个 kernel 内同时完成 `residual += input` 和 `RMSNorm`。
- 保持 `fp32 reduction`：不牺牲数值稳定性来换吞吐。
- 针对目标 case `(256,1024,float16)` 做 steady-state 特化。

## 5. 性能结果

当前最重要的目标配置是：

- `shape = (256, 1024)`
- `dtype = float16`
- `hardware = Ascend 910B1`
- `measurement = msprof`
- `warmup = 5`
- `active = 20`

### 5.1 函数级结果

| Backend | Avg Time (us) | 相对 torch |
|---|---:|---:|
| `torch` | `102.61248` | `1.00x` |
| `triton` | `21.09964` | `4.86x` |
| `triton_optimized_v1` | `7.89536` | `13.00x` |
| `triton_optimized_v2` | `5.32332` | `19.28x` |

数据来源见 [result.csv](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/result.csv)。

### 5.2 当前最优结果

- 当前最优版本是 `triton_optimized_v2`
- 函数级平均耗时：`5.32332 us`
- 算子级 `Task Duration`：`5.620112 us`

### 5.3 性能提升总结

- `triton_optimized_v2` 相比 `torch baseline` 提升约 `19.28x`
- `triton_optimized_v2` 相比基础 `triton` 提升约 `3.96x`
- `triton_optimized_v2` 相比 `triton_optimized_v1` 进一步下降到 `5.323 us`

更多分析见 [performance_eval.md](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/performance_eval.md)。

## 6. 精度结果

### 6.1 基础正确性

[test_correctness.py](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/test_correctness.py) 覆盖了以下基础 case：

- `(1, 16)`
- `(19, 1024)`
- `(19, 1024)` sliced 输入
- `(256, 1024)`

并同时对比：

- `torch_fused_add_rmsnorm`
- `fused_add_rmsnorm` Triton 实现
- `reference_fused_add_rmsnorm`

### 6.2 正式单 case 精度评估

当前正式记录的精度报告只针对用户指定的单一目标 case：

- `shape = [256, 1024]`
- `dtype = float16`

采用的判定口径与 `ascendc-operator-precision-eval` 一致：

- `MERE < 9.765625e-04`
- `MARE < 9.765625e-03`

该 case 的结果为：

| 指标 | 值 |
|---|---:|
| `MERE` | `2.993750e-08` |
| `MARE` | `9.337066e-04` |
| `MaxAbsErr` | `1.953125e-03` |
| 结论 | `PASS` |

对应报告见 [triton_single_case_precision_report.md](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/triton_single_case_precision_report.md)。

### 6.3 精度结论

- 目标单 case `float16 + [256,1024]` 已通过正式阈值
- `input` 路径存在有限误差，但仍在阈值内
- `residual` 路径与 reference 完全一致

## 7. 运行环境指导

### 7.1 基本要求

- Ascend NPU 环境已安装并可用
- 已安装 `torch`
- 已安装 `torch_npu`
- 已安装 Triton for Ascend 相关依赖

### 7.2 环境加载

运行前建议先加载 Ascend 工具链环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 7.3 环境自检

可用以下命令确认 Python 侧依赖是否正常：

```bash
python3 -c "import torch, torch_npu, triton; print(torch.npu.is_available())"
```

如果输出 `True`，说明 NPU 环境已基本可用于本实验。

## 8. 运行命令

### 8.1 运行基础正确性测试

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
python3 test_correctness.py
```

### 8.2 运行单 case 精度评估

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
python3 triton_single_case_precision_eval.py
```

### 8.3 运行简单性能压测

Triton 路径：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
python3 profile_case.py --backend triton --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20
```

Torch baseline：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
python3 profile_case.py --backend torch --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20
```

### 8.4 使用 msprof 采集性能

Triton：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
msprof --application="python3 profile_case.py --backend triton --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20" --output=msprof_triton
```

Torch：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
msprof --application="python3 profile_case.py --backend torch --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20" --output=msprof_torch
```

算子级 Triton 采集：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm
msprof op --kernel-name=fused_add_rmsnorm_kernel --output=msprof_op_triton --aic-metrics=Default \
  python3 profile_case.py --backend triton --batch-size 256 --hidden-size 1024 --dtype float16 --warmup 5 --active 20
```

## 9. 当前结论

- Triton 原型已经在 Ascend NPU 上完成目标算子功能闭环
- `float16 + (256,1024)` 是当前最稳定、最核心的目标配置
- 当前最优性能为 `5.32332 us`
- 当前该目标配置的单 case 精度结论为 `PASS`

如果后续只围绕这个目标 case 继续工作，本目录已经具备：

- 实现
- 正确性脚本
- 单 case 精度评估
- 性能测试与 profiler 复现命令
