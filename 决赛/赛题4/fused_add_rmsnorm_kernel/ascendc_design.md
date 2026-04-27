# `fused_add_rmsnorm` AscendC 设计文档
## 1. 目标与范围
- 对外语义与 FlashInfer 一致：先 `residual += input`，再对更新后的 `residual` 做 RMSNorm，并把结果原地写回 `input`
- v1 主目标是当前热点形状：`shape=(256, 1024), dtype=float16`
- 当前对比上下文：`torch baseline = 102.61248 us`，`triton_optimized_v2 = 5.32332 us`
- v1 聚焦 contiguous fast path、FP32 reduction、weight 复用、UB 行组缓存

## 2. 算子接口
```cpp
void fused_add_rmsnorm(
    at::Tensor input,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps = 1e-6);
```

```text
residual[i, j] = residual[i, j] + input[i, j]
input[i, j] = residual[i, j] * rsqrt(mean(residual[i, :]^2) + eps) * weight[j]
```

| 参数名 | 类型 | 输入/输出 | 支持类型 | 说明 | 约束 |
|---|---|---|---|---|---|
| `input` | `at::Tensor` | 输入+输出 | `float16`/`bfloat16`/`float32` | 归一化输出原地写回 | 2D，`[batch, hidden]`，最后一维连续 |
| `residual` | `at::Tensor` | 输入+输出 | `float16`/`bfloat16`/`float32` | 更新后的 residual 原地写回 | 与 `input` 同 shape，同样连续 |
| `weight` | `at::Tensor` | 输入 | `float16`/`bfloat16`/`float32` | RMSNorm 权重 | 1D，`[hidden]`，连续 |
| `eps` | `double` | 输入 | `float` | 数值稳定项 | `eps > 0` |

- v1 必做：同 dtype、最后一维连续、`float16` 正式支持
- v1 保留的 dtype 分派：`bfloat16`、`float32`
- v1 不做：任意 stride 泛化、hidden 维跨核归约

## 3. 计算逻辑
- 选择实现路径：`AscendC Kernel`
- 原因：这是典型 vector + reduction 融合算子，不涉及 GEMM/Cube，适合 AI Core 的 UB 缓存和向量指令
- v1 主思路：
  - 按 `batch` 维切到不同 AI Core，每个 Core 处理若干完整行
  - `weight` 每个 Core 只加载一次到 UB，并转成 FP32 复用
  - UB 中按 `row-group` 缓存多行
  - 先做 `input + residual` 与平方和归约，再做归一化与乘 `weight`
  - 更新后的 `residual` 与新的 `input` 都原地回写

### 3.1 AscendC API 伪代码
```cpp
DataCopy(weightLocal, weightGm, hiddenSizeAligned);
Cast(weightFp32, weightLocal, CAST_NONE, hiddenSize);
for (rowGroupStart = coreRowStart; rowGroupStart < coreRowEnd; rowGroupStart += rowsPerTile) {
    rowsThisTile = min(rowsPerTile, coreRowEnd - rowGroupStart);
    DataCopy(xLocal, xGm + rowGroupStart * hiddenSize, rowsThisTile * hiddenSizeAligned);
    DataCopy(residualLocal, residualGm + rowGroupStart * hiddenSize, rowsThisTile * hiddenSizeAligned);
    for (r = 0; r < rowsThisTile; ++r) {
        Cast(sumFp32[r], xLocal[r], CAST_NONE, hiddenSize);
        Cast(tmpFp32[r], residualLocal[r], CAST_NONE, hiddenSize);
        Add(sumFp32[r], sumFp32[r], tmpFp32[r], hiddenSize);
        Mul(tmpFp32[r], sumFp32[r], sumFp32[r], hiddenSize);
        ReduceSum(squareSum[r], tmpFp32[r], hiddenSize);
        Muls(squareSum[r], squareSum[r], 1.0f / hiddenSize, 1);
        Adds(squareSum[r], squareSum[r], eps, 1);
        Rsqrt(invRms[r], squareSum[r], 1);
        Cast(residualOut[r], sumFp32[r], CAST_RINT, hiddenSize);
        DataCopy(residualGm + (rowGroupStart + r) * hiddenSize, residualOut[r], hiddenSize);
        Mul(tmpFp32[r], sumFp32[r], weightFp32, hiddenSize);
        Muls(tmpFp32[r], tmpFp32[r], invRms[r], hiddenSize);
        Cast(inputOut[r], tmpFp32[r], CAST_RINT, hiddenSize);
        DataCopy(xGm + (rowGroupStart + r) * hiddenSize, inputOut[r], hiddenSize);
    }
}
```

## 4. Tiling 策略
### 4.1 Tiling 参数结构体
```cpp
struct FusedAddRmsNormTilingData {
    int64_t batchSize;
    int64_t hiddenSize;
    int64_t hiddenSizeAligned;
    int64_t dtypeSize;
    int64_t usedCoreNum;
    int64_t formerNum;
    int64_t formerRows;
    int64_t tailNum;
    int64_t tailRows;
    int64_t rowsPerTileCap;
    int64_t ubRowsPerTile;
    int64_t rowsPerTile;
    int64_t rowWorkingSetBytes;
    int64_t weightReserveBytes;
    int64_t reduceScratchBytes;
    int64_t enableFullRowCache;
};
```

### 4.2 Block 级 Tiling：按行切核
- v1 不拆行；每一整行由同一个 Core 独立完成归约，避免跨核同步和额外 workspace

```cpp
usedCoreNum = min(batchSize, CORE_NUM);
formerNum = batchSize % usedCoreNum;
if (formerNum == 0) formerNum = usedCoreNum;
tailNum = usedCoreNum - formerNum;
formerRows = (batchSize + usedCoreNum - 1) / usedCoreNum;
tailRows = batchSize / usedCoreNum;
```

| `(256,1024)` 参数 | 值 |
|---|---|
| `CORE_NUM` | `40` |
| `usedCoreNum` | `40` |
| `formerNum` | `16` |
| `formerRows` | `7` |
| `tailNum` | `24` |
| `tailRows` | `6` |

说明：16 个 Core 处理 7 行，24 个 Core 处理 6 行；每个 Core 的行段在 GM 中连续。

### 4.3 UB 级 Tiling：按 row-group 缓存整行
```cpp
constexpr int64_t UB_ALIGN_BYTES = 32;
constexpr int64_t REDUCE_SCRATCH_BYTES = 256;
constexpr int64_t FP32_WEIGHT_BYTES_PER_ELEM = 4;
constexpr int64_t ROW_WORKING_BYTES_PER_ELEM = 16;
```

- `weight` 在每个 Core 内只加载一次，并以 FP32 常驻 UB
- `row-group` 中的每一行完整驻留 UB，不拆 hidden tile
- `ROW_WORKING_BYTES_PER_ELEM = 16`
  - `float16/bfloat16` 时对应 `xLocal + residualLocal + sumFp32 + tmpFp32 + residualOut + inputOut`
  - `float32` 时作为保守上界统一 tiling

```cpp
alignElements = UB_ALIGN_BYTES / dtypeSize;
hiddenSizeAligned = align_up(hiddenSize, alignElements);
weightReserveBytes = hiddenSizeAligned * FP32_WEIGHT_BYTES_PER_ELEM;
rowWorkingSetBytes = hiddenSizeAligned * ROW_WORKING_BYTES_PER_ELEM;
ubRowsPerTile =
    (UB_SIZE_LIMIT - weightReserveBytes - REDUCE_SCRATCH_BYTES) / rowWorkingSetBytes;
rowsPerTileCap =
    hiddenSize <= 1024 ? 8 :
    hiddenSize <= 2048 ? 4 :
    hiddenSize <= 4096 ? 2 : 1;
rowsPerTile = max<int64_t>(1, min(rowsPerTileCap, ubRowsPerTile));
enableFullRowCache = (ubRowsPerTile >= 1);
```

| `(256,1024,float16)` 参数 | 计算 | 值 |
|---|---|---|
| `alignElements` | `32 / 2` | `16` |
| `hiddenSizeAligned` | `align_up(1024, 16)` | `1024` |
| `weightReserveBytes` | `1024 * 4` | `4096 B` |
| `rowWorkingSetBytes` | `1024 * 16` | `16384 B` |
| `ubRowsPerTile` | `(196608 - 4096 - 256) / 16384` | `11` |
| `rowsPerTileCap` | `hidden<=1024` | `8` |
| `rowsPerTile` | `min(8, 11)` | `8` |

这与当前 Triton 最优版在 `hidden<=1024` 选择 `8 rows/program` 的 steady-state 结论一致。

### 4.4 UB 分配表
| Buffer 名称 | 大小 | 用途 |
|---|---|---|
| `weightFp32` | `hiddenSizeAligned * 4` | 每个 Core 复用的归一化权重 |
| `squareSum/invRms scratch` | `256 B` | 每个 row-group 的标量归约结果 |
| `xLocal` | `rowsPerTile * hiddenSizeAligned * dtypeSize` | 输入缓存 |
| `residualLocal` | `rowsPerTile * hiddenSizeAligned * dtypeSize` | residual 缓存 |
| `sumFp32` | `rowsPerTile * hiddenSizeAligned * 4` | `x + residual` 的 FP32 常驻结果 |
| `tmpFp32` | `rowsPerTile * hiddenSizeAligned * 4` | 平方/归一化中间结果 |
| `residualOut` | `rowsPerTile * hiddenSizeAligned * dtypeSize` | residual 回写缓存 |
| `inputOut` | `rowsPerTile * hiddenSizeAligned * dtypeSize` | output 回写缓存 |

```text
totalUbBytes = weightReserveBytes + rowsPerTile * rowWorkingSetBytes + REDUCE_SCRATCH_BYTES
```

对 `(256,1024,float16)`：
- `totalUbBytes = 4096 + 8 * 16384 + 256 = 135424 B`
- 约占 `192 KB` 的 `68.9%`
- 结论：v1 可安全采用“整行缓存 + 8 行一组”

### 4.5 超大 hidden 的保底策略
- 当 `ubRowsPerTile < 1` 时，说明单行完整缓存也放不下 UB
- 预留 `streaming_hidden_tile` 备用路径：
  - pass1 分 hidden tile 累加平方和，并把更新后的 `residual` 写回 GM
  - pass2 重新读取 `residual`，按 tile 完成 `weight` 乘法和输出
- 该路径不进入当前 `(256,1024)` 的 v1 主实现

## 5. Workspace 与优化点
- v1 主路径算法级 workspace：`0`
- 仅需要 tiling data 与框架侧基础 launch 元数据
- 如果后续实现 `streaming_hidden_tile + 跨核归约`，workspace 预留为 `usedCoreNum * sizeof(float)` 或更高

| 优化点 | v1 是否采用 | 作用 |
|---|---|---|
| fused two-pass 原地更新 | 是 | 减少 GM 往返和 launch 次数 |
| FP32 reduction | 是 | 保证 RMS 归约精度 |
| weight 每核只加载一次 | 是 | 降低重复 GM 访问 |
| full-row UB cache | 是 | 避免第二遍再读 `input`/`residual` |
| rows-per-tile 分档 | 是 | 对齐当前 Triton 最优 steady-state |
| contiguous fast path | 是 | 保持顺序访存和向量化 |
| 通用 stride 路径 | 否 | 不稀释热路径复杂度 |
| hidden 维跨核归约 | 否 | 留到大 hidden size 扩展 |

当前阶段的性能目标：
- P0：精度与 `reference_fused_add_rmsnorm` 完全一致
- P0：稳定优于当前 `torch baseline`
- P1：在 `(256,1024,float16)` 下尽量逼近当前 `triton_optimized_v2`

## 6. Kernel 实现要点与检查清单
### 6.1 核内执行流程
1. 根据 `blockIdx` 计算当前 Core 的 `coreRowStart` 和 `coreRows`
2. 把 `weight` 读入 UB，并转换为 FP32
3. 以 `rowsPerTile` 为单位循环处理行组
4. 对每一行先做 `sumFp32 = input + residual` 和 `sumFp32^2` 归约
5. 先把 `sumFp32` cast 回原 dtype，写回 `residual`
6. 再执行 `sumFp32 * weightFp32 * inv_rms`，cast 后写回 `input`

### 6.2 尾块与精度路径
- `batch` 尾块：最后一个 row-group 使用 `rowsThisTile`
- `hidden` 尾块：`hiddenSizeAligned` 只用于搬运和 buffer 对齐，计算与回写使用真实 `hiddenSize`
- `weight` 尾块：与 `hidden` 共用同一 mask

| 输入类型 | 载入类型 | 计算类型 | 写回类型 |
|---|---|---|---|
| `float16` | `half` | `float` | `half` |
| `bfloat16` | `bfloat16_t` | `float` | `bfloat16_t` |
| `float32` | `float` | `float` | `float` |

### 6.3 实现检查清单
- [ ] 校验 `input/residual` 是 2D，`weight` 是 1D
- [ ] 校验三者 dtype 一致且最后一维连续
- [ ] 计算 `formerNum/formerRows/tailNum/tailRows`
- [ ] 计算 `hiddenSizeAligned`、`rowsPerTileCap`、`rowsPerTile`
- [ ] 当 `enableFullRowCache=0` 时显式报错或切到预留 fallback
- [ ] `weight` 每 Core 只加载一次
- [ ] `residual` 回写必须发生在 `sumFp32` 被覆盖之前
- [ ] 对所有 dtype 固定走 FP32 reduction
- [ ] `rowsPerTile` 支持 `8/4/2/1`
- [ ] `rowsThisTile < rowsPerTile` 的尾 tile 不能越界
- [ ] 与 [`kernel.py`](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/kernel.py) 中 `reference_fused_add_rmsnorm` 对齐
- [ ] 优先验证 `(256,1024)`、`(256,2048)`、`(37,1024)`、`(1,1024)`
- [ ] dtype 至少覆盖 `float16`，再补 `bfloat16` / `float32`
- [ ] 性能对照使用 [`result.csv`](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/result.csv) 与 [`performance_eval.md`](/root/caiyiwen/flashinfer/experiments/ascend/fused_add_rmsnorm/performance_eval.md)
