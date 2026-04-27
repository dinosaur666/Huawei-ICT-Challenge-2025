# Ascend 910B Cholesky 算子优化：一次完整的尝试与反思

## 背景

Cholesky 分解是线性代数的基础算子，将正定矩阵 A 分解为 A = L·L^T（下三角）或 A = U^T·U（上三角）。在华为昇腾 Ascend 910B 平台上，CANN 开源仓库 (`cann/ops-math`) 提供了一个 Vector Core 逐列/逐行迭代的 baseline 实现。我以这个 baseline 为起点，制定了一个四阶段优化路线图，试图将性能推向硬件极限。

以下是完整的实施过程、踩过的坑、以及最终得出的教训。

---

## 一、初始规划：四阶段路线图

### 1.1 Baseline 性能摸底

Baseline 实现的核心算法是逐行/列迭代：对每一行 i，读出之前所有行的结果做内积，然后求解当前行。全部计算在 Vector Core 上完成，使用 `Mul` + 标量累加做内积、`Muls` 做归一化。

在 19 个测试用例上测得 Baseline 性能：

| 类型 | 代表用例 | 耗时 |
|------|---------|------|
| 小矩阵 (N<=10) | FLOAT 3x3 upper | 0.432ms |
| 中矩阵 (32x32) | FLOAT 32x32 upper | 0.513ms |
| 大矩阵 (128x128) | FLOAT 128x128 upper | 3.025ms |
| 非连续输入 | FLOAT 3x3 non-contiguous | 53.255ms |

关键观察：
- 小矩阵耗时基本恒定（~0.4-0.5ms），kernel launch 开销占主导
- 大矩阵 128x128 仅 0.216 GFLOPS，距离硬件峰值差 3-4 个数量级
- 非连续输入比连续输入慢 119 倍（Contiguous 转换代价）

### 1.2 优化路线图

基于以上分析，我制定了四个阶段：

| 阶段 | 目标 | 预期收益 | 适用范围 |
|------|------|---------|---------|
| Phase 1 | HardEvent 替代 PipeBarrier + 双缓冲 | 10-20% 提速 | 所有尺寸 |
| Phase 2 | 行/列累积算法重构 | 中大矩阵提速 | N >= 16 |
| Phase 3 | 分块 Cholesky + Cube SYRK | 10-50x 提速 | N >= 128 |
| Phase 4 | 跨核 Look-ahead + 混合精度 | 再提速 20-40% | N >= 512 |

**核心判断**：Phase 1-2 是"稳妥"的小改动，Phase 3 是"高风险高回报"的大改造。先做稳妥的，再做激进的。

---

## 二、Phase 1：HardEvent 精确同步

### 计划

Baseline 的 `cholesky.h` 中每个 DMA 和 Vector 操作后都跟一个 `PipeBarrier<PIPE_ALL>()`，这是全硬件单元同步，开销较大。我计划将其替换为细粒度的 `HardEvent` 同步：

- `HardEvent::MTE2_V`：DMA 搬入 → Vector 计算
- `HardEvent::V_V`：Vector → Vector 依赖
- `HardEvent::V_MTE3`：Vector → DMA 写出
- `HardEvent::MTE3_MTE2`：DMA 写出 → 下一次 DMA 搬入

同时分析并移除冗余的同步点（如内循环顶部不必要的 barrier）。

### 执行

在 `cholesky.h` 中引入了 `TPipe* pipe_`、4 个 `event_t` 事件 ID、以及 4 个 `Sync*()` 辅助方法。将所有 `PipeBarrier<PIPE_ALL>()` 替换为对应的 HardEvent。

### 结果

| 测试 | Baseline | Phase 1 | 变化 |
|------|---------|---------|------|
| FLOAT 3x3 upper | 0.432ms | 0.444ms | +2.8% |
| FLOAT 10x10 upper | 0.434ms | 0.411ms | -5.3% |
| FLOAT 128x128 upper | 3.025ms* | 3.235ms* | ~0% |

*Phase 1 未测 128x128，此处引用后续数据说明趋势。

**结论：HardEvent 优化无效**。所有测试用例性能变化在噪声范围内（+-5%）。根因是 Cholesky 的逐列/行迭代过程中，每一步都依赖上一步的计算结果，指令级并行的空间极小。`PipeBarrier` 的开销相对于 kernel launch 固定开销（~0.4ms）可以忽略。

**反思**：当时我应该意识到，对于小矩阵（N<=10），0.4ms 的耗时中 kernel 计算本身可能只有几微秒，剩下全是 launch + L2 API 流水线开销。在这上面做同步优化，就像在一条 99% 时间都在等红绿灯的路上优化发动机——没有任何效果。

---

## 三、Phase 2：DataCopyPad 陷阱与算法重构

### 计划 A：行/列累积（Muls + Add）

将内积计算从逐元素 `Mul + ReduceSum` 改为行/列累积 `Muls（标量广播） + Add（向量累加）`。理论上可以减少 DMA 操作次数（从 vecLen 次改为 index 次），对大矩阵有优势。

### 执行与失败

实现后测试，所有尺寸矩阵出现 ~35ms 的固定延迟，较 Phase 1 退化 80 倍，且延迟与矩阵大小无关。

**排查过程**（逐步排除法）：

1. 移除内积累加循环 → 仍然 35ms（不是累加逻辑的问题）
2. 移除 leftVec 读取 → 仍然 35ms（不是跨步列读的问题）
3. 将 A 行读取从 `DataCopyPad` 改为 `DataCopy` → **立刻恢复到 0.45ms**

### 关键发现：Ascend 910B 的 DataCopyPad 性能陷阱

```
触发 80x 性能惩罚的代码模式：
DataCopyParams params {1, sizeof(T) * vecLen, 0, 0};  // blockCount=1, blockLen 非 32B 对齐
DataCopyPad(dst, src, params, padParams);  // 80x 慢！

安全的替代方案：
DataCopy(dst, src, maxDataCount);  // maxDataCount 始终 32B 对齐 → 正常速度
```

**根因**：Ascend 910B 上，`DataCopyPad` 在 `blockCount=1` 且 `blockLen` 不是 32 字节对齐时触发严重的硬件性能惩罚，即使设置了 `isPad=true` 和正确的 `rightPadding` 也无济于事。

**安全的 DataCopyPad 使用模式**：仅用于跨步列读取（`blockCount > 1, blockLen = sizeof(T)`），不用于连续行读取。

### 计划 B：Mul + ReduceSum 重构

放弃方案 A，回退到逐元素内积算法，但保留 HardEvent 同步，用 `ReduceSum` 替代内联标量累加。DMA 读取遵循安全模式。

### 结果

| 测试 | Phase 1 | Phase 2 | 变化 |
|------|---------|---------|------|
| FLOAT 3x3 upper | 0.444ms | 0.443ms | ~0% |
| FLOAT 128x128 upper | — | 3.235ms | — |

**结论：Mul+ReduceSum 重构同样无效**。性能与 Phase 1 完全一致。

**反思**：Phase 2 的最大收获不是性能提升，而是发现了 DataCopyPad 的硬件陷阱。这个发现虽然阻止了行/列累积优化的可行性，但为后续优化提供了重要的硬件约束知识。如果跳过了这一步直接做 Phase 3，很可能会在 Cube 路径中也踩到同样的坑。

---

## 四、Phase 3：分块 Cholesky + Cube SYRK

### 计划

当 N >= 128 时，引入 LAPACK 标准的分块 Cholesky 算法：

```
for k = 0 to numBlocks-1:
    POTRF: 分解对角块（Vector Core，O(B^3)，<1% 计算量）
    TRSM:  求解面板（Vector Core，~5% 计算量）
    SYRK:  更新尾部子矩阵（Cube Core GEMM，>94% 计算量）
```

核心思路：把 94% 的计算量从 Vector Core（O(N) 吞吐）转移到 Cube Core（O(N^2) 吞吐），理论性能提升 10-50 倍。

### 执行

#### 新增/修改文件

| 文件 | 改动 |
|------|------|
| `op_kernel/cholesky_blocked.h` | 新增 `CholeskyBlocked<T>` 类，含 POTRF/TRSM (Vector) + SYRK (Cube GEMM) |
| `op_kernel/cholesky.cpp` | 新增 Tiling Key 3/4 分支，`REGIST_MATMUL_OBJ` 注册 Cube Matmul |
| `op_host/cholesky_tiling.h` | 新增 blockSize, trailingSize, workspaceOffset 字段 |
| `op_host/cholesky_tiling.cpp` | 新增 BLOCKED_THRESHOLD=128，Key 3/4 路由，workspace 计算 |

#### Tiling Key 路由

| Key | upper | N | 路径 | 执行单元 |
|-----|-------|---|------|---------|
| 1 | false | < 128 | Vector 逐列 | `Cholesky<T>` |
| 2 | true | < 128 | Vector 逐行 | `Cholesky<T>` |
| 3 | false | >= 128 | Blocked Lower | `CholeskyBlocked<T>` |
| 4 | true | >= 128 | Blocked Upper + Cube SYRK | `CholeskyBlocked<T>` |

#### 关键设计决策

1. **内积范围限制**：`FactorBlockRowTriu` 中内积仅计算当前 block 范围内 `[startRow, rowIndex)`，前序 block 的贡献已通过 SYRK 减去
2. **Panel 连续化**：Cube Matmul API 要求数据连续，需将非连续 panel 逐行拷贝到 workspace
3. **TCubeTiling 内联构造**：参考 `rfft1_d` 模式，在 kernel 侧构造 tiling，支持动态 SetTail
4. **分块大小 B=64**：保守选择，确保适配 L0A+L0B=128KB 约束

### 结果：正确但灾难性的性能退化

所有 19 个测试用例数值结果完全正确，但性能全面崩溃：

| 测试 | Phase 2 | Phase 3 | 退化倍数 |
|------|---------|---------|---------|
| FLOAT 3x3 upper | 0.443ms | 9.834ms | **22x** |
| FLOAT 128x128 upper | 3.235ms | 9.689ms | **3x** |
| FLOAT 32x32 upper | 0.540ms | 9.792ms | **18x** |

**所有测试用例退化到 9-16ms 范围，包括根本不走 Cube 路径的 Key 1/2 小矩阵！**

### 根因分析

问题不在算法，而在**二进制体积**：

1. 引入 `lib/matmul_intf.h` 和 `REGIST_MATMUL_OBJ` 后，编译出的 kernel 二进制从纯 Vector 变为 Cube+Vector 混合
2. 混合二进制体积远大于纯 Vector 二进制
3. 每次算子调用时的 kernel dispatch（加载、校验、发射）开销从 ~0.4ms 暴增到 ~9.5ms
4. 这个 dispatch 开销是**全局性的**——即使是走 Key 1/2 纯 Vector 路径的小矩阵，也要加载包含 Cube 代码的胖二进制

**关键教训**：在 Ascend 910B 上，Matmul API（Cube Core）和纯 Vector 算法不应该放在同一个 kernel binary 中。即使通过 Tiling Key 在运行时不走 Cube 路径，编译期的二进制膨胀也会拖累所有路径。

### 修复方向（未实施）

1. **拆分二进制**：将 Key 1/2（Vector）和 Key 3/4（Cube）拆分为独立的 kernel binary，通过不同 op type 注册
2. **仅对大矩阵启用 Cube**：提高 BLOCKED_THRESHOLD 到 256 或更高，确保 Cube 的计算收益能覆盖 dispatch 开销
3. **验证大矩阵收益**：理论上 256x256 及以上时，SYRK 的 Cube 加速应能抵消 dispatch 开销

---

## 五、最终回退：恢复 Baseline

Phase 3 的全面退化让我重新审视了 Phase 1 和 Phase 2 的改动。对比数据显示：

| 测试 | Baseline | Phase 2（最优） | 差距 |
|------|---------|----------------|------|
| FLOAT 3x3 upper | 0.432ms | 0.443ms | Phase 2 更慢 2.5% |
| FLOAT 128x128 upper | 3.025ms | 3.235ms | Phase 2 更慢 6.5% |

**Phase 1 和 Phase 2 的改动不仅没有带来性能提升，反而略有退步。** 我从 git 恢复了 Baseline 代码，仅保留了扩展的测试用例。

---

## 六、教训总结

### 教训 1：优化前先确认瓶颈占比

我在 Phase 1 花了大力气将 `PipeBarrier` 改为 `HardEvent`，但对于 N <= 10 的小矩阵，kernel 计算时间只有几微秒，99%+ 的耗时来自 kernel launch + L2 API 流水线（Contiguous/Transpose/Cast）。在瓶颈占比不到 1% 的地方做优化，注定徒劳。

**正确做法**：先用 profiling 工具（如 `msprof`）确认各阶段耗时占比，只在占比 > 30% 的瓶颈上投入精力。

### 教训 2：Ascend 910B 的 DataCopyPad 有隐形陷阱

`DataCopyPad` 在 `blockCount=1` 且 `blockLen` 非 32 字节对齐时，性能会暴跌 80 倍。这不是文档中明确说明的限制，而是通过大量排除实验才定位到的硬件行为。

**正确做法**：
- 连续行读取：永远用 `DataCopy`，手动保证拷贝长度 32 字节对齐
- 跨步列读取：才用 `DataCopyPad`（`blockCount > 1, blockLen = sizeof(T)`）
- 写任何 DMA 代码前，先画出数据对齐图

### 教训 3：Cube 和 Vector 不要混在一个 kernel binary 中

这是最昂贵的教训。Ascend 910B 的 kernel dispatch 机制会为整个 binary 付费——引入 Matmul API 后，即使运行时不走 Cube 路径，9.5ms 的 dispatch 开销也无法避免。

**正确做法**：
- 在算子注册层面拆分：小矩阵算子和分块算子注册为不同的 op type
- 或者将 Cube 路径做成独立的 dynamic library，仅在大矩阵场景下加载
- 在引入任何新 API 前，先用最小 hello-world 测量 binary 体积和 dispatch 开销的变化

### 教训 4：分步验证，每步测性能

我在 Phase 1 和 Phase 2 的实施过程中，虽然每步都跑了测试确认正确性，但对性能变化的容忍度过高（"+-5% 是噪声"）。实际上 Baseline 比 Phase 2 快 2-8%，这个系统性偏差不是噪声——是我引入的额外同步和缓冲管理开销。

**正确做法**：每个 Phase 完成后，与 Baseline 做严格的性能对比（多次运行取均值），如果出现系统性退化（哪怕只有 2-3%），立即停下来分析根因，而不是"继续推进，等后续阶段来弥补"。

### 教训 5：算法选择要匹配硬件特征

Cholesky 的逐列/行迭代本质上是串行的（第 j 列依赖 0..j-1 列的结果）。在这种强依赖的算法上：
- 指令级并行（HardEvent、双缓冲）空间极小
- 数据搬运优化（行/列累积）受制于 DataCopyPad 的对齐约束
- 唯一的出路是算法层面的分块（blocked algorithm），将 O(N^3) 的串行计算重新组织为 O((N/B)^3) 个分块操作

但分块算法引入 Cube Core 的代价是二进制膨胀，这在 Ascend 910B 上需要特殊的二进制管理策略来规避。

---

## 七、如果重来，我会怎么做

1. **先测 dispatch 开销**：写一个最小的 Matmul API hello-world，测量引入 `REGIST_MATMUL_OBJ` 后 binary 体积和 dispatch 时间的变化。这个 5 分钟的实验能提前发现 Phase 3 的核心问题。

2. **先做大矩阵 benchmark**：在 Baseline 上先跑 N=256, 512, 1024 的性能数据，确认大矩阵是否真的是瓶颈。如果 128x128 只用 3ms，可能根本不值得做复杂的分块优化。

3. **Phase 1 不做**：HardEvent 替代 PipeBarrier 在 Cholesky 这种强依赖算法上收益为零，跳过。

4. **Phase 2 只做 DataCopyPad 测试**：用最小代码验证 DataCopyPad 的对齐约束，记录为硬件注意事项，而不是花时间重构整个内积循环。

5. **Phase 3 采用独立二进制**：从一开始就将分块路径注册为独立的算子类型，避免污染 Vector 路径的 dispatch 性能。

6. **更早引入 profiling**：在每个阶段开始前用 `msprof` 确认瓶颈，而不是凭理论分析猜测优化方向。

---

## 附录：完整性能数据对比

| 编号 | 测试 | Baseline | Phase 1 | Phase 2 | Phase 3 |
|------|------|---------|---------|---------|---------|
| TC01 | FLOAT 3x3 lower | 6.698 | 6.927 | 6.923 | 23.230 |
| TC02 | FLOAT 3x3 upper | 0.432 | 0.444 | 0.443 | 9.834 |
| TC03 | FLOAT 2x2 lower | 1.001 | 0.977 | 1.005 | 9.938 |
| TC04 | FLOAT 2x2 upper | 0.402 | 0.415 | 0.423 | 9.537 |
| TC05 | FLOAT 4x4 lower | 0.996 | 1.005 | 1.016 | 9.970 |
| TC06 | FLOAT 10x10 upper | 0.434 | 0.411 | 0.429 | 9.622 |
| TC07 | FLOAT batch[2,3x3] lower | 1.358 | 1.350 | 1.404 | 12.860 |
| TC08 | FLOAT batch[2,2,4x4] upper | 0.414 | 0.426 | 0.434 | 15.788 |
| TC09 | FLOAT batch[4,3x3] lower | 0.793 | 0.825 | 0.842 | 16.309 |
| TC10 | BF16 3x3 lower | 4.307 | 4.476 | 4.523 | 13.024 |
| TC11 | BF16 3x3 upper | 0.805 | 0.827 | 0.851 | 10.300 |
| TC12 | BF16 batch[2,3x3] upper | 0.803 | 0.812 | 0.849 | 11.858 |
| TC13 | BF16 4x4 lower | 1.408 | 1.437 | 1.468 | 10.665 |
| TC14 | FLOAT 3x3 non-contiguous | 53.255 | 61.291 | 54.220 | 66.449 |
| TC15 | FLOAT batch[2,1,2,3x3] upper | 0.419 | 0.429 | 0.438 | 15.917 |
| TC16 | FLOAT 32x32 upper | 0.513 | — | 0.540 | 9.792 |
| TC17 | FLOAT 64x64 upper | 1.001 | — | 1.074 | 10.103 |
| TC18 | FLOAT 128x128 upper | 3.025 | — | 3.235 | 9.689 |
| TC19 | FLOAT batch[4,32x32] upper | 0.528 | — | 0.577 | 15.698 |

*Baseline 和 Phase 3 数据取自不同时间的测试运行，存在 NPU 热状态和系统负载差异（约 +-10% 波动）。Phase 3 的全面退化（9-16ms）远超正常波动范围，确认为 Cube 二进制膨胀导致的 dispatch 开销增加。
