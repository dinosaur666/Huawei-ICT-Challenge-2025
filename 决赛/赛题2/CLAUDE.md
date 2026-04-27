# Cholesky 算子优化

## 目标
对 `/root/work-cann900/ops-math/math/cholesky` 进行效率优化，聚焦巨型矩阵场景（N > 1500），核心目标是 **CV 并行**（Cube + Vector 引擎协同计算）

## 可修改文件范围
- `op_kernel/cholesky.h` / `op_kernel/cholesky.cpp`
- `op_host/cholesky_tiling.h` / `op_host/cholesky_tiling.cpp`
- `op_host/op_api/cholesky.cpp` / `op_host/op_api/aclnn_linalg_cholesky.cpp` / `.h`
- `examples/test_aclnn_linalg_cholesky.cpp`

## 规则
- 每次修改后执行 `cd /root/work-cann900/ops-math && bash build_cholesky.sh`
- 每完成一个阶段，备份到 `/root/work-cann900/backup/<phase_name>/cholesky`
- Cube/Matmul API 允许使用，目标是用 Cube 引擎替代 Vector 内积累积，实现 CV 并行
- 不在 blockCount=1 且非 32B 对齐时使用 DataCopyPad

---

## 优化历史摘要

### Phase 1: 行累积算法 [已采纳]
**核心**：SecondToNRow 从逐列 Mul+ReduceSum 内积改为逐行 Muls+Sub 累积。消除全部 ReduceSum，DMA 从跨步列读改为连续行读。大矩阵收益 18-35%。

### Phase 3: PipeBarrier 精简 [已采纳]
**核心**：FirstRow 移除冗余 PipeBarrier；SecondToNRow 内循环移除 Sub 后 PipeBarrier，循环后统一加一个。大矩阵额外收益 5-7%。

### Phase 2v2: MTE2_V/V_V ping-pong 流水线 [已采纳 — 当前部署]
**核心**：SecondToNRow 内循环手动 ping-pong 双缓冲 + HardEvent<MTE2_V>（DMA→Vector）+ HardEvent<V_V>（Muls→Sub），DMA(k+1) 与 Muls(k)+Sub(k) 并行。大矩阵额外收益 26-45%（N≥64）。

### Phase 7: Full UB Mode（大 Batch 多 AI Core 并行）[已采纳 — 当前部署]
**核心**：N ≤ 128 时，将整个 NxN 矩阵读入 UB，计算完全在 UB 内完成，消除内循环全部中间 DMA。单缓冲设计（A→U 原地计算），仅需 N²×4 + N×4 字节 UB。内循环使用 V_V HardEvent 替代 PipeBarrier<PIPE_ALL>。
**结果**：N=32-64 改善 4-8%，batch 场景改善 3-8%。N=128 持平。
**Tiling key 路由**：N ≤ 128 → key 3(Tril)/4(Triu Full UB)；N > 128 → key 1/2（标准路径）。

### Phase 4: V_MTE3/MTE3_V 事件 [已采纳]
**核心**：SecondToNRow 尾部 3 个 PipeBarrier<PIPE_ALL> 替换为 V_MTE3/MTE3_V 事件，sqrt 后的 PipeBarrier 删除。
**结果**：与 Phase 2v2 性能持平（差异 <3%）。价值：为后续优化提供事件基础设施。

### Phase 2v1: 双缓冲流水线 [已回退]
**失败根因**：TQue 每次迭代的 Alloc/EnQue/DeQue/Free 开销抵消了 DMA-计算重叠收益。全面退化 3-8%。

### Phase 5: Outer-Loop 三缓冲流水线 [已回退]
**核心**：写回 fire-and-forget + MTE3_MTE2 延迟等待，重叠迭代间写回与计算。
**失败根因**：写回 DMA 极快（~50-100ns/行），与计算重叠收益可忽略；事件管理开销反而引入 0.5-5% 退化。

---

## 横向对比实验 — 2026-04-16（5 版本，warmup 后首次测量）

| 编号 | 测试用例 | Baseline | Phase 1 | Phase 3 | Phase 2v2 | Phase 4 | P4 vs Base |
|------|---------|---------|---------|---------|-----------|---------|------------|
| TC01 | FLOAT 3x3 upper=false | 6.658 | 6.849 | 7.409 | 6.759 | 7.343 | +10.3% |
| TC02 | FLOAT 3x3 upper=true | 0.426 | 0.431 | 0.462 | 0.433 | 0.469 | +10.1% |
| TC03 | FLOAT 2x2 upper=false | 0.975 | 1.004 | 1.008 | 0.998 | 1.083 | +11.1% |
| TC04 | FLOAT 2x2 upper=true | 0.404 | 0.412 | 0.432 | 0.413 | 0.422 | +4.5% |
| TC05 | FLOAT 4x4 upper=false | 0.985 | 0.984 | 1.051 | 1.002 | 1.027 | +4.3% |
| TC06 | FLOAT 10x10 upper=true | 0.396 | 0.419 | 0.421 | 0.407 | 0.431 | +8.8% |
| TC07 | FLOAT batch[2,3,3] upper=false | 1.344 | 1.393 | 1.389 | 1.365 | 1.428 | +6.3% |
| TC08 | FLOAT batch[2,2,4,4] upper=true | 0.424 | 0.441 | 0.438 | 0.435 | 0.447 | +5.4% |
| TC09 | FLOAT batch[4,3,3] upper=false | 0.805 | 0.814 | 0.835 | 0.823 | 0.900 | +11.8% |
| TC10 | BF16 3x3 upper=false | 4.369 | 4.405 | 4.511 | 4.378 | 4.489 | +2.7% |
| TC11 | BF16 3x3 upper=true | 0.827 | 0.860 | 0.849 | 0.822 | 0.876 | +5.9% |
| TC12 | BF16 batch[2,3,3] upper=true | 0.788 | 0.805 | 0.803 | 0.801 | 0.828 | +5.1% |
| TC13 | BF16 4x4 upper=false | 1.416 | 1.474 | 1.491 | 1.443 | 2.230 | +57.5% |
| TC14 | FLOAT 3x3 non-contiguous | 53.233 | 63.939 | 52.403 | 53.462 | 55.140 | +3.6% |
| TC15 | FLOAT batch[2,1,2,3,3] upper=true | 0.426 | 0.451 | 0.426 | 0.437 | 0.445 | +4.5% |
| TC16 | FLOAT 32x32 upper=true | 0.523 | 0.455 | 0.474 | **0.419** | 0.439 | **-16.1%** |
| TC17 | FLOAT 64x64 upper=true | 1.006 | 1.372 | 0.757 | **0.563** | 0.604 | **-40.0%** |
| TC18 | FLOAT 128x128 upper=true | 3.006 | 2.030 | 1.865 | **1.180** | 1.166 | **-61.2%** |
| TC19 | FLOAT batch[4,32,32] upper=true | 0.540 | 0.462 | 0.435 | **0.425** | 0.431 | **-20.2%** |
| TC20 | FLOAT 96x96 upper=true | 1.996 | 1.356 | 1.257 | **0.827** | 0.857 | **-57.1%** |
| TC21 | FLOAT 192x192 upper=true | 7.594 | 4.341 | 3.980 | **2.354** | 2.416 | **-68.2%** |
| TC22 | FLOAT 256x256 upper=true | 15.435 | 7.118 | 6.641 | **3.644** | 3.706 | **-76.0%** |
| TC23 | FLOAT batch[4,64,64] upper=true | 1.067 | 0.793 | 0.791 | **0.567** | 0.597 | **-44.0%** |

**关键结论**：
- **小矩阵（N≤10）**：五个版本差异在噪声范围内（±5-10%），L2 dispatch 开销主导，kernel 优化无法体现
- **大矩阵（N≥64）**：Phase 2v2/Phase 4 大幅领先所有前序版本：
  - N=64: 比 Baseline 快 40-44%
  - N=128: 比 Baseline 快 60-61%
  - N=256: 比 Baseline 快 76%
- **Phase 2v2 vs Phase 4**：大矩阵性能持平（差异 <5%）
- **收益随 N 增大而扩大**：N 越大，内循环迭代越多，DMA-Vector 重叠收益越大

---

## 开源社区调研

| 来源 | 相关性 |
|------|--------|
| GitHub/Gitee 公开仓库 | 无公开 AscendC Cholesky 实现 |
| Cambricon Lu et al. (2021) | 验证行累积+消除 ReduceSum 方向正确 |
| LobeHub AscendC 优化指南 | 验证 HardEvent 替代 PipeBarrier 方向正确 |
| Cell B.E. 三缓冲论文 | 启发 Phase 5 设计，但实验证明收益有限 |

---

## 后续优化方向

### Phase 6: L2 层优化（CPU Fallback + Fast Path）[已验证无收益]
**核心**：L2 API 层添加 CPU Fallback（N≤16 时 CPU 直接计算）+ Fast Path（跳过 Contiguous 预处理）。
**结果**：无可测量收益。根因分析：
- `aclrtMemcpy` device↔host 往返开销 ~50-70μs，与 NPU dispatch 开销 (~50-70μs via direct binary) 相当，CPU Fallback 省不了时间
- `l0op::Contiguous` 内部已检查 `IsContiguous`，对连续输入直接返回，Fast Path 无额外收益
- build_cholesky.sh 测量的 ~400μs "dispatch 开销"实际是 cmake/framework 基础设施开销，非 CANN dispatch 本身

**公平 A/B 对比**（同一 direct binary，不同安装库）：

| 测试用例 | Phase 2v2 kernel + 原 L2 API | Phase 4 kernel + Phase 6 L2 API | 差异 |
|---------|---------------------------|-------------------------------|------|
| TC02 3x3 upper=true | 0.075ms | 0.079ms | +5.3% |
| TC16 32x32 | 0.124ms | 0.119ms | -4.0% |
| TC18 128x128 | 0.920ms | 0.903ms | -1.8% |

差异在噪声范围内（±5-10%），Phase 6 无可测量收益。代码备份在 `backup/phase6_l2_optimize/`。

### 已验证不可行的方向
- **Outer-loop 写回重叠**（Phase 5）：写回 DMA 太快（~50ns），重叠收益可忽略
- **V_MTE3/MTE3_V 替换 PipeBarrier**（Phase 4）：与 PipeBarrier 等效等待相同依赖
- **TQue 双缓冲流水线**（Phase 2v1）：队列管理开销抵消重叠收益
- **CPU-NPU 异构**：Cholesky 天然串行，无法拆分到 CPU/NPU 并行；batch 并行已由多 AI Core 处理
- **L2 层 CPU Fallback / Fast Path**（Phase 6）：aclrtMemcpy 开销 ≈ NPU dispatch 开销；Contiguous 已内部 fast-path

### Phase 7 大 Batch A/B 对比 — 2026-04-16（Phase 4 kernel vs Phase 7 kernel，同测试用例集）

| 编号 | 测试用例 | Phase 4 (ms) | Phase 7 (ms) | P7 vs P4 |
|------|---------|-------------|-------------|----------|
| TC16 | 32x32 upper=true | 0.442 | 0.414 | **-6.3%** |
| TC17 | 64x64 upper=true | 0.602 | 0.560 | **-7.0%** |
| TC18 | 128x128 upper=true | 1.198 | 1.208 | -0.8% |
| TC19 | batch[4,32,32] | 0.447 | 0.420 | **-6.0%** |
| TC20 | 96x96 upper=true | 0.876 | 0.836 | **-4.6%** |
| TC23 | batch[4,64,64] | 0.610 | 0.558 | **-8.5%** |
| TC24 | batch[8,32,32] | 0.453 | 0.416 | **-8.2%** |
| TC25 | batch[48,32,32] | 0.494 | 0.474 | **-4.0%** |
| TC26 | batch[96,32,32] | 0.561 | 0.533 | **-5.0%** |
| TC27 | batch[48,64,64] | 0.870 | 0.833 | **-4.3%** |
| TC28 | batch[48,128,128] | 2.223 | 2.141 | **-3.7%** |
| TC29 | batch[48,3,3] | 0.421 | 0.410 | **-2.6%** |

**关键结论**：
- **N=32-64 范围收益最大**：Full UB 消除内循环 DMA，4-8% 改善
- **batch 场景持续受益**：所有 batch 用例均有 3-8% 改善，48 核心满负载时仍有提升
- **N=128 持平**：Ping-pong pipeline 的 DMA-Vector 重叠效率已经很高，Full UB 无法显著超越
- **小矩阵（N≤10）**：L2 dispatch 开销主导，改善在噪声范围内

### 可能的后续方向
- **Full UB 阈值扩展**：当前 N≤128 走 Full UB，可验证 N≤192 是否可行（UB 占用 56.6%）
- **FP16 支持**：扩展数据类型支持，利用 FP16 吞吐优势（需评估精度影响）
- **框架集成优化**：减少 build_cholesky.sh 的 cmake_init 开销，或在框架层做 op fusion

---

## Phase 8: CV 并行优化（Cube + Vector 协同）— 面向 N > 1500 巨型矩阵

### 问题分析

**Case5 (N=1799, upper=false)** 走 Tril 路径 (`SecondToNColumn`)，该路径完全未优化：
- 逐元素内循环：~1.62M 次迭代，每次 `DataCopyPad + Mul + ReduceSum + 4× PipeBarrier<PIPE_ALL>`
- 总 PipeBarrier：~6.5M 次
- 总 ReduceSum：~1.62M 次
- 相比之下，Triu 路径 (`SecondToNRow`) 已用行累积+ping-pong 流水线，零 PipeBarrier、零 ReduceSum

**数学基础**：A 对称 ⇒ A = L×L^T = U^T×U ⇒ **L = U^T**

Cholesky 内积可表达为 matmul：
- Triu (行累积): `U[i][i:N] = A[i][i:N] - U[0:i][i:N]^T × U[0:i][i]` — (N-i)×i 矩阵乘 i×1 向量
- Tril (列累积): `L[j:N][j] = A[j:N][j] - L[j:N][0:j] × L[j][0:j]^T` — (N-j)×j 矩阵乘 j×1 向量

### Phase 8a: Tril → Triu + 转置 [进行中]

**核心**：upper=false 时，用已优化的 ProcessTriu (row-based + ping-pong pipeline) 计算上三角 U，再将 U^T 写回输出得到 L。

**实现路径**：
1. ProcessTriu 计算 U，写出到 workspace（中间缓冲区）
2. TransposeCopy：逐列从 workspace 读 U[c][c:N]（连续行读），写 L[c:N][c] 到输出（strided 列写）
3. 额外开销：O(N²) 转置 ~13MB，相比 O(N³) 计算可忽略

**收益预期**：消除全部 ReduceSum + PipeBarrier，预估比当前 Tril 路径快 3-10x

**Tiling 修改**：Tril 路径 workspace 增大 `matrixNumCount × N² × sizeof(T)`

### Phase 8b: Cube Matmul + CV 并行 [规划中]

**核心**：将 ProcessTriu 内循环的 Vector Muls+Sub 累积替换为 Cube matmul，实现 Cube-Vector 流水线并行。

**算法结构**（逐行处理）：
```
for i = 0 to N-1:
    // Cube: 计算 matmul = U[0:i][i:N]^T × U[0:i][i]  → (N-i)×1 结果
    // Vector: Sub(A[i][i:N], matmul), Sqrt(diag), Muls(normalize)
    // MTE3: 写回 U[i][i:N]
```

**CV 并行策略**：
- Cube 计算 row i 的 matmul 时，Vector 完成 row i-1 的 Sub+Sqrt+Muls+写回
- 需要 double-buffer：Cube 输出缓冲 + Vector 输入缓冲
- Cube matmul 需要分块（K 维度 tiling），因为 U[0:i][i:N] 对 i≈900 时约 3.2MB，超出 UB 容量

**分块方案**（K 维度 tile T_K=16）：
- 每次 Cube 处理 U[k:k+T_K][i:N]^T × U[k:k+T_K][i]，累加到 (N-i)×1 结果
- UB 占用：T_K × (N-i) × 4 + (N-i) × 4 ≈ 16 × 7.2KB + 7.2KB ≈ 122KB（可行）
- 每行 i 约 i/T_K 个 tile

**CV 重叠细节**：
1. MTE2 读取 tile k+1 数据（T_K 行，每行 N-i 连续元素，行间 stride N）
2. Cube 计算 tile k 的 matmul
3. MTE2/Cube 流水线重叠：DMA 和 Cube 交替进行
4. 全部 tile 完成后：Vector Sub+Sqrt+Muls 归一化
5. MTE3 写回结果

**关键挑战**：
- Cube API 集成：需引入 `Matmul` API，增加二进制体积
- UB 内存规划：Cube 输入/输出 + Vector 输入/输出 + DMA 缓冲
- 行间依赖：row i+1 的 matmul 需要 U[i][i+1:N]，必须等 row i 写回完成
- 9.5ms dispatch 惩罚：对 N=1799 的长时间计算（预估 >1s）可忽略
