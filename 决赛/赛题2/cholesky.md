# Cholesky 算子优化全面总结

## 一、核心优化点（Baseline → Phase 2v2）

### 1. 算法层：逐列内积 → 逐行累积

**Baseline** 的 `SecondToNRow` 内循环（`backup/baseline/cholesky/op_kernel/cholesky.h:301-311`）：
```
for i = 0 to N-index:
    DataCopyPad(读U列片段, 跨步列读)   ← 跨步 DMA，不连续
    Mul(matResult, matLeft, matRight)   ← 逐元素乘
    ReduceSum(matResult)                ← 规约求和
    SetValue(i, matResult[0])           ← 逐个填充
```

**Phase 2v2**（`backup/phase2v2_pipeline/cholesky/op_kernel/cholesky.h:299-320`）：
```
for k = 0 to index:
    DataCopy(读U[k][index:N], 连续行读)  ← 连续 DMA
    scalar = curBuf[0]                    ← 取对角元素
    Muls(matResult, curBuf, scalar)       ← 整行标量乘
    Sub(matALocal, matALocal, matResult)  ← 原地累积
```

**收益**：消除全部 `ReduceSum`（从 ~N²/2 次降为 0），连续行读替代跨步列读。

### 2. 流水线层：Ping-pong 双缓冲 + HardEvent

**Baseline**：单缓冲 `BUFFER_NUM=1`，每次迭代 Alloc→EnQue→DeQue→Free，序列化执行。

**Phase 2v2**：
- `matRightQueue` 改为 `BUFFER_NUM_DOUBLE=2`，预分配 `buf0`/`buf1`
- `HardEvent<MTE2_V>`：DMA 读取第 k+1 行与 Vector 计算 k 行并行
- `HardEvent<V_V>`：轻量级 Muls→Sub 同步，替代 `PipeBarrier<PIPE_ALL>`

**收益**：DMA-Vector 重叠，消除队列管理开销。

### 3. 同步层：PipeBarrier 大幅削减

**Baseline** 内循环每次迭代 **5 个 `PipeBarrier<PIPE_ALL>`**：
```
PipeBarrier → DataCopyPad → PipeBarrier → Mul → PipeBarrier → ReduceSum → PipeBarrier → SetValue → PipeBarrier
```

**Phase 2v2** 内循环 **0 个 PipeBarrier**，仅用 `SetFlag/WaitFlag<HardEvent>` 做细粒度同步。

**收益**：从 ~5N² 次 PipeBarrier 降为 ~2N 次 HardEvent，同步开销大幅降低。

### 4. DMA 模式：连续行读替代跨步列读

| 项目 | Baseline | Phase 2v2 |
|------|----------|-----------|
| 读 U 列片段 | `DataCopyPad` 跨步列（stride=N） | `DataCopy` 连续行段 |
| 写回结果 | `DataCopyPad` 单行写 | `DataCopyPad` 单行写（相同） |
| 对齐策略 | `BASIC_BLOCK/sizeof(T)-1` padding | `CeilA2B` 对齐到 32B |

---

## 二、不同形状下的收益

根据 `CLAUDE.md` 中的 A/B 对比数据：

| 矩阵规模 | 典型用例 | Phase 2v2 vs Baseline | 根因分析 |
|----------|---------|----------------------|----------|
| **N ≤ 10（极小）** | 3x3, 4x4 | **-5% ~ +10%**（噪声范围） | L2 dispatch 开销 ~50-70μs 主导，kernel 执行时间本身仅 ~1μs，优化无法体现 |
| **N = 32** | 32x32 upper=true | **-16.1%**（更快） | 内循环 31 次迭代，DMA-Vector 重叠开始有效 |
| **N = 64** | 64x64 upper=true | **-40.0%** | 内循环 63 次，ping-pong 流水线充分填满 |
| **N = 96** | 96x96 upper=true | **-57.1%** | 行累积消除 ReduceSum 收益随 N² 增长 |
| **N = 128** | 128x128 upper=true | **-61.2%** | 接近理论最优 |
| **N = 192** | 192x192 upper=true | **-68.2%** | 大矩阵收益持续扩大 |
| **N = 256** | 256x256 upper=true | **-76.0%** | **最大收益**，内循环迭代 255 次，DMA-计算重叠效率最大化 |
| **Batch** | batch[4,64,64] | **-44.0%** | 每个 64x64 矩阵独立受益，多核并行无额外开销 |

**核心规律**：收益随 N 增大而单调扩大，因为内循环迭代次数 = N-1，N 越大：
1. 消除的 ReduceSum 次数越多（O(N²)）
2. DMA-Vector 重叠的迭代次数越多（O(N)）
3. 连续行读 vs 跨步列读的 DMA 效率差异越大

---

## 三、尝试过的方法

| 阶段 | 方法 | 结果 | 根因 |
|------|------|------|------|
| **Phase 1** | 行累积（Muls+Sub 替代 Mul+ReduceSum） | **采纳**，大矩阵 18-35% | 消除 ReduceSum，连续行读 |
| **Phase 2v1** | TQue 双缓冲流水线 | **回退**，全面退化 3-8% | TQue 每次迭代的 Alloc/EnQue/DeQue/Free 开销抵消重叠收益 |
| **Phase 2v2** | 手动 ping-pong 双缓冲 + HardEvent | **采纳**，大矩阵额外 26-45% | 预分配 buf0/buf1，零队列管理开销 |
| **Phase 3** | PipeBarrier 精简 | **采纳**，大矩阵额外 5-7% | 移除 FirstRow 冗余 PipeBarrier，内循环统一一个 |
| **Phase 4** | V_MTE3/MTE3_V 事件替代尾部 PipeBarrier | **采纳**，与 Phase 2v2 持平 | 与 PipeBarrier 等效等待相同依赖，但提供事件基础设施 |
| **Phase 5** | Outer-Loop 三缓冲（写回 fire-and-forget） | **回退**，退化 0.5-5% | 写回 DMA 极快 ~50ns，与计算重叠收益可忽略；事件管理引入额外开销 |
| **Phase 6** | L2 层 CPU Fallback + Fast Path | **无收益**，噪声范围内 | aclrtMemcpy 往返 ~50μs ≈ NPU dispatch 开销；Contiguous 已内部 fast-path |
| **Phase 7** | Full UB Mode（N≤128 全 UB 计算） | **采纳**，N=32-64 改善 4-8% | 消除内循环中间 DMA，但 ping-pong 已很高效，收益递减 |

---

## 四、遇到的问题

1. **TQue 队列管理开销（Phase 2v1）**：AscendC 的 `TQue` 机制虽然是框架提供的队列管理，但每次迭代的 `AllocTensor`/`EnQue`/`DeQue`/`FreeTensor` 有固定开销，在高频内循环中不可忽略。Phase 2v2 改为循环外一次性分配 ping-pong 缓冲解决了此问题。

2. **写回 DMA 过快（Phase 5）**：单行写回仅需 ~50ns，与 Vector 计算（~200-500ns/行）的比值过小，重叠收益被事件管理开销淹没。这说明不是所有异步操作都值得流水线化。

3. **CPU-NPU 异构不可行**：Cholesky 天然串行（行 i+1 依赖行 i 的结果），无法将部分行拆分到 CPU。`aclrtMemcpy` 往返开销与 NPU dispatch 开销相当，CPU Fallback 无优势。

4. **小矩阵优化瓶颈**：N≤10 时 kernel 执行时间仅 ~1μs，但 L2 dispatch + cmake 基础设施开销 ~50-400μs，kernel 内部优化无法体现。

5. **PipeBarrier vs HardEvent 等效性（Phase 4）**：`V_MTE3`/`MTE3_V` 事件在语义上比 `PipeBarrier<PIPE_ALL>` 更精确，但实测性能持平，因为底层等待的硬件依赖相同。

---

## 五、可继续优化的方向

1. **Tril 路径优化（Phase 8a，进行中）**：当前 `upper=false` 走的 `SecondToNColumn` 路径完全未优化（仍有 ReduceSum + 大量 PipeBarrier）。数学上 L = U^T，可先走已优化的 Triu 路径计算 U，再转置得到 L。对 N=1799 的巨型矩阵预估可加速 3-10x。

2. **Cube Matmul CV 并行（Phase 8b，规划中）**：将 `SecondToNRow` 内循环的 Vector Muls+Sub 累积替换为 Cube 引擎的 matmul 运算。需要 K 维度分块（T_K=16）适配 UB 容量，并设计 Cube-Vector 双缓冲流水线。目标：N > 1500 的巨型矩阵场景。

3. **Full UB 阈值扩展**：当前 N≤128 走 Full UB 路径，可验证 N≤192 是否可行（UB 占用 ~56.6%），扩大无中间 DMA 的优化范围。

4. **FP16 数据类型支持**：利用 FP16 吞吐量翻倍的硬件优势，需评估精度影响。

5. **框架集成优化**：减少 build 脚本的 cmake 初始化开销，或在框架层做算子融合消除 dispatch 开销（对小矩阵收益最大）。
