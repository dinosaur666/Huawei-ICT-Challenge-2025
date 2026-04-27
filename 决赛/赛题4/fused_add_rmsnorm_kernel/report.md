# `fused_add_rmsnorm` CUDA/NPU 调研报告

## 1. 结论先行

### 1.1 核心结论

1. `flashinfer.norm.fused_add_rmsnorm` 当前是“双执行链”设计：Python API 先走 CuTe DSL，失败或显式开启 `FLASHINFER_USE_CUDA_NORM=1` 时退回 JIT-CUDA fallback；入口在 `flashinfer/flashinfer/norm/__init__.py:42-67, 222-260`，JIT 规格在 `flashinfer/flashinfer/jit/norm.py:21-33`。
2. CuTe DSL 主路径已经把这个算子做成了“高阶融合 + 高阶调度”的版本：包含 128-bit 向量访存、contiguous/strided 双编译路径、可选 `cp.async`、CTA cluster、跨 CTA 归约、PDL、TVM FFI host 调用优化，主实现见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:58-415, 875-1038`。
3. fallback CUDA kernel 仍然很有参考价值，但优化层级明显低于 CuTe DSL：它具备 16-byte 对齐向量化、warp/跨 warp 归约、shared memory 缓存中间 `x=input+residual`、`cudaLaunchKernelEx` + PDL 属性；主实现见 `flashinfer/include/flashinfer/norm.cuh:387-514`。
4. 对 NPU 最有价值的不是照搬 GPU 机制本身，而是继承其设计思想：融合减少 GM 往返、FP32 归约、向量化访存、contiguous fast path、host 侧缓存/编译复用。`cp.async`、CTA cluster、distributed shared memory、`mbarrier`、PDL 都属于 CUDA/Hopper/Blackwell 亲和机制，不能直接迁移到 Ascend。
5. 当前本地 NPU 原型结果表明，`shape=(256,1024), float16` 下，PyTorch baseline 为 `102.61248 us`，Triton NPU 原型为 `21.09964 us`，来自 `flashinfer/experiments/ascend/fused_add_rmsnorm/result.csv:1-3`。这只是 NPU 当前参考，不等同于 FlashInfer 原生 GPU baseline。

### 1.2 对后续 NPU 深度调优最重要的判断

- 优先级最高的收益点不是“复刻 CUDA 的所有花哨机制”，而是先把 **fused two-pass 语义 + FP32 reduction + 向量化访存 + contiguous 专用路径** 做扎实。
- 如果 NPU 侧后续只实现一个内核版本，优先优化 `shape=(256,1024), float16` 的 steady-state；这是当前已有结果的固定对比口径。
- `compute_optimal_vec_size()` 已经在仓库里存在，但只接入了 `layernorm`，没有接入 `fused_add_rmsnorm`；这是一个值得先复用、后再深调的“现成优化思路”。证据：`flashinfer/flashinfer/norm/utils.py:635-663` 与 `flashinfer/flashinfer/norm/kernels/layernorm.py:61-68`。

## 2. 算子定义与调研范围

FlashInfer 官方文档把该算子定义为：

1. `residual[i] += input[i]`
2. `input[i] = (residual[i] / RMS(residual)) * weight[i]`

官方 API 文档：<https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html>

本次调研只聚焦 `fused_add_rmsnorm` 主路径，不把 `fused_add_rmsnorm_quant` 展开成主体；量化版只作为旁证，用来确认该算子家族在 host/cache/kernel 设计上的一致性。

## 3. FlashInfer 执行链路

### 3.1 Python API 到 backend 选择

- `flashinfer/flashinfer/norm/__init__.py:42-67`：模块加载时总会导入 `gen_norm_module`，并优先尝试导入 CuTe DSL kernel。
- `flashinfer/flashinfer/norm/__init__.py:47-61`：若设置 `FLASHINFER_USE_CUDA_NORM=1`，或 CuTe DSL 不可用/不兼容，则切回 CUDA JIT。
- `flashinfer/flashinfer/norm/__init__.py:222-260`：`fused_add_rmsnorm()` 根据 `_USE_CUDA_NORM` 在 `get_norm_module().fused_add_rmsnorm(...)` 和 `fused_add_rmsnorm_cute(...)` 之间分发。
- `flashinfer/flashinfer/utils.py:686-691`：`enable_pdl` 只在 `cuda` 且 `compute capability >= 9.0` 时默认开启。

### 3.2 JIT-CUDA fallback 链路

- `flashinfer/flashinfer/jit/norm.py:21-33`：`gen_norm_module()` 把 `csrc/norm.cu` 与 `csrc/flashinfer_norm_binding.cu` 交给 JIT 规格生成器。
- `flashinfer/csrc/norm.cu:119-147`：`fused_add_rmsnorm()` 做参数检查、device guard、dtype dispatch，最终调用 `norm::FusedAddRMSNorm(...)`。
- `flashinfer/include/flashinfer/norm.cuh:479-514`：真正发起 CUDA kernel launch 的地方，使用 `cudaLaunchKernelEx` 和 `cudaLaunchAttributeProgrammaticStreamSerialization`。

### 3.3 CuTe DSL 主路径

- `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:58-415`：CuTe DSL 核心 kernel。
- `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:875-930`：compiled kernel getter，基于 `cute.compile(..., options="--enable-tvm-ffi")` 做缓存。
- `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:1009-1038`：runtime wrapper，根据 contiguous / non-contiguous 选择 fast path 或 general path。

## 4. CUDA/CuTe 实现深拆

### 4.1 CuTe DSL 主路径：高阶调度版

**核心机制**

- **128-bit 向量访存**：`COPY_BITS = 128`，见 `flashinfer/flashinfer/norm/utils.py:47-48`。kernel 里通过 `copy_bits` 和 `vec_size` 派生真实 copy atom 粒度，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:82-99, 301-324`。
- **CTA cluster 切分**：`cluster_n` 会把一行 hidden dim 切成多个 CTA 分摊，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:110-139, 209-215`。与普通 RMSNorm 不同，fused 版本用“共享内存不超过最大值一半”为目标，以争取至少双 block occupancy，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:112-118, 123-137`。
- **条件启用 `cp.async`**：只有 `copy_bits >= 32` 且两块 tile 的共享内存占用不超过 opt-in shared memory 一半时才启用，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:101-108`。
- **双 tile shared memory**：fused 版本需要同时缓存 `input` 和 `residual`，所以它的 async copy 判定显式按“两块 tile”计算，而基础 RMSNorm 只按“一块 tile”计算；对比 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:101-108` 与 `flashinfer/flashinfer/norm/kernels/rmsnorm.py:99-104`。
- **分层归约**：`row_reduce_sum_multirow()` 在 `warp -> block -> cluster` 三层之间自动切换，见 `flashinfer/flashinfer/norm/utils.py:535-574`。
- **边界 predication**：`predicate_k()` 为 K 维尾块生成 predicate，见 `flashinfer/flashinfer/norm/utils.py:582-601`；kernel 中 `tXpX`/`tWpW` 与 `row_in_bounds` 共同保护读写，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:353-388, 410-411`。
- **PDL 支持**：kernel 前后分别发出 `griddepcontrol_wait()` 和 `griddepcontrol_launch_dependents()`，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:233-235, 413-415`。
- **contiguous / strided 双编译路径**：contiguous tensor 用 fake compact tensor 做更强对齐假设，strided tensor 用 symbolic row stride，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:895-912`。
- **TVM FFI host 优化**：compiled getter 明确用 `options="--enable-tvm-ffi"`，见 `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:918-928`。NVIDIA CUTLASS 文档说明 TVM FFI 能减少 JIT 函数调用开销，并改善与 `torch.Tensor` 的互操作：<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/compile_with_tvm_ffi.html>

**关键性能含义**

- CuTe 版本没有像 fallback CUDA 一样把整行中间结果完整落到 shared memory；它只在 tile 粒度上使用 shared memory / register fragment，然后在同一 tile 内完成 `h = x + r`、平方累加、归约、归一化与写回。证据：`flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:359-411`。
- `cluster_n` 的存在，让大 hidden size 可以在多个 CTA 上分摊共享内存和 reduction 压力；这为大维度场景提供了 fallback CUDA 不具备的扩展路径。

### 4.2 fallback CUDA：低复杂度直接版

**核心机制**

- **16-byte 对齐向量化**：`vec_size = gcd(16 / sizeof(T), d)`，保证按 16B 粒度做向量 load/store，见 `flashinfer/include/flashinfer/norm.cuh:483-486`。
- **warp + 跨 warp 归约**：先用 `shfl_xor_sync` 做 warp 内归约，再让 `ty==0` 的 warp 做跨 warp 归约，见 `flashinfer/include/flashinfer/norm.cuh:433-450`。
- **shared memory 缓存整行中间值**：`smem_x` 缓存 `x = input + residual`，避免第二遍重新从 global memory 读取 residual，见 `flashinfer/include/flashinfer/norm.cuh:398-399, 426-429, 461-463`。
- **PDL 属性**：launch 时通过 `cudaLaunchKernelEx` 和 `cudaLaunchAttributeProgrammaticStreamSerialization` 打开 PDL，kernel 内部用 PTX `griddepcontrol.*` 指令做 bookend，见 `flashinfer/include/flashinfer/norm.cuh:401-404, 474-476, 494-510`。

**关键性能含义**

- fallback CUDA 的 shared memory 占用是 `(ceil_div(num_warps,4)*4 + d) * sizeof(float)`，随着 hidden size 线性增长，见 `flashinfer/include/flashinfer/norm.cuh:489-490`；这会更容易压低 occupancy。
- 这个版本的优点是实现直接、host 调度简单、易于验证；缺点是没有 cluster 分摊，也没有 `cp.async`/tile pipeline。

### 4.3 CuTe DSL vs fallback CUDA 的差异

| 维度 | CuTe DSL 主路径 | fallback CUDA |
|---|---|---|
| 向量化 | `COPY_BITS=128`，tile 级 copy atom | `gcd(16 / sizeof(T), d)`，16B 对齐 |
| 中间结果缓存 | tile 级 shared/register fragment | 整行 `smem_x` |
| 归约 | warp / block / cluster 多级 | warp / block 两级 |
| 大维度扩展 | `cluster_n` 切分 hidden dim | 单 CTA 处理整行 |
| async copy | 条件启用 `cp.async` | 无 |
| host 调用 | compiled kernel cache + TVM FFI | JIT 模块 + CUDA launch |
| contiguous 优化 | 明确区分 compact/strided | 仅依赖 stride 参数 |
| 硬件代际依赖 | SM90+ 特性更明显 | 更通用，但上限较低 |

## 5. 优化点与性能提升点分析

| 优化点 | 当前 CUDA 是否已使用 | 性能收益来源 | 是否可迁移到 NPU | NPU 落地方式 | 优先级 | 证据 |
|---|---|---|---|---|---|---|
| 算子融合减少 GM 往返 | 是 | 把 residual add 与 RMSNorm 合并，少一次读写与一次 kernel launch | 是 | 保持 fused two-pass 语义，不拆成多个算子 | P0 | API 语义 `flashinfer/flashinfer/norm/__init__.py:231-237`；kernel `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:381-411` |
| 向量化 load/store | 是 | 提升带宽利用率，减少 instruction 数 | 是 | NPU 侧按 16B/32B 对齐设计 vector load/store | P0 | `flashinfer/flashinfer/norm/utils.py:47-48`；`flashinfer/include/flashinfer/norm.cuh:483-486` |
| FP32 归约保障精度 | 是 | 降低 fp16/bf16 归约误差，允许更激进的 fusion | 是 | 所有 sum of squares / rstd 都固定升到 FP32 | P0 | CuTe `.../fused_add_rmsnorm.py:381-396`；fallback `.../norm.cuh:401-452` |
| 多行并行与线程布局 | 是 | 用 `rows_per_block` + `threads_per_row` 增强并行度 | 是 | 在 NPU 上按 block/核内 tile 重新设计行并行 | P1 | `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:89-99, 198-215` |
| shared memory / 中间结果缓存 | 是 | 避免 pass2 重新访问 GM；或减少寄存器/访存压力 | 部分可迁移 | 昇腾上对应为 UB/局部缓存复用 | P0 | CuTe `.../fused_add_rmsnorm.py:250-279`；fallback `.../norm.cuh:398-429` |
| async copy | 是，仅 CuTe 条件启用 | 隐藏 GM->SMEM 延迟，减少寄存器搬运 | 否，不能直接照搬 | 用 NPU 的流水/搬运重叠思想替代，不照搬 API | P1 | `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:101-108, 313-370`；CUDA async copy 文档 <https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/async-copies.html> |
| CTA cluster + 跨 CTA 归约 | 是，仅 CuTe/SM90+ | 把大 hidden size 分片到多个 CTA，提升 occupancy 和扩展性 | 否，不能直接照搬 | NPU 侧改成核间分块 + 显式归约 | P1 | `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:110-139, 280-287, 398-400`；`flashinfer/flashinfer/norm/utils.py:482-574`；CUDA cluster 文档 <https://docs.nvidia.com/cuda/cuda-programming-guide/index.html#thread-block-clusters> |
| PDL | 是，CuTe 与 fallback 都支持 | 让依赖 kernel 早发射，减少 stream 串行尾部空泡 | 否，不能直接照搬 | NPU 侧只能借鉴“减少 launch 串行等待”的思想 | P2 | `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:233-235, 413-415`；`flashinfer/include/flashinfer/norm.cuh:401-404, 474-476, 499-502`；PDL 文档 <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html> |
| contiguous 特化编译 | 是 | 更强对齐假设，减少泛化 stride 带来的代码负担 | 是 | NPU 侧区分 contiguous fast path 与 general stride path | P0 | `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:895-912, 1028-1037` |
| TVM FFI 降低 host 调用开销 | 是 | 更快的 JIT 函数调用，更好的 tensor 互操作 | 部分可迁移 | NPU 侧保留 host 侧 cache / compiled artifact 复用思想 | P2 | `flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:875-930`；CUTLASS TVM FFI 文档链接同上 |

### 5.1 已存在但当前 kernel 未充分使用/未接入的点

1. `compute_optimal_vec_size()` 已实现，但 `fused_add_rmsnorm` 仍然直接用 `min(h_align, max_vec_size)`；只有 `layernorm` 接入了“兼顾 warp 利用率的 vec_size 搜索”。证据：`flashinfer/flashinfer/norm/utils.py:635-663`、`flashinfer/flashinfer/norm/kernels/layernorm.py:61-68`、`flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:82-87`。
2. CUDA Guide 给出的 portable cluster size 上限是 8，而代码搜索候选里包含 `16`；这说明 `cluster_n=16` 更像是“架构相关上限探测”，不是稳定可移植配置。证据：`flashinfer/flashinfer/norm/kernels/fused_add_rmsnorm.py:127-138` 与 CUDA cluster 文档链接。

## 6. NPU 落地准备

### 6.1 不能直接照搬到 Ascend 的 CUDA 机制

- `cp.async` / LDGSTS：这是 CUDA Hopper/Blackwell 的 global-to-shared async copy 机制，无法在 Ascend 侧按同 API 复用。
- CTA cluster / distributed shared memory / `mbarrier`：这是 CUDA CC 9.0+ 的 cluster 级协同能力，Ascend 没有对应的线程块 cluster 语义。
- PDL / `griddepcontrol_*`：这是 CUDA stream 内核间依赖发射机制，`device_support_pdl()` 也明确只对 `cuda` 且 `sm>=90` 生效。
- CUDA shared memory 容量模型与 occupancy 策略：Ascend 的本地缓存层级、调度粒度和资源约束完全不同。

### 6.2 可以继承到 NPU 的设计思想

- 保持 fused two-pass 语义，不拆成 PyTorch-style 多算子链。
- 归约固定升到 FP32。
- 基于对齐约束做向量化访存。
- 明确区分 contiguous fast path 与泛化 stride path。
- 针对 `(256,1024), float16` 先优化 steady-state，再扩展大 hidden size 的通用解。

### 6.3 NPU 优先实现顺序

| 优先级 | 项目 | 目标 | CUDA 参考 | NPU 落地建议 |
|---|---|---|---|---|
| P0 | 正确性等价 baseline kernel | 先确保 fused 语义和 FP32 reduction 完整对齐 | `flashinfer/flashinfer/norm/__init__.py:231-237` | 维持当前 baseline kernel 框架，不引入额外 fallback |
| P0 | 向量化 + FP32 reduction | 先吃到最稳定的吞吐收益 | `flashinfer/include/flashinfer/norm.cuh:483-486`、`flashinfer/flashinfer/norm/utils.py:47-48` | 按 NPU 向量单元宽度设计 load/store，归约保持 FP32 |
| P1 | 单核内 GM/UB 复用优化 | 降低 pass2 对中间结果的重复访问 | CuTe `.../fused_add_rmsnorm.py:359-411` | 让中间 `h` 尽量停留在 UB/局部缓存或核内寄存器 |
| P1 | 大 hidden size 分块 / 核间归约 | 处理 4k/8k+ hidden size 场景 | `cluster_n` 与 `row_reduce_sum_multirow` | 用核间分片 + 二级归约替代 cluster |
| P2 | host 侧开销与编译缓存优化 | 降低 Python/JIT 调用开销 | `.../fused_add_rmsnorm.py:875-930` | 缓存编译产物、形状配置和 fast path 选择 |

## 7. 现有基线与对比上下文

当前本地只有 NPU 侧的两个结果，可作为后续优化参考：

| Backend | Shape | DType | Warmup | Active | Avg Time (us) | 来源 |
|---|---|---:|---:|---:|---:|---|
| torch baseline | (256,1024) | float16 | 5 | 20 | 102.61248 | `flashinfer/experiments/ascend/fused_add_rmsnorm/result.csv:1-3` |
| triton NPU 原型 | (256,1024) | float16 | 5 | 20 | 21.09964 | `flashinfer/experiments/ascend/fused_add_rmsnorm/result.csv:1-3` |

说明：

- 这里的 `torch baseline` 与 `triton NPU 原型` 都是 Ascend 侧结果。
- `flashinfer/benchmarks/bench_fused_add_rmsnorm.py:12-58` 的官方 benchmark 是 GPU/CUDA 口径，默认 shape 集合为 `[1, 19, 99, 989] x [111, 500, 1024, 3072, 4096, 8192]`，设备也写死为 `cuda`，所以不能直接拿来当本地 NPU 对照。

## 8. 结论与后续调优 checklist

### 8.1 高收益优先级排序

1. **Fused two-pass + FP32 reduction + 向量化访存**
2. **contiguous fast path**
3. **核内缓存/UB 复用，减少 pass2 读写压力**
4. **大 hidden size 的核间分块与二级归约**
5. **host 侧缓存与编译复用**
6. **再考虑更细粒度的流水和 launch 开销优化**

### 8.2 后续 NPU 深度调优 checklist

- [ ] 保持 `residual += input` 与 `input = rmsnorm(residual)` 两步语义完全不变
- [ ] 所有平方和、均值、`rsqrt` 路径固定为 FP32
- [ ] 针对 `(256,1024), float16` 验证 steady-state 性能
- [ ] 对 contiguous 输入单独提供 fast path
- [ ] 对非 contiguous 仅保留必要泛化，不把热路径复杂化
- [ ] 设计单核内缓存策略，减少 pass2 的重复 GM 访问
- [ ] 大 hidden size 再引入核间分块/二级归约
- [ ] 保持 host 侧 kernel cache / shape-specialization 思路

## 9. 官方资料

- FlashInfer API：<https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html>
- NVIDIA CUTLASS CuTe DSL：<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl.html>
- NVIDIA CUTLASS Compile with TVM FFI：<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/compile_with_tvm_ffi.html>
- NVIDIA CUTLASS Dependent Kernel Launch：<https://docs.nvidia.com/cutlass/latest/media/docs/cpp/dependent_kernel_launch.html>
- CUDA Programming Guide - Programmatic Dependent Launch：<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html>
- CUDA Programming Guide - Asynchronous Data Copies：<https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/async-copies.html>
- CUDA Programming Guide - Thread Block Clusters：<https://docs.nvidia.com/cuda/cuda-programming-guide/index.html#thread-block-clusters>
