# ICT-Huawei-Challenge-2025 | BUPTParCIS

![Platform](https://img.shields.io/badge/platform-Kunpeng%20920%20%2B%20Ascend%20NPU-blue)
![Competition](https://img.shields.io/badge/ICT-华为ICT大赛%202025-orange)
![Focus](https://img.shields.io/badge/focus-高性能计算优化-green)
![Language](https://img.shields.io/badge/language-C%2FC%2B%2B%20%2B%20Python-purple)

华为 ICT 大赛 2025 参赛项目 — 基于**鲲鹏 920** 与**昇腾 NPU** 的**高性能计算优化**，涵盖 HPCG 基准优化、算子开发迁移、LLM 推理引擎加速及矩阵分解并行优化。

## 项目简介

本项目参加华为 ICT 大赛 2025 高性能计算赛道，围绕鲲鹏处理器和昇腾 NPU 两大硬件平台，在初赛和决赛阶段分别完成多项 HPC 优化任务。

- **硬件平台**：鲲鹏 920（4×48 cores @ 2.6GHz）+ 昇腾 NPU (Ascend 910B4)
- **开发工具**：HPCKit 25.1.0、毕昇编译器、HyperMPI、KML 数学库
- **并行框架**：OpenMP + MPI 混合并行
- **算子开发**：PyTorch Extension、Triton Kernel、ACLNN API

## 赛题任务

### 初赛赛题

| 赛题 | 说明 | 硬件平台 | 关键成果 |
|------|------|---------|---------|
| **赛题一 · HPCG 优化** | HPCG 基准测试性能优化 | 鲲鹏 920 | 39.9 → 64.2 GFLOP/s（**61% 提升**） |
| **赛题二 · Pdist 算子** | Pairwise Distance 算子开发与优化 | 昇腾 NPU | 最高 **15,324x 加速**（FP16） |
| **赛题三 · 推理引擎** | LLM 采样引擎 Triton 算子优化 | 昇腾 NPU | 混合精度 + Fused Kernel |
| **赛题四 · 算子迁移** | 算子迁移技术文档 | - | 技术方案文档 |

### 决赛赛题

| 赛题 | 说明 | 硬件平台 | 关键成果 |
|------|------|---------|---------|
| **赛题1 · FFT 优化** | FFTW-3.3.10 3D FFT（256³）优化 | 鲲鹏 920 | SVE/SME 向量化加速 |
| **赛题2 · Cholesky 分解** | 大规模矩阵 Cholesky 分解并行优化 | 昇腾 NPU | N=256 时 **76% 提升** |

## 目录结构

```
ICT-Huawei-Challenge-2025/
├── 初赛/                                        # 初赛阶段
│   └── 北京邮电大学-BUPTParCIS/
│       ├── 赛题一/                               # HPCG 基准优化
│       │   └── hpcg/                             # HPCG 项目代码
│       │       ├── src/                          # 优化后的 HPCG 源码
│       │       ├── bin/                          # 编译产物
│       │       ├── setup/                        # 构建配置
│       │       └── tools/                        # 开发工具
│       ├── 赛题二/                               # Pdist 算子优化
│       │   └── Pdist/                            # Pdist 项目代码
│       │       ├── PdistKernel/                  # PyTorch Extension 实现
│       │       ├── PdistFramework/               # TF 插件框架
│       │       └── AclnnInvocationNaive/         # ACLNN API 调用
│       ├── 赛题三/                               # 推理引擎优化
│       │   ├── sampler.py                        # NPU 采样器（AscendSampler）
│       │   └── triton_kernels.py                 # Triton 融合后处理算子
│       └── 赛题四/                               # 算子迁移
│           └── 赛题四技术文档.pdf
│
├── 决赛/                                        # 决赛阶段
│   ├── 决赛题目/                                 # 决赛题目说明（图片）
│   ├── 赛题2/                                   # Cholesky 分解优化
│   │   └── backup/                              # 各优化阶段代码
│   │       ├── baseline/cholesky/               # 基线实现
│   │       ├── phase1_row_accum/cholesky/        # Phase 1：行累加优化
│   │       ├── phase2_double_buffer/cholesky/    # Phase 2：双缓冲流水线
│   │       ├── phase2v2_pipeline/cholesky/       # Phase 2v2：MTE2_V/V_V 乒乓
│   │       └── phase3_barrier_cleanup/cholesky/  # Phase 3：屏障清理优化
│   ├── 赛题4/                                   # 决赛赛题4
│   └── ICT决赛经验分享/                          # 决赛经验材料
│
├── 备赛（决赛准备阶段）/                         # 决赛准备材料
│   ├── 华为ICT大赛邀请函.pdf
│   ├── 华为ICT大赛指南.pdf
│   └── 华为ICT大赛通知.pdf
│
└── README.md
```

## 技术方案

### 赛题一 · HPCG 优化

```
Kunpeng 920 (4×48核) → NUMA绑定 → 编译器优化 → 算子融合(SPMV+SYMGS) → 进程线程混合并行(84×2)
```

- **编译器优化**：`-march=native -mtune=tsv110 -O3 -ffast-math -ffp-contract=fast`
- **NUMA 感知**：进程/线程绑定至 NUMA 节点，减少跨节点访存
- **算子融合**：SPMV + SYMGS 融合，减少全局内存访问次数
- **SYMGS 并行**：任务依赖图（TDG）+ 块着色（Block Coloring）消除数据依赖
- **混合并行**：84 MPI × 2 OpenMP，充分利用 192 物理核

### 赛题二 · Pdist 算子

```
Pattern编码(24种) → 双缓冲流水线 → 32B对齐负载均衡 → 零填充对齐 → 混合精度计算
```

- **Pattern 编码系统**：`Pattern = Score_P + Score_Type + Score_Length`，覆盖 24 种计算模式
- **双缓冲流水线**：数据搬运与计算重叠，隐藏 IO 延迟
- **负载均衡**：32B 边界对齐分配至各 AI Core
- **混合精度**：FP16 性能较 FP32 提升 20-40%，最大加速比达 15,324x

### 赛题三 · 推理引擎优化

```
vLLM → AscendSampler → Triton Fused Kernel → Temperature/Top-P/Top-K/Min-P 采样
```

- **AscendSampler**：面向 NPU 的自定义采样器，兼容 vLLM 框架
- **Fused Post-Processing Kernel**：单 Triton Kernel 融合多种采样策略
- **混合精度流水线**：FP16/FP32 协同计算，降低精度损失
- **Zero-Sync Buffer Pool**：可复用缓冲区池，减少内存分配开销

### 决赛赛题2 · Cholesky 分解

```
基线 → Phase1(消除ReduceSum) → Phase2v2(乒乓流水线) → Phase3(屏障清理) → Phase7(全UB模式)
```

| 优化阶段 | 核心思路 | 性能提升 |
|---------|---------|---------|
| Phase 1 — 行累加 | 消除所有 ReduceSum 操作 | 18-35% |
| Phase 2v2 — 乒乓流水线 | MTE2_V / V_V 乒乓，DMA-计算重叠 | 26-45%（N≥64） |
| Phase 3 — 屏障清理 | 移除冗余 PipeBarrier | 5-7% |
| Phase 7 — 全 UB 模式 | N≤128 时完全 UB 内计算 | 4-8%（小 N） |

综合结果：N=256 时相较基线提升 **76%**。

## 环境要求

| 组件 | 版本 |
|------|------|
| 硬件 | 鲲鹏 920（4×48 cores @ 2.6GHz）/ 昇腾 NPU (Ascend 910B4) |
| 开发套件 | HPCKit 25.1.0 |
| 编译器 | 毕昇编译器 |
| MPI | HyperMPI |
| 数学库 | KML（Kunpeng Math Library） |
| Python | 3.9+ |
| PyTorch | 2.5.1 + torch-npu |
| Triton | (Triton for Ascend) |

## 团队

**BUPTParCIS** — 北京邮电大学

## License

本项目仅供学习与竞赛交流使用。
