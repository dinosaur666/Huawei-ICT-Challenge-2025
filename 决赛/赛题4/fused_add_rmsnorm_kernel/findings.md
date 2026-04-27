# 发现与决策

## 需求
- 用户需要先产出一份详细 PPT 的大纲，预计总页数约 10 页。
- 汇报主题聚焦 `fused_add_rmsnorm` 算子的优化方案，而不是泛泛介绍项目背景。
- 当前阶段更需要“讲述结构”和“每页讲什么”，暂时不要求直接生成 `.pptx`。
- 用户最新要求：
  - 第 2 页标题不要写成“为什么要优化这个算子”，改成更直接的“算子背景介绍”
  - 第 10 页不再讲后续优化方向，只保留总结
  - 整体 PPT 风格采用蓝白简约风
  - 删除附录页
  - 每一页都需要补充页面布局和图表绘制指南，不能只写内容提纲

## 研究发现
- 算子语义固定为两步融合：
  - `residual += input`
  - `input = RMSNorm(residual) * weight`
- 当前最优版本为 `triton_optimized_v2`。
- 关键优化主线已经较清晰：
  - 融合执行，减少多 kernel 和中间张量往返
  - `FP32` 归约，保证精度稳定
  - 多行 `program` 映射，提高单个 program 工作密度
  - `hidden` 分档调度，针对热点尺寸选择 `8/4/2/1 rows/program`
- 热点 case 为 `(256,1024,float16)`，硬件为 `Ascend 910B1`。
- 关键性能结果：
  - `torch`: `102.61248 us`
  - 初版 `triton`: `21.09964 us`
  - `triton_optimized_v1`: `7.89536 us`
  - `triton_optimized_v2`: `5.32332 us`
- 关键收益：
  - 相对 `torch baseline` 提升 `19.28x`
  - 相对初版 `triton` 提升 `3.96x`
- 关键算子级 profiler 指标：
  - `Task Duration`: `21.020420 us -> 8.000160 us -> 5.620112 us`
  - `GM->UB`: `2.3415 GB/s -> 5.6298 GB/s -> 8.9132 GB/s`
  - `UB->GM`: `1.1708 GB/s -> 5.0043 GB/s -> 8.3889 GB/s`
  - `Vector 利用率`: `10.2231% -> 23.6752% -> 31.9165%`
- 精度结论：
  - `MERE = 2.993750e-08`
  - `MARE = 9.337066e-04`
  - 结论 `PASS`
- 现有文档已经提供了适合汇报的解释型素材：
  - `current_operator_optimization_report.md`
  - `performance_eval.md`
  - `operator_compute_optimization_diagram.md`
  - `README.md`

## 技术决策
| 决策 | 理由 |
|------|------|
| PPT 主线围绕“为什么快、快了多少、为什么可信”展开 | 最适合技术汇报和答辩场景 |
| 用版本演进对比页单独展示 `torch -> triton -> v1 -> v2` | 数据最完整，也最能体现优化过程 |
| 用单独页面说明精度与 profiler 指标 | 可回应“是否只是牺牲精度换性能”的疑问 |
| 第 2 页改为“算子背景介绍” | 用户希望标题更中性、直接 |
| 第 10 页只做总结，不讲后续方向 | 用户明确说明不需要讲后续优化方向 |
| 视觉风格统一为蓝白简约风 | 为后续正式做 PPT 提前定下设计基调 |
| 删除附录页，主文控制在 10 页内 | 用户希望整体结构更紧凑 |
| 每页增加“页面布局指南 + 图表绘制指南” | 让大纲可直接指导 PPT 制作 |

## 遇到的问题
| 问题 | 解决方案 |
|------|---------|
| 项目里信息分散在多份 Markdown 文档中 | 汇总为 findings，并统一抽取可汇报的关键数字 |

## 资源
- `README.md`
- `current_operator_optimization_report.md`
- `performance_eval.md`
- `operator_compute_optimization_diagram.md`
- `triton_single_case_precision_report.md`
- `ascendc_design.md`

## 视觉/浏览器发现
- 当前任务主要基于本地 Markdown 材料，不需要额外网页检索。
- `operator_compute_optimization_diagram.md` 中已有适合改造成 PPT 图示的计算流程和访存示意。

---
*每执行2次查看/浏览器/搜索操作后更新此文件*
*防止视觉信息丢失*
