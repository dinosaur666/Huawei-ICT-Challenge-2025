# Narrative Plan

## Audience
- 算子开发、性能优化、技术评审场景

## Objective
- 用 10 页中文 PPT 清晰说明 fused_add_rmsnorm 在 Ascend 910B1 上的优化背景、核心方案、性能收益和精度可信度。

## Narrative Arc
- 先给出结果
- 再说明算子背景与计算语义
- 然后解释 baseline 问题与两类核心优化
- 最后用性能与精度数据收束结论

## Slide List
1. 标题页 + 一句话结论
2. 算子背景介绍
3. 算子语义与计算流程
4. baseline 为什么慢
5. 优化路径与版本演进
6. 核心优化一：融合执行与 FP32 归约
7. 核心优化二：多行 program 映射与 hidden 分档
8. 性能结果与 profiler 证据
9. 精度结果与方案可信度
10. 总结

## Source Plan
- ppt_outline.md
- README.md
- current_operator_optimization_report.md
- performance_eval.md
- triton_single_case_precision_report.md
- operator_compute_optimization_diagram.md

## Visual System
- 蓝白简约风
- 大面积白底 + 浅蓝信息卡 + 深蓝标题和重点数据
- 所有信息图、流程图和结果卡片采用统一圆角矩形体系

## Image Plan
- 本次不依赖额外图像生成，优先使用原生 PowerPoint 形状、文本和图表保证可编辑性。

## Asset Needs
- 无外部强依赖素材
- 所有关键图表均使用原生 chart 或 shape 构建

## Editability Plan
- 标题、正文、卡片、表格、流程图标签均使用可编辑文本框
- 数据图使用原生 chart 对象
