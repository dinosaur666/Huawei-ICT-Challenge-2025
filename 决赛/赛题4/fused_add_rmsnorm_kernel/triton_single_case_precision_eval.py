#!/usr/bin/env python3
"""Single-case precision evaluation for the Triton fused_add_rmsnorm kernel."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from kernel import DEFAULT_EPS, fused_add_rmsnorm, reference_fused_add_rmsnorm

CASE_ID = 0
CASE_SHAPE = (256, 1024)
CASE_DTYPE = torch.float16
CASE_DTYPE_NAME = "float16"
CASE_DESC = "user specified single case"
THRESHOLD = 2**-10
MARE_LIMIT = THRESHOLD * 10
SEED = 20260417


def require_npu() -> torch.device:
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available")
    return torch.device("npu:0")


def compute_error_metrics(actual: torch.Tensor, golden: torch.Tensor) -> dict[str, float]:
    actual_f = actual.float()
    golden_f = golden.float()
    abs_err = (actual_f - golden_f).abs()
    rel_err = abs_err / (golden_f.abs() + 1e-7)
    cosine = torch.nn.functional.cosine_similarity(
        actual_f.flatten().unsqueeze(0),
        golden_f.flatten().unsqueeze(0),
    ).item()
    return {
        "max_abs_err": abs_err.max().item(),
        "mean_abs_err": abs_err.mean().item(),
        "MARE": rel_err.max().item(),
        "MERE": rel_err.mean().item(),
        "cosine_sim": cosine,
    }


def build_case(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(SEED)
    x = torch.randn(CASE_SHAPE, dtype=CASE_DTYPE, device=device)
    residual = torch.randn(CASE_SHAPE, dtype=CASE_DTYPE, device=device)
    weight = torch.randn((CASE_SHAPE[-1],), dtype=CASE_DTYPE, device=device)
    return x, residual, weight


def evaluate() -> dict:
    device = require_npu()
    x, residual, weight = build_case(device)
    expected_x, expected_residual = reference_fused_add_rmsnorm(
        x.cpu(), residual.cpu(), weight.cpu(), DEFAULT_EPS
    )

    actual_x = x.clone()
    actual_residual = residual.clone()
    fused_add_rmsnorm(actual_x, actual_residual, weight, DEFAULT_EPS)

    x_metrics = compute_error_metrics(actual_x.cpu(), expected_x)
    residual_metrics = compute_error_metrics(actual_residual.cpu(), expected_residual)
    mere = max(x_metrics["MERE"], residual_metrics["MERE"])
    mare = max(x_metrics["MARE"], residual_metrics["MARE"])
    passed = mere < THRESHOLD and mare < MARE_LIMIT

    return {
        "case_id": CASE_ID,
        "description": CASE_DESC,
        "shape": list(CASE_SHAPE),
        "dtype": CASE_DTYPE_NAME,
        "eps": DEFAULT_EPS,
        "threshold": THRESHOLD,
        "mare_limit": MARE_LIMIT,
        "passed": passed,
        "x_metrics": x_metrics,
        "residual_metrics": residual_metrics,
        "aggregate": {
            "MERE": mere,
            "MARE": mare,
            "max_abs_err": max(
                x_metrics["max_abs_err"], residual_metrics["max_abs_err"]
            ),
            "mean_abs_err": max(
                x_metrics["mean_abs_err"], residual_metrics["mean_abs_err"]
            ),
        },
    }


def render_markdown(result: dict) -> str:
    x_metrics = result["x_metrics"]
    residual_metrics = result["residual_metrics"]
    aggregate = result["aggregate"]
    status = "PASS" if result["passed"] else "FAIL"
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    return "\n".join(
        [
            "# Triton 单 Case 精度验证报告",
            "",
            f"**时间**: {now}",
            "**评估方式**: ascendc-operator-precision-eval 流程的单 case 适配版",
            f"**Case**: `{CASE_DESC}`",
            f"**Shape**: `{result['shape']}`",
            f"**DType**: `{result['dtype']}`",
            f"**Eps**: `{result['eps']}`",
            f"**阈值**: `MERE < {result['threshold']:.6e}` 且 `MARE < {result['mare_limit']:.6e}`",
            f"**结论**: `{status}`",
            "",
            "## 总览",
            "",
            "| 指标 | 值 |",
            "|---|---|",
            "| 用例数 | 1 |",
            f"| 通过数 | {1 if result['passed'] else 0} |",
            f"| 失败数 | {0 if result['passed'] else 1} |",
            f"| 通过率 | {100.0 if result['passed'] else 0.0:.2f}% |",
            "",
            "## 聚合指标",
            "",
            "| 指标 | 值 |",
            "|---|---:|",
            f"| MERE | {aggregate['MERE']:.6e} |",
            f"| MARE | {aggregate['MARE']:.6e} |",
            f"| MaxAbsErr | {aggregate['max_abs_err']:.6e} |",
            f"| MeanAbsErr | {aggregate['mean_abs_err']:.6e} |",
            "",
            "## 分输出指标",
            "",
            "| 输出 | MERE | MARE | MaxAbsErr | MeanAbsErr | CosineSim |",
            "|---|---:|---:|---:|---:|---:|",
            f"| input | {x_metrics['MERE']:.6e} | {x_metrics['MARE']:.6e} | {x_metrics['max_abs_err']:.6e} | {x_metrics['mean_abs_err']:.6e} | {x_metrics['cosine_sim']:.10f} |",
            f"| residual | {residual_metrics['MERE']:.6e} | {residual_metrics['MARE']:.6e} | {residual_metrics['max_abs_err']:.6e} | {residual_metrics['mean_abs_err']:.6e} | {residual_metrics['cosine_sim']:.10f} |",
            "",
            "## 关键发现",
            "",
            f"1. 这个单 case 的最终判定是 `{status}`，判定依据是聚合后的 `MERE/MARE`。",
            f"2. `input` 路径的误差为 `MERE={x_metrics['MERE']:.6e}`、`MARE={x_metrics['MARE']:.6e}`，是本算子的主要精度来源。",
            f"3. `residual` 路径的误差为 `MERE={residual_metrics['MERE']:.6e}`、`MARE={residual_metrics['MARE']:.6e}`，可以直接看出两条输出路径的差异。",
        ]
    ) + "\n"


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "triton_single_case_precision_report.json"
    md_path = out_dir / "triton_single_case_precision_report.md"

    result = evaluate()
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")

    status = "PASS" if result["passed"] else "FAIL"
    print(f"[{status}] case={CASE_ID} shape={CASE_SHAPE} dtype={CASE_DTYPE_NAME}")
    print(
        f"MERE={result['aggregate']['MERE']:.6e} "
        f"MARE={result['aggregate']['MARE']:.6e} "
        f"threshold={THRESHOLD:.6e} mare_limit={MARE_LIMIT:.6e}"
    )
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
