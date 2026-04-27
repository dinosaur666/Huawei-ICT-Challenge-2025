import argparse

import torch
import torch_npu  # noqa: F401

from kernel import DEFAULT_EPS, fused_add_rmsnorm, torch_fused_add_rmsnorm

DEFAULT_ACTIVE = 20
DEFAULT_BACKEND = "triton"
DEFAULT_BATCH_SIZE = 256
DEFAULT_DTYPE = "float16"
DEFAULT_HIDDEN_SIZE = 1024
DEFAULT_WARMUP = 5
BACKEND_MAP = {
    "torch": torch_fused_add_rmsnorm,
    "triton": fused_add_rmsnorm,
}
DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=tuple(BACKEND_MAP), default=DEFAULT_BACKEND)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--dtype", choices=tuple(DTYPE_MAP), default=DEFAULT_DTYPE)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--active", type=int, default=DEFAULT_ACTIVE)
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    return parser.parse_args()


def run_profile_case(args: argparse.Namespace) -> None:
    op = BACKEND_MAP[args.backend]
    dtype = DTYPE_MAP[args.dtype]
    x = torch.randn((args.batch_size, args.hidden_size), device="npu", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn(args.hidden_size, device="npu", dtype=dtype)

    for _ in range(args.warmup):
        op(x, residual, weight, args.eps)

    torch.npu.synchronize()
    for _ in range(args.active):
        op(x, residual, weight, args.eps)
    torch.npu.synchronize()

    checksum = x.flatten()[0].item()
    print(
        "Profile target finished.",
        f"backend={args.backend}",
        f"shape=({args.batch_size}, {args.hidden_size})",
        f"dtype={args.dtype}",
        f"warmup={args.warmup}",
        f"active={args.active}",
        f"checksum={checksum:.6f}",
    )


def main() -> None:
    torch.manual_seed(0)
    run_profile_case(parse_args())


if __name__ == "__main__":
    main()
