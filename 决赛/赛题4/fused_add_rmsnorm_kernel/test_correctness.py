import torch
import torch_npu  # noqa: F401

from kernel import (
    DEFAULT_EPS,
    fused_add_rmsnorm,
    reference_fused_add_rmsnorm,
    torch_fused_add_rmsnorm,
)

ATOL = 1e-3
RTOL = 1e-3
TEST_CASES = (
    (1, 16, False),
    (19, 1024, False),
    (19, 1024, True),
    (256, 1024, False),
)


def _make_tensor(shape: tuple[int, int], sliced: bool) -> torch.Tensor:
    if not sliced:
        return torch.randn(shape, device="npu", dtype=torch.float16)
    doubled = torch.randn(
        (shape[0], shape[1] * 2),
        device="npu",
        dtype=torch.float16,
    )
    return doubled[:, : shape[1]]


def _assert_matches_reference(
    op_name: str,
    op,
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    expected_x: torch.Tensor,
    expected_residual: torch.Tensor,
) -> None:
    actual_x = x.clone()
    actual_residual = residual.clone()
    op(actual_x, actual_residual, weight, DEFAULT_EPS)
    torch.testing.assert_close(actual_x, expected_x, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(
        actual_residual,
        expected_residual,
        rtol=RTOL,
        atol=ATOL,
    )
    print("PASS", f"backend={op_name}", f"shape={tuple(x.shape)}", f"dtype={actual_x.dtype}")


def run_case(batch_size: int, hidden_size: int, sliced: bool) -> None:
    shape = (batch_size, hidden_size)
    x = _make_tensor(shape, sliced)
    residual = _make_tensor(shape, sliced)
    weight = torch.randn(hidden_size, device="npu", dtype=torch.float16)
    expected_x, expected_residual = reference_fused_add_rmsnorm(
        x,
        residual,
        weight,
        DEFAULT_EPS,
    )
    _assert_matches_reference(
        "torch",
        torch_fused_add_rmsnorm,
        x,
        residual,
        weight,
        expected_x,
        expected_residual,
    )
    _assert_matches_reference(
        "triton",
        fused_add_rmsnorm,
        x,
        residual,
        weight,
        expected_x,
        expected_residual,
    )
    print("CASE", f"shape={shape}", f"sliced={sliced}")


def main() -> None:
    torch.manual_seed(0)
    for batch_size, hidden_size, sliced in TEST_CASES:
        run_case(batch_size, hidden_size, sliced)
    print("All correctness checks passed.")


if __name__ == "__main__":
    main()
