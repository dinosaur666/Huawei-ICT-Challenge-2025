import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

DEFAULT_EPS = 1e-6
MAX_NUM_WARPS = 32
# 不同 hidden size 使用不同的 rows/program。
# hidden 越小，单行工作量越少，可以让一个 program 同时处理更多行来提高工作密度。
LARGE_HIDDEN_ROWS_PER_PROGRAM = 1
MEDIUM_HIDDEN_ROWS_PER_PROGRAM = 2
MEDIUM_HIDDEN_SIZE = 4096
SMALL_HIDDEN_ROWS_PER_PROGRAM = 4
SMALL_HIDDEN_SIZE = 2048
TINY_HIDDEN_ROWS_PER_PROGRAM = 8
TINY_HIDDEN_SIZE = 1024
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
WARP_WIDTH = 32


@triton.jit
def fused_add_rmsnorm_kernel(
    hidden_size,
    num_rows,
    x_ptr,
    x_stride,
    residual_ptr,
    residual_stride,
    weight_ptr,
    eps,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    # 一个 program 负责连续的 ROWS_PER_PROGRAM 行。
    # 例如 hidden<=1024 时 ROWS_PER_PROGRAM=8，可把 8 行合并到同一个 program 中处理。
    program_idx = tl.program_id(axis=0).to(tl.int64)
    row_offsets = program_idx * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)

    # BLOCK_SIZE 是 hidden_size 向上取 2 的幂，便于 Triton 生成规整的向量化代码。
    # 当 BLOCK_SIZE 大于真实 hidden_size 时，后面用 mask 屏蔽越界列。
    cols = tl.arange(0, BLOCK_SIZE)
    x_offsets = row_offsets[:, None] * x_stride + cols[None, :]
    residual_offsets = row_offsets[:, None] * residual_stride + cols[None, :]

    # 同时屏蔽两类越界：
    # 1. 最后一个 program 可能没有满 ROWS_PER_PROGRAM 行；
    # 2. BLOCK_SIZE 可能大于 hidden_size。
    mask = (row_offsets[:, None] < num_rows) & (cols[None, :] < hidden_size)

    # 读入后立即转成 FP32，保证后续加法、平方和、均值与 rsqrt 的数值稳定性。
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + residual_offsets, mask=mask, other=0.0).to(
        tl.float32
    )

    # 算子语义的第一步：更新 residual = residual + x。
    summed = x + residual

    # 对每一行沿 hidden 维度做平方和归约，再计算 RMSNorm 的 inv_rms。
    # mask 外位置加载为 0，不会影响真实 hidden_size 内的平方和。
    square_sum = tl.sum(summed * summed, axis=1)
    inv_rms = tl.rsqrt(square_sum / hidden_size + eps)

    # weight 只与列有关，同一个 program 内的多行可以共享这一份 weight 加载。
    weight = tl.load(weight_ptr + cols, mask=cols < hidden_size, other=0.0).to(
        tl.float32
    )

    # RMSNorm 输出：summed * rsqrt(mean(summed^2) + eps) * weight。
    # inv_rms 是按行计算的标量，weight 是按列加载的向量，通过广播得到二维输出。
    output = summed * inv_rms[:, None] * weight[None, :]

    # 双路原地写回：
    # residual 保存相加后的中间结果，x 保存 RMSNorm 后的最终输出。
    tl.store(residual_ptr + residual_offsets, summed, mask=mask)
    tl.store(x_ptr + x_offsets, output, mask=mask)


def _require_npu_tensor(name: str, tensor: torch.Tensor) -> None:
    if tensor.device.type != "npu":
        raise ValueError(f"{name} must be on NPU, got {tensor.device}")


def _validate_inputs(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
) -> None:
    # 这里做的是运行前的防御性检查，避免 Triton kernel 收到不支持的形状、dtype 或设备。
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {tuple(x.shape)}")
    if residual.shape != x.shape:
        raise ValueError("residual must have the same shape as x")
    if weight.ndim != 1 or weight.shape[0] != x.shape[1]:
        raise ValueError("weight must have shape (hidden_size,)")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype: {x.dtype}")
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        raise ValueError("x, residual, and weight must share the same dtype")
    if x.stride(-1) != 1 or residual.stride(-1) != 1:
        raise ValueError("x and residual must be contiguous on the last dimension")
    _require_npu_tensor("x", x)
    _require_npu_tensor("residual", residual)
    _require_npu_tensor("weight", weight)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> None:
    _validate_inputs(x, residual, weight)

    # 根据 hidden_size 选择每个 program 处理几行，这是当前版本最关键的调度策略。
    rows_per_program = _select_rows_per_program(x.shape[1])

    # Triton block 使用 2 的幂长度；hidden_size 不是 2 的幂时依靠 mask 保证不越界。
    block_size = triton.next_power_of_2(x.shape[1])

    # 每 32 个元素近似对应一个 warp，最大限制为 32，避免 hidden 较大时启动配置过激。
    num_warps = min(MAX_NUM_WARPS, triton.cdiv(block_size, WARP_WIDTH))

    # grid 的一维长度是“总行数 / 每个 program 处理的行数”向上取整。
    fused_add_rmsnorm_kernel[(triton.cdiv(x.shape[0], rows_per_program),)](
        hidden_size=x.shape[1],
        num_rows=x.shape[0],
        x_ptr=x,
        x_stride=x.stride(0),
        residual_ptr=residual,
        residual_stride=residual.stride(0),
        weight_ptr=weight,
        eps=eps,
        BLOCK_SIZE=block_size,
        ROWS_PER_PROGRAM=rows_per_program,
        num_warps=num_warps,
    )


def _select_rows_per_program(hidden_size: int) -> int:
    # 小 hidden 场景单行计算量较少，因此合并更多行提高 program 的有效工作量。
    # hidden 变大后单行本身已经足够重，需要减少 rows/program 避免单个 program 过载。
    if hidden_size <= TINY_HIDDEN_SIZE:
        return TINY_HIDDEN_ROWS_PER_PROGRAM
    if hidden_size <= SMALL_HIDDEN_SIZE:
        return SMALL_HIDDEN_ROWS_PER_PROGRAM
    if hidden_size <= MEDIUM_HIDDEN_SIZE:
        return MEDIUM_HIDDEN_ROWS_PER_PROGRAM
    return LARGE_HIDDEN_ROWS_PER_PROGRAM


def torch_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> None:
    _validate_inputs(x, residual, weight)

    # PyTorch baseline 使用相同语义，方便和 Triton 实现做性能/正确性对照。
    summed = x.to(torch.float32) + residual.to(torch.float32)
    variance = summed.pow(2).mean(dim=-1, keepdim=True)
    normalized = summed * torch.rsqrt(variance + eps)

    # 与 Triton kernel 保持一致：residual 写相加结果，x 写归一化输出。
    residual.copy_(summed.to(residual.dtype))
    x.copy_((normalized * weight.to(torch.float32)).to(x.dtype))


def reference_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    # reference 版本不做原地修改，直接返回期望输出，主要供 correctness 测试使用。
    summed = x.to(torch.float32) + residual.to(torch.float32)
    variance = summed.pow(2).mean(dim=-1, keepdim=True)
    normalized = summed * torch.rsqrt(variance + eps)
    output = (normalized * weight.to(torch.float32)).to(x.dtype)
    updated_residual = summed.to(residual.dtype)
    return output, updated_residual
