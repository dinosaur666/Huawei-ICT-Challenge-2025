# Fused Add RMSNorm Ascend Init

Date: 2026-04-17

## Goal

Initialize a working Ascend/NPU migration workspace for
`flashinfer.norm.fused_add_rmsnorm` with:

- a Triton-based NPU prototype,
- a correctness test driver,
- a profile target for the required shape `(256, 1024)` and `float16`.

## Selected Skills

- `triton-operator-dev`: the source operator already has a Triton implementation path.
- `simple-vector-triton-gpu-to-npu`: the kernel is a vector-style row reduction plus
  elementwise normalization, which fits the skill scope.
- `triton-operator-performance-optim`: final optimization must keep semantics unchanged
  and must be evaluated with `msprof`.

`ascendc-operator-dev` was not selected for init because rewriting the operator as a new
AscendC project would add more risk than extending the existing Triton semantics.

## Environment Snapshot

Validated on 2026-04-17:

- `npu-smi info`: Ascend 910B1 devices are visible.
- `CANN`: `/usr/local/Ascend/cann-8.5.0/set_env.sh`
- `bisheng`: available after sourcing CANN.
- `Python`: `3.11.6`
- `torch`: `2.7.1+cpu`
- `torch_npu`: `2.7.1.post2`
- `triton-ascend`: `3.2.0`
- Triton-Ascend smoke check: `01-vector-add.py` passed with max difference `0.0`.

## Current Blocker In The Upstream Package

Directly importing the local `flashinfer` package currently fails before reaching the
operator code:

```text
ModuleNotFoundError: No module named 'tvm_ffi'
```

The init artifacts in this directory avoid that import chain and validate the NPU kernel
path in isolation first.

## Operator Analysis

### Basic Semantics

For each row:

1. `residual = residual + x`
2. `x = residual / sqrt(mean(residual^2) + eps) * weight`

### Memory Access And Masking

- Grid: 1D, one program per row.
- `tl.load(x_row + cols, mask=cols < hidden_size, other=0.0)`
- `tl.load(residual_row + cols, mask=cols < hidden_size, other=0.0)`
- `tl.store(residual_row + cols, summed, mask=cols < hidden_size)`
- `tl.store(x_row + cols, normalized, mask=cols < hidden_size)`

The mask only guards the hidden dimension boundary and is shared consistently by load and
store on the same row slice.

### Migration Risk Notes

- Reduction must stay in `fp32`.
- The last dimension must stay contiguous.
- Final performance conclusions must come from `msprof`, not Python wall clock timing.
- Full API integration is blocked until the `tvm_ffi` import issue is resolved.

## Initialized Files

- `kernel.py`: standalone Triton-Ascend prototype for `fused_add_rmsnorm`
- `test_correctness.py`: correctness checks against a PyTorch-NPU reference
- `profile_case.py`: profile target for `msprof`

## Run Commands

From the repository root:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 flashinfer/experiments/ascend/fused_add_rmsnorm/test_correctness.py
msprof --output=msprof_fused_add_rmsnorm \
  python3 flashinfer/experiments/ascend/fused_add_rmsnorm/profile_case.py \
  --batch-size 256 \
  --hidden-size 1024 \
  --dtype float16
```

## Exit Criteria For This Init

- Triton-Ascend environment is proven usable.
- A standalone NPU kernel path exists.
- Correctness and profile entry points are ready for the target operator.
