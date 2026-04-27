# Fused Add RMSNorm Performance Results

| Backend | Shape | DType | Warmup | Active | Measurement Tool | Total Time (us) | Avg Time (us) | Notes | Source File |
|---|---|---|---:|---:|---|---:|---:|---|---|
| torch | (256,1024) | float16 | 5 | 20 | msprof | 2565.312 | 102.61248 | excluded DSARandomNormal init ops; based on op_statistic aggregate over 25 calls | `msprof_torch/PROF_000001_20260417131908824_IKHRNCNDKGHJQRLA/mindstudio_profiler_output/op_statistic_20260417131919.csv` |
| triton | (256,1024) | float16 | 5 | 20 | msprof | 527.491 | 21.09964 | kernel-only fused_add_rmsnorm_kernel aggregate over 25 calls | `msprof_triton/PROF_000001_20260417131944139_COALPLHOLCILIFCC/mindstudio_profiler_output/op_statistic_20260417131953.csv` |
| triton_optimized_v1 | (256,1024) | float16 | 5 | 20 | msprof | 197.384 | 7.89536 | multi-row program optimization (4 rows/program for hidden<=1024); kernel-only fused_add_rmsnorm_kernel aggregate over 25 calls | `msprof_triton_opt2/PROF_000001_20260417140313987_NDHLOEPAECAGNHBB/mindstudio_profiler_output/op_statistic_20260417140324.csv` |
| triton_optimized_v2 | (256,1024) | float16 | 5 | 20 | msprof | 133.083 | 5.32332 | more aggressive multi-row program optimization (8 rows/program for hidden<=1024); kernel-only fused_add_rmsnorm_kernel aggregate over 25 calls | `msprof_triton_opt3/PROF_000001_20260417141140790_ACEOKKMRKDKIKFEA/mindstudio_profiler_output/op_statistic_20260417141149.csv` |
