# `fused_add_rmsnorm` 算子计算与优化示意图

## 1. 算子要完成什么计算

这个算子完成两步融合计算：

```text
residual[i, j] = residual[i, j] + input[i, j]
input[i, j] = residual[i, j] * rsqrt(mean(residual[i, :]^2) + eps) * weight[j]
```

可以把它理解成：

1. 先做残差相加
2. 再对更新后的整行 `residual` 做 RMSNorm
3. 最后把归一化结果写回 `input`

其中：

- `residual` 最终变成 `residual + input`
- `input` 最终变成 `RMSNorm(residual + input) * weight`

---

## 2. 计算流程示意图

### 2.1 逻辑计算图

```text
                +------------------+
input ---------->                  |
                |      Add         |----> summed = input + residual
residual ------->                  |
                +------------------+
                           |
                           v
                +------------------+
                | square + mean    |----> mean_sq = mean(summed^2)
                +------------------+
                           |
                           v
                +------------------+
                | rsqrt + scale    |----> inv_rms = rsqrt(mean_sq + eps)
                +------------------+
                           |
                           v
                +------------------+
weight ---------> multiply weight  |----> output = summed * inv_rms * weight
                +------------------+

最终输出：
- residual <- summed
- input    <- output
```

### 2.2 当前 Triton 实现的核内执行图

下面这张图更贴近当前版本在一个 kernel 内的真实执行顺序：

```text
Global Memory (GM)

  input x --------------------\
                               \
  residual ---------------------+----> [ Triton program ]
                               /             |
  weight ---------------------/              | 1. load x / residual -> fp32
                                             | 2. summed = x + residual
                                             | 3. square_sum = sum(summed * summed)
                                             | 4. inv_rms = rsqrt(square_sum / hidden + eps)
                                             | 5. load/reuse weight
                                             | 6. output = summed * inv_rms * weight
                                             |
  residual <---------------------------------+ 7. store summed
  input x <----------------------------------+ 8. store output
```

这说明当前版本的核心特点是：

- `add + rmsnorm + 两路原地更新` 在一个 kernel 内完成
- `summed` 不需要先写回外存、再被下一个 kernel 读回来
- `weight` 在一个 program 内可被多行复用

---

## 3. 访存示意图

### 3.1 baseline 访存路径示意

`torch baseline` 是高层语义实现，底层通常会拆成多段张量计算。下面是简化示意：

```text
GM: input, residual
   |
   | 读 input / residual
   v
[Kernel A: add]
   |
   | 写中间结果 summed / updated residual 到 GM
   v
GM: summed / updated residual
   |
   | 再读 summed
   v
[Kernel B: square + mean + rsqrt]
   |
   | 写归一化系数或中间张量
   v
GM: inv_rms / temp
   |
   | 再读 temp + weight
   v
[Kernel C: multiply weight]
   |
   | 写 output
   v
GM: final input
```

这个路径的主要问题不是“公式复杂”，而是：

- kernel 多
- 中间张量多
- GM 和计算核心之间来回搬运更多
- 调度和同步开销更大

### 3.2 当前版本访存路径示意

当前版本把这些步骤折叠到一个 Triton kernel 中：

```text
GM:
  read  input
  read  residual
  read  weight
    |
    v
[Single Fused Triton Kernel]
  - fp32 add
  - fp32 reduction
  - rsqrt
  - multiply weight
    |
    v
GM:
  write updated residual
  write normalized output
```

和 baseline 相比，当前版本的访存特征变成：

- 计算链更短
- 中间结果更多停留在 kernel 内部
- 减少多 kernel 之间的外存往返
- 减少框架层调度开销

---

## 4. 优化点在图里的位置

### 4.1 优化点一：融合执行

优化前更像这样：

```text
add  -->  reduction  -->  normalize  -->  multiply weight
 |         |              |               |
GM往返     GM往返         GM往返          GM往返
```

优化后变成：

```text
add + reduction + normalize + multiply weight
                    |
                    v
          one fused Triton kernel
```

效果：

- 少了多次中间结果写回/重读
- 少了多次 kernel launch
- 先把时间从 `102.61248 us` 降到 `21.09964 us`

### 4.2 优化点二：多行 `program` 映射

初版 Triton 更接近“一次处理 1 行”：

```text
program 0 -> row 0
program 1 -> row 1
program 2 -> row 2
...
program 255 -> row 255
```

当前版本在 `hidden <= 1024` 时采用 `8 rows/program`：

```text
program 0  -> rows 0..7
program 1  -> rows 8..15
program 2  -> rows 16..23
...
program 31 -> rows 248..255
```

这个优化直接改变了两件事：

1. program 数量从 `256` 降到 `32`
2. 同一个 program 读入的 `weight` 可以同时服务 `8` 行

也就是说，对 `hidden=1024` 这个热点 case：

- 初版 Triton：每行都要单独摊一份 `weight`
- 当前版本：`weight` 的读取成本被 `8` 行均摊

如果按“每行的逻辑访存量”去看：

```text
1 row/program  : x + residual + weight + write residual + write output
               = 5H

8 rows/program : x + residual + (weight / 8) + write residual + write output
               = 4.125H
```

这里 `H = hidden size`。  
这说明当前版本不仅调度更少，而且把 `weight` 的访存摊薄了。

### 4.3 优化点三：hidden size 分档

当前实现不是固定一种并行度，而是按 hidden size 分档：

```text
hidden <= 1024  -> 8 rows/program
hidden <= 2048  -> 4 rows/program
hidden <= 4096  -> 2 rows/program
hidden >  4096  -> 1 row/program
```

这项优化的本质是：

- 小 hidden：尽量提高 program 的工作密度
- 大 hidden：避免一次吃太多行导致资源紧张

这让实现既能优化热点 case，又不至于只对单一尺寸有效。

### 4.4 优化点四：FP32 reduction 保留在 fused kernel 内

当前 kernel 内部执行的是：

```text
load fp16/bf16 -> cast to fp32
fp32 add
fp32 square_sum
fp32 rsqrt
fp32 multiply weight
cast back to output dtype
```

这意味着：

- 性能优化不是靠牺牲 reduction 精度换来的
- 归一化的数值稳定性保住了

对应精度结果：

- `MERE = 2.993750e-08`
- `MARE = 9.337066e-04`
- 结论：`PASS`

---

## 5. 优化效果示意图

### 5.1 端到端性能提升图

```text
torch baseline       : 102.61248 us
   |
   | 4.86x
   v
初版 Triton          : 21.09964 us
   |
   | 2.67x
   v
优化版 v1 (4 rows)   :  7.89536 us
   |
   | 1.48x
   v
当前版 v2 (8 rows)   :  5.32332 us
```

等价地说：

- 当前版相对 torch baseline 提升 `19.28x`
- 当前版相对初版 Triton 提升 `3.96x`
- 当前版相对 v1 再提升 `1.48x`

### 5.2 核内指标改善图

```text
初版 Triton  ------------------------------> 当前版 v2

Task Duration     21.020 us   ->   5.620 us
GM->UB bandwidth   2.34 GB/s  ->   8.91 GB/s
UB->GM bandwidth   1.17 GB/s  ->   8.39 GB/s
Vector usage      10.22%      ->  31.92%
Vector wait       34.42%      ->  31.59%
```

这说明优化生效的位置不只是“少 launch 几次”，而是：

- 搬运效率更高了
- 向量单元更忙了
- 单个 kernel 的工作密度更高了

---

## 6. 一页汇报版示意图

如果你想在汇报里只放一张图，推荐直接用下面这张：

```text
                    fused_add_rmsnorm

          input ------------------------------\
                                               \
          residual -----------------------------+--> [ Fused Triton Kernel ]
                                               /      - fp32 add
          weight -----------------------------/       - fp32 reduction
                                                      - rsqrt
                                                      - multiply weight
                                                      - dual writeback
                                                              |
                                                              |
                         +------------------------------------+------------------+
                         |                                                       |
                         v                                                       v
                residual <- input + residual                         input <- RMSNorm(input + residual) * weight


优化位置：
1. 把 add / reduction / normalize / multiply 融到一个 kernel 中
2. `hidden <= 1024` 时使用 `8 rows/program`
3. `weight` 在 8 行之间复用，摊薄访存成本
4. 保持 fp32 reduction，不牺牲精度

优化效果：
- 102.61 us  ->  5.32 us
- 相对 torch baseline: 19.28x
- 相对初版 Triton:    3.96x
- Vector usage: 10.22% -> 31.92%
```

---

## 7. 适合你讲解时直接说的话

可以直接这样介绍这张图：

“这个算子先做 `residual += input`，再对更新后的 `residual` 做 RMSNorm，最后把结果写回 `input`。优化前，计算更像是多段 kernel 串起来，中间结果需要多次往返外存；优化后，我们把 `add + rmsnorm + 双输出更新` 融到一个 Triton kernel 里，并针对热点 case `(256,1024,float16)` 采用 `8 rows/program` 的多行调度，让一个 program 同时处理 8 行数据并复用同一份 weight。最终平均耗时从 `102.61 us` 降到 `5.32 us`，相对 torch baseline 提升 `19.28x`，而且精度仍然通过校验。” 
