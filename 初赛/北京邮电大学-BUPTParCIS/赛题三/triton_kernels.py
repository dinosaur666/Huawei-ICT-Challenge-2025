import triton
import triton.language as tl

BLOCK_SIZE = 1024

@triton.jit
def fused_post_process_kernel(
    topk_logits_ptr,      # [Batch, K] 原始未缩放 Logits
    topk_indices_ptr,     # [Batch, K] 对应的原始词表索引
    output_tokens_ptr,    # [Batch] 输出结果
    temps_ptr,            # [Batch] 温度
    min_p_ptr,            # [Batch] Min-P 阈值
    top_p_ptr,            # [Batch] Top-P 阈值
    top_k_ptr,            # [Batch] 这里的 top_k 是作为 mask 阈值使用
    seed, 
    offset,
    stride_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)
    row_start = row_idx * stride_row
    
    # 偏移量计算
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    
    # === 1. 加载 Logits 并应用 Temperature ===
    T = 1.0
    if temps_ptr is not None:
        T = tl.load(temps_ptr + row_idx).to(tl.float32)
        T = tl.maximum(T, 1e-5) 
    
    # 加载 Raw Logits (来自 topk 的结果)
    logits = tl.load(topk_logits_ptr + row_start + offsets, mask=mask, other=-float('inf')).to(tl.float32)
    logits = logits / T

    # === 2. 高效 Softmax (在 Top-K 窗口内) ===
    max_val = tl.max(logits, 0)
    exp_logits = tl.exp(logits - max_val)
    sum_exp = tl.sum(exp_logits, 0)
    probs = exp_logits / (sum_exp + 1e-9)

    is_kept = mask

    # === 3. 各种采样策略 Masking ===
    if top_k_ptr is not None:
        k_val = tl.load(top_k_ptr + row_idx)
        is_kept = is_kept & (offsets < k_val)

    # Min-P Masking
    if min_p_ptr is not None:
        min_p_val = tl.load(min_p_ptr + row_idx).to(tl.float32)
        if min_p_val > 0.0:
            p_max = tl.max(tl.where(is_kept, probs, 0.0), 0)
            is_kept = is_kept & (probs >= (p_max * min_p_val))

    # Top-P (Nucleus) Masking
    if top_p_ptr is not None:
        P = tl.load(top_p_ptr + row_idx).to(tl.float32)
        if P < 1.0:
            cumsum_probs = tl.cumsum(tl.where(is_kept, probs, 0.0), 0)
            prev_cumsum = cumsum_probs - tl.where(is_kept, probs, 0.0)
            is_kept = is_kept & (prev_cumsum < P)

    # === 4. 最终重采样 ===
    probs_final = tl.where(is_kept, probs, 0.0)
    sum_final = tl.sum(probs_final, 0)
    probs_final = probs_final / (sum_final + 1e-9)
    
    # 随机采样
    r = tl.rand(seed, offset + row_idx)
    cumsum_final = tl.cumsum(probs_final, 0)
    
    # 寻找第一个 cumsum > r 的索引
    sample_idx = tl.sum(tl.where(cumsum_final < r, 1, 0), 0)
    sample_idx = tl.minimum(sample_idx, n_cols - 1)
    
    # 从原始 Top-K 索引表中回写 Token ID
    final_token = tl.load(topk_indices_ptr + row_start + sample_idx)
    tl.store(output_tokens_ptr + row_idx, final_token)

def run_fused_post_process(topk_logits, topk_indices, 
                           out_buffer, temps, 
                           min_p, top_p, top_k, 
                           seed, offset,
                           batch_size=None):
    if batch_size is None:
        batch_size = topk_logits.shape[0]

    grid = (batch_size,)
    fused_post_process_kernel[grid](
        topk_logits, topk_indices, out_buffer,
        temps, min_p, top_p, top_k,
        seed, offset,
        topk_logits.stride(0), topk_logits.shape[1],
        BLOCK_SIZE=BLOCK_SIZE
    )