import torch
import torch_npu
import os
from typing import Optional, Tuple

from vllm.v1.sample.sampler import Sampler
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler, random_sample
from vllm_ascend.utils import is_310p

# [Global Config]
MAX_CAPACITY = 4096

try:
    from vllm_ascend.ops.triton_kernels import run_fused_post_process, BLOCK_SIZE as SEARCH_WINDOW
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    print("⚠️ [AscendSampler] Triton kernels not found. Falling back to native.")

class AscendSampler(Sampler):
    def __init__(self, logprobs_mode="raw_logprobs"):
        super().__init__(logprobs_mode=logprobs_mode)
        self.topk_topp_sampler = AscendTopKTopPSampler(logprobs_mode)
        
        self.global_seed = 42
        self.global_offset = 0
        self.search_window = SEARCH_WINDOW

        self.device = torch.device('npu')
        
        # === Zero-Sync Buffer Pool ===
        self.output_buffer = torch.zeros(MAX_CAPACITY, dtype=torch.int64, device=self.device)
        self.full_window_k_buf = torch.full((MAX_CAPACITY,), SEARCH_WINDOW, device=self.device, dtype=torch.int32)
        
        self.ones_buffer_fp32 = torch.ones(MAX_CAPACITY, dtype=torch.float32, device=self.device)
        self.ones_buffer_fp16 = torch.ones(MAX_CAPACITY, dtype=torch.float16, device=self.device)
        self.ones_buffer_bf16 = torch.ones(MAX_CAPACITY, dtype=torch.bfloat16, device=self.device)
        
        self.topk_logprobs_buf = torch.zeros((MAX_CAPACITY, SEARCH_WINDOW), dtype=torch.float32, device=self.device)
        self.topk_indices_buf = torch.zeros((MAX_CAPACITY, SEARCH_WINDOW), dtype=torch.int64, device=self.device)

        self.start_evt = torch.npu.Event(enable_timing=True)
        self.end_evt = torch.npu.Event(enable_timing=True)
        self.global_count = 0

        print(f"🚀 [AscendSampler] Hybrid-Precision Pipeline Initialized (Win={SEARCH_WINDOW}).")

        if HAS_TRITON:
            self._warmup_triton()

    def _warmup_triton(self):
        try:
            run_fused_post_process(
                self.topk_logprobs_buf[0:1], 
                self.topk_indices_buf[0:1], 
                self.output_buffer[0:1], 
                self.ones_buffer_fp32[0:1], # temps
                None, # min_p
                self.ones_buffer_fp32[0:1], # top_p
                self.full_window_k_buf[0:1], # top_k
                0, 0
            )
            # torch.npu.synchronize()
        except Exception as e:
            print(f"⚠️ Triton Warmup Failed: {e}")

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # 1. Greedy Fast Path
        if sampling_metadata.all_greedy:
            return logits.argmax(dim=-1), None

        # 2. Triton Hybrid Path Check
        batch_size = logits.shape[0]
        can_use_triton = (
            HAS_TRITON and 
            batch_size > 0 and 
            sampling_metadata.max_num_logprobs is None
        )

        if can_use_triton:
            try:
                return self._run_fast_hybrid(logits, sampling_metadata), None
            except Exception as e:
                print(f"⚠️ [AscendSampler] Triton Hybrid Path Failed: {e}. Falling back to native.")
                # pass

        # 3. Fallback to Native
        return self._run_fallback(logits, sampling_metadata)

    def _run_fast_hybrid(self, logits, meta):
        self.global_count += 1
        self.start_evt.record()

        batch_size = logits.shape[0]
        
        # === Step 1: Prepare Params (Zero-Sync) ===
        # Temperature
        temps = meta.temperature
        
        # Top-P (Scalar -> Tensor)
        top_p = meta.top_p

        # Top-K (Scalar -> Tensor)
        top_k = meta.top_k

        # Min-P (Logic Extraction)
        min_p = None
        if meta.logitsprocs:
            for proc in meta.logitsprocs.non_argmax_invariant:
                if hasattr(proc, 'min_p'):
                    val = proc.min_p
                    if isinstance(val, (float, int)):
                        min_p = torch.full((batch_size,), val, device=self.device, dtype=torch.float32)
                    elif isinstance(val, torch.Tensor):
                        min_p = val.expand(batch_size).to(torch.float32)
                    break

        # === Step 2: Global LogSoftmax (Python/AclNN) ===
        logprobs = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)

        # === Step 3: Top-K Reduction (Python/AclNN) ===
        # Top-K needs slice
        top_val_view = self.topk_logprobs_buf[:batch_size]
        top_idx_view = self.topk_indices_buf[:batch_size]
        
        torch.topk(logprobs, k=self.search_window, dim=-1, sorted=True, out=(top_val_view, top_idx_view))

        # === Step 4: Triton Fused Kernel ===
        current_offset = int(self.global_offset)
        self.global_offset += batch_size
        
        run_fused_post_process(
            top_val_view,       # Logits (actually LogProbs now)
            top_idx_view,       # Indices
            self.output_buffer, # Output
            temps, 
            min_p, 
            top_p, 
            top_k, 
            int(self.global_seed), 
            current_offset
        )

        self.end_evt.record()
        self.end_evt.synchronize()
        
        elapsed_ms = self.start_evt.elapsed_time(self.end_evt)
        if self.global_count % 50 == 0:
            print(f"⏱️ [Sample Execution] Batch: {batch_size} | Time: {elapsed_ms:.4f} ms")

        return self.output_buffer[:batch_size]

    def _run_fallback(self, logits, meta):
        # Native Pipeline (Standard vLLM logic)
        logits_processed = self.apply_temperature(logits, meta.temperature, meta.all_random)
        if meta.logitsprocs:
            for processor in meta.logitsprocs.non_argmax_invariant:
                logits_processed = processor.apply(logits_processed)
        return self.topk_topp_sampler.forward_native(
            logits_processed, meta.generators, meta.top_k, meta.top_p
        )
    
class AscendTopKTopPSampler(TopKTopPSampler):
    """Fallback Native Implementation."""
    def _apply_top_k_top_p(self, logits, k, p):
        if not is_310p() and p is not None and k is not None and 1 <= int(k.max()) <= 1024:
            return torch_npu.npu_top_k_top_p(logits, p, k)
        if p is None and k is None:
            return logits
        
        probs = logits.softmax(dim=-1)
        probs_sort, _ = probs.sort(dim=-1, descending=False)
        if k is not None:
            top_k_count = probs_sort.size(1) - k.to(torch.long)
            top_k_count = top_k_count.unsqueeze(dim=1)
            top_k_cutoff = probs_sort.gather(-1, top_k_count)
            no_top_k_mask = (k == logits.shape[1]).unsqueeze(dim=1)
            top_k_cutoff.masked_fill_(no_top_k_mask, -float("inf"))
            elements_to_discard = probs < top_k_cutoff
            logits.masked_fill_(elements_to_discard, -float("inf"))
        if p is not None:
            cumprob = torch.cumsum(probs_sort, dim=-1)
            top_p_mask = cumprob <= 1 - p.unsqueeze(dim=1)
            top_p_mask[:, -1] = False
            top_p_count = top_p_mask.sum(dim=-1).unsqueeze(1)
            top_p_cutoff = probs_sort.gather(-1, top_p_count)
            elements_to_discard = probs < top_p_cutoff
            logits.masked_fill_(elements_to_discard, -float("inf"))
        return logits

    def forward_native(self, logits, generators, k, p):
        logits = self._apply_top_k_top_p(logits, k, p)
        logits_to_return = None
        if self.logprobs_mode == "processed_logits":
            logits_to_return = logits
        elif self.logprobs_mode == "processed_logprobs":
            logits_to_return = logits.log_softmax(dim=-1, dtype=torch.float32)
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        return random_sample(probs, generators), logits_to_return