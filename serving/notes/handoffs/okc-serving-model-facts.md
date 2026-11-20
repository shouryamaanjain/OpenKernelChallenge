---
name: okc-serving-model-facts
description: "Muse Spark Open + DFlash2 shapes, the decode-step structure under the judge's flags, and in-tree facilities for running without real weights"
metadata:
  node_type: memory
  type: reference
  originSessionId: b4eabac4-3a0e-4bb8-aefa-10559eea4986
  modified: 2026-11-11T18:59:57.529Z
---

Read from the HF configs and the 297e54fd source on 2026-11-11.

- **Target** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`: 533 GB, gated (manual) - our HF account (logged in on this box) HAS access. 62 layers, hidden 8192, 128 heads / 16 KV heads, head_dim 64; all layers MoE (256 experts, top-8, expert width 4096, pre/post expert projections 8192<->4096). Attention pattern `sFsss` repeated: 46 sliding-window layers (2048, RoPE) and 16 full-attention layers (no RoPE). NVFP4 excludes layers 0 and 61, self_attn and lm_head (those are BF16). vocab 202048. generation_config default is sampling (temp 1.0, top_k 64); what the judge sends is unknown.
- **Drafter** `RadixArk/Muse-Spark-Open-DFlash2`: 9.8 GB, public, fits on the local H100. 5 dense Qwen3-style layers (hidden 8192, 64 heads, MLP 28672), sliding window 2048, non-causal block of 8 (1 known token + 7 drafts), fed by target hidden states of layers [1,16,30,44,59]; embeddings and lm_head come from the target; "selector" rank 256 / top-k 16.
- **Decode step** (`srt/speculative/dflash_worker_v2.py: forward_batch_generation`): draft forward on bs x 8 positions -> target TARGET_VERIFY forward on bs x 8 tokens (so 8 / 32 / 128 / 256 tokens at concurrency 1 / 4 / 16 / 32) -> greedy accept -> write target hidden into the draft KV. Published acceptance ~4 tokens/step (InferenceX "golden AL" 4.05), so ~55 steps per 220-token reply.
- **MoE on H200**: `srt/layers/muse_spark/muse_spark_fp4_moe.py::_forward_marlin` = pre-norm, align, Marlin GEMM (prebuilt sgl_kernel), silu_and_mul, Marlin GEMM, fused post-norm weighted sum, then all-reduce - several launches per layer.
- **Scheduler**: prefill always preempts decode (`scheduler.py::get_next_batch_to_run`, "Run prefill first if possible"); `--prefill-decode-interval` (default off) is the existing knob to protect decode.
- **Workload analogue**: `python/sglang/benchmark/datasets/agentic_trace.py` - OpenHands/SWE-smith-style traces, first turn ~74K prompt tokens, later turns add ~1K, 220 output tokens per turn.
- **Running without weights**: `--load-format dummy` (random weights), `SGLANG_SIMULATE_ACC_LEN` (+ `_METHOD`, `_TOKEN_MODE`) to force an acceptance length, `SGLANG_SIMULATE_UNIFORM_EXPERTS` / `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS` for expert routing, `--gpu-id-step` for GPU placement. Not yet tried locally as of 2026-11-11.
- **Upstream** sgl-project/sglang main moves ~80 commits/day and already has post-base perf work in the same areas (e.g. #47685 DFlash decode KV page top-up, #48638 persistent MXFP4 decode MoE kernel for another model) - useful as a guide to what maintainers accept; the base 297e54fd is on a release branch, not an ancestor of main.

Related: [[okc-serving-track-facts]], [[okc-serving-local-env]].
