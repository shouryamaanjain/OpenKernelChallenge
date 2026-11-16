# Web intel b68: MoE decode collectives and long-chunk prefill on 8x Hopper (2026-11-16)

All numbers are author or vendor claims. Fit assumes 8x H200 NVSwitch3 (multicast capable), TP8 attention +
EP8 experts, our persistent NVFP4 expert kernel, and the base tree's CustomAllReduceV2 (Lamport 1shot/2shot push,
SM90 table, fused MoE-finalize + AR). Messages are ~8-64 KB at c1 (8 verify tokens) and ~1-4 MB at c32 (256
tokens), so c32 is bandwidth-bound. Multi-GPU timing is measurable only on the judge.

## A. Decode findings

| # | Finding | Claimed gain, hardware | Fit for us |
|---|---|---|---|
| D1 | **Barriers dominate small all-reduces.** The speed-of-light latency is 2 x L2 RTT + one remote store = 1.40 us. Each NCCL LSA barrier costs >1 us, about 40% of a ~5 us all-reduce. Fix: sentinel/LL one-shot without barriers. [arXiv 2607.16100](https://arxiv.org/html/2607.16100v1), artifact `ss16118/low-latency-nccl` | 11.0 to 2.37 us (4x GB200); vLLM ITL -9 to -11% at TP8 | High as an audit target. Our push AR is already barrier-free, so look for remaining barriers and fences in the fused paths. |
| D2 | **GB300 megakernel lessons for this model family.** A GPU-wide fence costs 0.4 us on an idle SM but **3.6-4.0 us with TMA loads in flight**, and each expert exchange paid ~3.6 us per layer. A one-way flag takes ~1.9 us, GPUs drift up to 4 us apart, and polls queue 1.0-2.6 us behind bulk weight copies. Experts are N-sharded, so the trailing all-reduce becomes fp4 AG + bf16 AG, which is bit-exact with EP numerics. [LMSYS 2026-11-05](https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/) | bs1 517 to 1,109 tok/s; verify 10.9 to 5.3 ms (8x GB300) | High for the fence/poll facts: check whether our persistent NVFP4 kernel fences while TMA is streaming. The full megakernel is too large a port here. |
| D3 | **SGLang Low-Latency Mode.** The o_proj GEMM epilogue publishes tiles to peers with NVLink multicast stores. With PDL, the MoE reduction releases the next layer's first projection as soon as it starts polling. [LMSYS 2026-10-18](https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode), repo `sgl-project/sgl-nvidia-mega` (SM103/107 only) | decoder layer 96.8 to 68.4 us at 1 request; +12-38% per-user decode at 1-8 concurrency (GB300) | High for the ideas (epilogue push + PDL early release). The code is Blackwell-only. |
| D4 | **Write GEMM partials straight into the AR symmetric buffer** (SGLang #50002). This removes the staging copy, which was ~12% of a fused site at 4K tokens. | H200 TP4 | High; cheap. Check that our o_proj and expert finalize write in place. |
| D5 | **multimem.ld_reduce + epilogue (residual/norm/quant) + multimem.st as one kernel** (SGLang #48563, **SM90, measured on H200**). Per site at hidden 5376, TP8 stock to fused: 128 tok 24.3 to 15.2 us; 512 tok 48.2 to 30.3 us; 2048 tok 189 to 91 us. | TTFT -13 to -22% e2e (4x H200) | **High at c32** and in prefill; small at c1. Opt-in, gemma-specific; the kernel pattern ports. |
| D6 | FlashInfer/TRT-LLM Lamport one-shot AR + residual + RMSNorm (+FP8/NVFP4 quant). [vLLM fusion docs](https://docs.vllm.ai/en/stable/design/fusions/), [FlashInfer](https://docs.flashinfer.ai/generated/flashinfer.comm.allreduce_fusion.html), [TRT-LLM min-latency blog](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog1_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.html) | 5-20% (vLLM estimate); SM90 supported; small token counts only | Medium. We already have equivalents (layer-boundary fusion #46137). Check every one of the 4 sites per layer is fused. |
| D7 | **TP-shard replicated weight reads** (router, latent) for 18-256-row verify batches, plus an fp32 multicast AG; shared experts and their AR go on a side stream before routed GEMM1 (SGLang #48584). Below 18 rows, the gather costs more than it saves. | GB300 | Medium at c32 if we have replicated per-layer weights of several MB. Not for c1. |
| D9 | **Balance activated experts, not tokens** (METRO). [arXiv 2512.09277](https://arxiv.org/abs/2512.09277) / TEMPO models per-GPU makespan: memory-bound below **~156-168 tokens/expert**. [arXiv 2608.13057](https://www.alphaxiv.org/abs/2608.13057.md) | METRO decode latency -11 to -22% vs EPLB (8x A100). TEMPO: decode +4-6%, p99 TPOT -15.6% (EP8); no gain on DeepSeek-V3. | High at c1-c8: it validates expert lending and is a better objective for the lending planner (max activated replicas per GPU). Less at c32, where most experts are active on every rank. It also shrinks the skew that shows up as AR wait time. |
| D10 | **Lossless verify budgeting for MoE spec decoding.** EVICT truncates the draft by benefit vs a profiled verify-cost table [arXiv 2605.00342](https://arxiv.org/abs/2605.00342); EcoSpec prices the marginal experts [arXiv 2607.12696](https://www.alphaxiv.org/abs/2607.12696.md); MoE-Spec [2602.16052](https://arxiv.org/abs/2602.16052). | EVICT 1.21x avg over EAGLE-3 (lossless); EcoSpec up to 1.62x | Medium. Truncating a DFlash block is easy. Needs a verify-latency(L) table from a judge run. Risk: lower acceptance. |
| D11 | **Megakernels.** MPK [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1): 1.1-1.4x vs SGLang/vLLM on 8x H100, overlap ablation ~9%. Hazy TP: +22% vs SGLang at large batch [Hazy](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main) | | Ceiling only. Not feasible in 3 days. |
| D12 | MonoMoE: persistent FP8 decode MoE that prefetches weights across experts [arXiv 2609.04244](https://www.alphaxiv.org/abs/2609.04244) | 1.54x at B=1; TPOT -18.7% (H200) | Low-medium. Compare with our NVFP4 kernel. |
| D13 | Moebius: on 8x H200 (Qwen3-235B), TP-attention + TP experts beats DP-attention + EP by ~1.5x at small batch; crossover around batch 128-256 (abstract/snippet). [arXiv 2606.26607](https://arxiv.org/abs/2606.26607) | | Confirms: keep TP attention for c<=32. Do not move to DP attention. |
| D14 | NCCL 2.27 symmetric kernels: up to 9x lower small-message latency vs 2.26 [NVIDIA](https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27). vLLM picks them for small (<=16K) and >=128K tensors at 8 GPUs. | | Low. At most one microbenchmark against our push AR. |
| X | Ladder-Residual: 29% at TP8 70B [arXiv 2501.06589](https://arxiv.org/abs/2501.06589). MoE-as-dense-GEMM: loses at <=48 tokens and is B200 only. | | **Excluded.** Ladder-Residual changes the model function; dense-GEMM MoE does not fit our hardware or token counts. |

## B. Prefill findings (16K-token chunks)

- **P1 Fused multimem AR/RS + norm** (D5, #48563 on H200 TP8): 2048 tok 189 to 91 us, 8192 tok 561 to 331 us
  per site. TokenWeave [arXiv 2505.11329](https://arxiv.org/abs/2505.11329) (`microsoft/tokenweave`) does
  multimem RS + RMSNorm + AG on **2-8 SMs** and overlaps two token "waves". It claims 1.28x latency and 1.19x
  throughput on 8x H100, for >=1024 tokens. Fit: high. Our SP prefill already uses RS/AG; the gain is the
  fused multimem kernel that leaves SMs for the GEMMs.
- **P2 SP crossover:** upstream measured the SP vs replicated crossover at about **1024 tokens** on this
  deployment (GB300 TP4). Below that, replicated is 7-17% faster (#48947, `--layernorm-sp-min-tokens`, already
  in our tree). The H200 TP8 crossover is likely higher, so tune it on a judge check run.
- **P3 Dispatch/combine overlap inside one kernel:** Weave [arXiv 2609.21483](https://www.alphaxiv.org/abs/2609.21483)
  (4x H100, EP4, 2k-16k tokens, batch 1) uses a runtime cost model to split SMs between comm and compute and
  chunks tokens. It claims 2.01x MoE-layer vs Comet, and notes that 8 chunks cost 27% GEMM efficiency. Comet
  claims 1.96x layer / 1.71x e2e [paper](https://seed.bytedance.com/en/public_papers/comet-fine-grained-computation-communication-overlapping-for-mixture-of-experts).
  FlashMoE claims up to 6x on 8x H100, but runs FP32 against FP16 baselines [arXiv 2506.04667](https://www.arxiv.org/abs/2506.04667).
  DeepGEMM Mega MoE (Apr 2026, FP8xFP4, symmetric memory) does not state its arch support
  [repo](https://github.com/deepseek-ai/DeepGEMM). Fit: medium. With TP attention our tokens are already
  replicated, so the overlap target is the combine reduce, not dispatch.
- **P4 Per-layer hot-expert replication for prefill:** ISER-MoE uses NVLS multicast copies of hot experts per
  layer, overlapped with the shared expert; output is bitwise unchanged. It claims +6.9% req/s and a 1.23x MoE
  kernel on GB200; needs CUDA 13.1 and Blackwell. [TRT-LLM blog32](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog32_ISER-MoE_In-Switch_Expert_Replication_for_Load-Balanced_MoE_Prefill.md).
  DWDP prefetches remote experts with the copy engine and wins at >=16K tokens; context latency -14%
  [blog19](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.md).
  Fit: medium. These are the push/multicast analogue of our lending. In prefill, balance tokens: TEMPO says
  costs are compute-bound above ~160 tokens/expert.
- **P5 Layout:** for single-node TP MoE, in-flight permute plus a persistent down projection is best for
  prefill, and token-major is best for decode. Up to ~2x MoE FFN vs expert-major (abstract only)
  [ICML'26 WS](https://icml.cc/virtual/2026/75111). SonicMoE fuses the gather into the GEMM prologue and the
  scatter into the epilogue: 1.86x vs ScatterMoE on H100 [arXiv 2512.14080](https://arxiv.org/pdf/2512.14080).
  Fit: medium for the route-row path.
- **P6 FP4 on Hopper:** there are no FP4 tensor cores. W4A8 kernels (LiquidGEMM, 1.12-1.63x vs TRT-LLM W4A8
  [arXiv 2509.01229](https://arxiv.org/abs/2509.01229)) need FP8 activations, which is **not lossless** vs a
  bf16-activation reference. Excluded unless the reference uses FP8 activations.

## C. Top 5 by expected decode gain (my estimates, not measured)

**At 1 request** (comm is ~30% of layer time):
1. **Epilogue push + consumer fusion + PDL early release** (D3, D4, D6): GEMM/finalize write partials into peer
   or symmetric slots, and the reader fuses residual + norm + next-GEMM prologue. The next kernel prefetches
   weights while it polls. Est. **5-12%** of step time.
2. **Fence and barrier audit** of the persistent NVFP4 kernel and the fused AR sites (D1, D2): no GPU-wide fence
   while TMA is in flight, and no polls queued behind bulk copies. Est. **3-8%**.
3. **Activated-expert balancing in lending** (D9): objective = max activated replicas per GPU. This also cuts AR
   wait skew. Est. **3-10%**.
4. **Lossless verify-length budgeting** (D10). Est. **0-15%**, depending on acceptance; needs a cost table.
5. **Megakernel** (D2, D11): 1.1-2.1x ceiling, out of reach (too large a port).

**At 32 requests** (256 tokens, ~1-4 MB per collective):
1. **multimem two-shot AR fused with residual + RMSNorm (+quant)** on SM90 (D5, P1): 128 tok 24.3 to 15.2 us and
   512 tok 48.2 to 30.3 us per site on H200 TP8. Est. **5-10%**.
2. **Fewer bytes per collective:** RS, then norm/router on 1/8 of the rows, then AG; or N-sharded expert output +
   AG (D2). Est. **3-6%**.
3. **TP-shard replicated weight reads + multicast AG** for 18-256 rows (D7). Est. **1-4%**.
4. **Side-stream overlap** of shared expert + its AR with the routed GEMMs (D7). Est. **2-5%**.
5. **Epilogue push + PDL** (as at c1). Smaller relative gain. Est. **2-4%**.
