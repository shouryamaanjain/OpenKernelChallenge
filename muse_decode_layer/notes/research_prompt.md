# Deep research brief: fastest possible single-GPU decoder-layer kernels on NVIDIA H200 (Hopper, sm_90a)

## Who is asking and why
We are competing in a GPU kernel-optimization challenge (the "Muse Spark Open Kernel Challenge", problem
  `muse_decode_layer`). We must compute one full transformer decoder layer (attention + MoE) for LLM *decode* on a single
  NVIDIA H200 (sm_90a, 132 SMs, 4.8 TB/s HBM3e, 50 MB L2, 227 KB shared memory per SM, CUDA 13), as fast as possible, under
  strict precision rules. Everything is replayed as a CUDA graph with a cold L2 before every replay. We are at 1.95x over
  SGLang's baseline and need concrete, implementable techniques (with code links, numbers and the exact tricks) that can
  close a ~20% gap. Please prioritize primary sources: GitHub code, papers, NVIDIA docs/blogs, CUTLASS examples, conference
  talks, and measured numbers on H100/H200.

## The computation (per step, T tokens; T = 1, 8, 16, 32, 128, 256)
- x [T, 8192] BF16 -> fused QKV+gate GEMV/GEMM: W [2304, 8192] BF16 (we store it losslessly compressed at 12 bits/weight)
- Attention: GQA, paged KV cache in FP8 E4M3 with per-tensor scale, page size 1 (every token is its own page: pure
  gather), contexts ~80K tokens; "sliding" layers attend a 2048-token window, "full" layers attend all ~80K tokens.
  Decode (q_len 1, batch 1/16/32) and speculative "verify" (q_len 8, batch 1/16/32). RoPE + QK RMSNorm on q/k, new k/v
  written to the cache as FP8. Queries may be rounded to FP8 E4M3 (as FA3 does), not coarser.
- O-proj [8192, 1024] BF16; residual stream FP32; RMSNorms; 
- Router: sigmoid(0.177 * h @ R^T) + bias, top-8 of 256 experts (DeepSeek-V3 "noaux_tc"-style), R is FP32 (may be
  run as BF16 hi+lo pair with FP32 accumulation).
- "Pooler" down-projection [4096, 8192] BF16 -> RMSNorm -> MoE on 4096-dim tokens.
- MoE: expert-parallel shard of 32 local experts (of 256). Each expert: W13 [8192 (gate+up), 4096] and W2 [4096, 4096]
  in **NVFP4** (FP4 E2M1 codes, one FP8 E4M3 scale per 16 weights, one FP32 global scale per expert) = 4.5 bits/weight,
  ~28 MB per expert; activations BF16; SiLU(gate)*up; per-token weighted sum of experts (routing weights).
  Routing is skewed: e.g. at T=256, 23 local experts active with token counts [103, 39, 36, 32, 26, 23, 19, 19, 10, 10,
  7, 6, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1]; at T=32: 10 experts [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]; at T=1: 2 experts.
- "Unpooler" up-projection [8192, 4096] BF16 (for T <= 8 only the first 1024 output rows are needed), RMSNorms, residual.

Rules that constrain solutions: weights must stay at their precision (NVFP4 stays NVFP4, BF16 stays BF16) but may be
repacked and **losslessly compressed**; dequantizing in-kernel is fine; activations must stay BF16 where SGLang keeps
BF16 (so no FP8 activations for the GEMMs); every key must be attended (no sparse attention); CUDA-graph capturable; no
caching of outputs across calls.

## Where our time goes on the H200 (per layer, microseconds; "floor" = bytes / 4.8 TB/s)
| load (T) | ours | floor | MoE kernel | dense GEMV/GEMMs | attention | norms/glue |
|---|---|---|---|---|---|---|
| decode T=1 sliding | 78.7 | 40.0 | 29 (57 MB) | ~46 incl. overlap | 6.4 | 7.5 |
| decode T=16 sliding | 142 | 77 | 70 (198 MB) | 60 | 8.9 | 15 |
| decode T=32 sliding | 171 | 85 | 96 (283 MB) | 66 | 11.7 | 16 |
| verify T=8 sliding | 119 | 62 | 61 (170 MB) | 47 | 8.3 | 15 |
| verify T=128 sliding | 275 | 127 | 158 (453 MB) | 72 (cuBLAS) | 14.8 | 20 |
| verify T=256 sliding | 354 | 144 | 220 (651 MB) | 90 (cuBLAS) | 15.6 | 31 |

Key measured facts:
1. Our MoE kernel is **compute/latency-bound on H200**, not DRAM-bound: with the weights served from L2 (no DRAM cost)
   it takes the same time (223 us at T=256 on H100 vs 220 us on H200). It runs at ~2.9-3.0 TB/s effective. Profile
   (ncu, H100): issue slots 48% busy, 3 warps/scheduler (1 CTA/SM, 384 threads: 8 consumer warps + producer/TMA,
   loader, reducer, helper warps; setmaxnreg 224/56), stalls: long-scoreboard 19%, fixed-latency dependency 15%, math
   pipe throttle 9%, wgmma wait ~7%. The FP4->BF16 dequant (8 integer ops + 4 HMUL2 per 8 weights, codes pre-arranged
   so a mask puts E2M1 bits into BF16 exponent/mantissa positions and a bf16 multiply applies scale*2^126) is ~26% of
   all samples. Small-N path (<=8 tokens/expert) uses mma.sync m16n8k16 with split-K over 8 warps + a reducer warp;
   larger experts use wgmma m64nNk16 with A (weights) from registers ("RS"), N <= 64 tokens per pass.
   mma.sync m16n8k16 throughput measured ~11.8 cycles/SMSP on H100.
2. Dense GEMVs at T <= 32 (our own TMA + wgmma kernels over a 12-bit lossless weight format) reach only ~2.7 TB/s on H200.
3. Kernel-boundary bubbles: we chain ~9 kernels with Programmatic Dependent Launch; the MoE kernel occupies the whole
   register file (1 CTA/SM) so the next kernel cannot co-reside to prefetch. Under a saturating weight stream every
   dependent memory round trip costs ~2.5-5 us (queueing behind ~93 KB in flight per SM), which made an in-kernel
   grid-wide routing step (router GEMV -> top-8 -> schedule) slow.

## Research questions (answer each with concrete techniques, code pointers, and numbers where possible)

### A. Hopper W4A16 / NVFP4-weight MoE and GEMV/GEMM kernels at small batch (highest priority)
1. What are the fastest known kernels for **FP4 (E2M1) or INT4 weights x BF16/FP16 activations** on H100/H200 at
   M (tokens per expert) = 1..128, K = 4096, N = 4096..8192? Survey and compare: vLLM Marlin / Marlin-MoE (fused_marlin_moe),
   Machete (vLLM, Hopper), CUTLASS 3.x mixed-input GEMM (example 55_hopper_mixed_dtype_gemm, "LUT"/"shuffled" layouts),
   TensorRT-LLM fused MoE kernels for W4A16 / W4AFP8 on Hopper (the "fine-grained mixed input" path and any
   min-latency MoE kernels), FlashInfer cutlass_fused_moe, SGLang's MoE kernels, LMDeploy/TurboMind, ExLlamaV2/V3,
   Triton-based MoE (e.g. "fused_moe" autotuned), GPTQ/AWQ kernels, any NVFP4-on-Hopper emulation kernels.
   For each: achieved fraction of HBM bandwidth vs batch size, instruction count per dequantized weight, how the
   weights are pre-shuffled, how scales are applied (per-16 or per-group), whether they use wgmma with register A,
   ldmatrix tricks, warp specialization / ping-pong, persistent tile schedulers, stream-K, split-K reduction strategy.
2. **Cheapest possible FP4 E2M1 -> BF16 conversion on sm_90** (no native FP4 tensor cores on Hopper). Known bit tricks
   (lop3 / prmt / magic-number), lookup tables in registers via prmt, conversion to FP16 vs BF16, folding the FP8 block
   scale, converting two or four values per instruction, using the FP8 conversion instructions (cvt with e4m3/e2m1
   variants on sm_90?), and whether any approach gets below ~1.5 integer ops per weight. Also: can the per-16 block
   scale be applied after the MMA (e.g. K-slices of 16 with separate accumulators) more cheaply than before it?
3. How do the best kernels **hide the dequant cost behind the tensor cores** when N (tokens) is small (8..64)? E.g.
   2-warpgroup ping-pong, producer warps that dequantize into shared memory for SS-wgmma, interleaving decode of tile
   k+1 with wgmma of tile k, register double-buffering for RS-wgmma, how many consumer warps per SM, registers per thread.
4. MoE-specific scheduling for skewed routing at decode: grouped GEMM tile schedulers, work stealing, expert-major vs
   token-major, how gate/up (W13) and down (W2) phases are pipelined without a grid-wide barrier per expert, fusing the
   SiLU*up and the top-k weighted combine, avoiding a second pass over weights when an expert has >64 tokens.
   Look at DeepSeek's DeepEP low-latency kernels, DeepGEMM grouped GEMM (masked/contiguous layouts), FlashDMoE
   ("fully fused distributed MoE in a single kernel", 2025), MegaBlocks, ScatterMoE, Tutel, "MoE-Lightning",
   and any 2025-2026 papers on low-latency MoE decode.

### B. Whole-layer "megakernels" / persistent kernels for decode latency
1. Hazy Research's low-latency Llama megakernel ("Look Ma, No Bubbles!", 2025) and their follow-ups; CMU's Mirage
   Persistent Kernel (MPK); ThunderKittens; NVIDIA's own persistent / "programmatic dependent launch" guidance;
   "Event Tensor"/task-graph megakernel compilers; any open-source megakernel that includes MoE.
   Extract: how they schedule instructions across SMs, how they track dependencies (counters, semaphores, polling cost),
   how they overlap the next operator's weight loads with the current operator, shared-memory paging, measured bubble
   savings, and pitfalls (deadlock, mbarrier reuse, i-cache pressure).
2. Measured costs on H100/H200 of: grid-wide synchronization via global atomics (latency under heavy DRAM load),
   PDL launch overhead and griddepcontrol semantics, kernel launch gaps inside CUDA graphs, L2 hit latency under load,
   memory-request queueing when ~100 KB/SM of TMA loads are in flight, cp.async.bulk.prefetch.L2 behavior.
3. Techniques to get a grid-wide reduction result (e.g. router logits, RMSNorm statistics) to all SMs with minimal
   latency while the memory system is saturated (dedicated control SMs, DSMEM within clusters, multicast, flags).

### C. Attention decode with an FP8 paged KV cache, page size 1
FlashInfer (decode/prefill with FP8 KV), FlashAttention-3 FP8 decode and its scheduler metadata, FlashMLA, POD-Attention,
LeanAttention (stream-K for decode), FlashDecoding / FlashDecoding++: how to reach peak bandwidth with per-token page
gathers (page size 1), split-KV heuristics for batch 1..32 x 2048-token windows and 80K contexts, GQA head packing,
q_len=8 (speculative verify) handling, fused RoPE / QK-norm / KV-write prologues, and minimum achievable latency for a
~1-34 MB KV read.

### D. Dense skinny GEMV/GEMM on H100/H200 (M = 1..256, K = 8192, N = 1024..8192, BF16 weights)
Best known kernels and achieved TB/s at M = 1, 8, 16, 32 (e.g. TensorRT-LLM gemv plugins, FastGEMV, "Flash-GEMV",
Marlin-style for BF16, cuBLASLt/nvjet heuristics, split-K and stream-K). TMA vs cp.async vs ld.global.nc, multicast,
L2 eviction-priority hints, how many bytes in flight per SM are needed on H200, and how to avoid the write-back tax of
dirty L2 lines. Also, for M = 128..256, whether a custom wgmma GEMM beats cuBLAS when fused with a lossless weight decode.

### E. Lossless weight compression for bandwidth-bound inference
DFloat11 (2025, Huffman-coded BF16 exponents, GPU decode), ZipNN, NeuZip, Huff-LLM, ECCO, "lossless LLM weight
compression GPU decompression throughput" — compression ratios on real BF16 LLM weights and, critically, **GPU decode
throughput vs. the HBM bandwidth of an H200** (does decode keep up with 4.8 TB/s at batch 1-32?). We currently use a
fixed-rate 12-bit format (8 low bits + 3-bit exponent offset from a per-tile base + sign; escapes for outliers, ~0.02%).
Is there a fixed-rate or block-adaptive ~10-11 bit scheme with very cheap decode (a few integer ops per weight)?
Is lossless compression of NVFP4 codes/scales worthwhile (note: in our weights the FP4 codes look uniformly random;
scales are log-normal)?

### F. The challenge itself
Any public write-ups, blog posts, repos, Discord/forum discussions or talks about the "Open Kernel Challenge" /
"Muse Spark" kernels (openkernelchallenge.dev), especially public explanations of techniques used for the
`muse_decode_layer`, `muse_moe_w4a16`, `muse_attention_decode` or `muse_bf16_proj` problems. (Public material only.)

## Output format we need
- A ranked list of the 10-15 most promising techniques for closing a ~20% gap, each with: expected gain mechanism,
  evidence (numbers, links), implementation sketch for sm_90a (PTX/CUDA level), risks.
- For questions A2/A3: the exact instruction sequences (PTX or CUDA intrinsics) used by the fastest public FP4/INT4
  dequant + MMA inner loops, and their instructions-per-weight.
- Links to specific source files/lines (GitHub permalinks) rather than repository front pages.
- Explicitly flag anything that would violate the precision rules above.
