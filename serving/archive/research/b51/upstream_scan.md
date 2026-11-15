# b51 upstream scan (2026-11-15): SGLang after 297e54fd, MegaMoE for LN-SP, vendor MoE-prefill notes

Scope: our base 297e54fd (release/v0.5.23). `release/v0.5.23` head == base; there is no `release/v0.5.24+` branch yet.
Base and main diverge at 2a7987f9 (2026-10-27); main has 1524 commits since (head a51b0e2b, 2026-11-15).
Labels: [H] high, [M] medium, [L] low confidence. "patch-U" = /home/ubuntu/okc-work/serving/patch-U.diff.
PR links are https://github.com/sgl-project/sglang/pull/N.

## A. Upstream SGLang after the base (merged on main unless marked OPEN)

Paths with no post-base commits: `layers/muse_spark/*` (one refactor, #48781), `kernels/jit/csrc/gemm/marlin_moe/`,
`moe_runner/marlin.py`, `fused_marlin_moe.py`, `torch_symm_mem.py`, `pynccl_wrapper.py`. So upstream has nothing new
for the Hopper Marlin NVFP4 path. Almost all Muse NVIDIA work targets Blackwell (TRT-LLM runner, SM10x).

### A1. Worth doing or checking (ranked by expected value on 8xH200 TP8/EP8, Marlin NVFP4, DFlash greedy)

| PR | Date | What it does | Measured gain stated | Applies to us? | Backport size |
|---|---|---|---|---|---|
| #48111 | 11-04 | `SGLANG_SPEC_TP_SYNC` default `all` -> `init`: drops the per-step rank-0 broadcasts of spec decisions | Not measured in PR. #48948's GB300 profile: the two DFlash broadcasts cost ~350 us host/step (stock 681-715 us vs 333-344 us without) | YES. At base, greedy DFlash broadcasts twice per step: `dflash_worker_v2.py:2229` (ACCEPT_GREEDY) and `:2360` (TARGET), via `spec_tp_sync.py:134-137`; default `environ.py:1582` = "all". Not in patch-U. Logits are all-gathered, so argmax is identical on every rank. Risk: the judge may count it as "skipped work"; check RULES.md. [M] | +11/-6, 2 files (one-line default change) |
| #43906 | 11-03 | Scheduler: decide "middle chunk" from the batch's `chunked_req` instead of `Req.inflight_middle_chunks` | Bug fix. Under the hybrid-SWA joint prefill budget, a parked chunk plus a smaller admitted request left the counter high, so the final chunk ran as a middle chunk and its first token was not committed | Likely. Muse is hybrid SWA, and the base has the counter (`scheduler.py:4330`) and the SWA joint budget (`mem_cache/prefill_budget.py:171,375`). Could cost TTFT or stall at c16/c32 with long prompts. Reproduce locally first. [M] | +76/-124, 18 files (5 non-test) |
| #44823 | 11-13 | Park a chunked-prefill continuation when its chunk or KV budget is spent, and stop admission behind it | Fix for `Prefill out of memory ... allocate 16384 tokens` when running decodes' reserved headroom drives `remaining_total` negative | Yes when the KV pool is tight (c32, 16K chunks, HiCache). Robustness, not speed. [M] | +147/-13, 7 files |
| #47685 | 11-10 | DFlash: top up decode KV pages for the whole batch on allocation steps (`SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES`) | DEP32: decode step p50 13.9 -> 13.7 ms; +4.1% tok/s/GPU from one run (inconclusive) | Yes (DFlash decode, any GPU). Small. [M] | +80/-1, 4 files |
| #47678 | 11-05 | DFlash: fill the decode-prep length buffers in bulk | `prepare_for_decode` 1162 -> 774 us median (DEP16 nsys) | Yes. Host-side, so it helps only if host time is exposed. [M] | +10/-21, 1 file |
| #47641 | 11-03 | One-warp-per-token CUDA MoE router, which replaces the Muse JIT routing kernel | MuseSpark (256 experts, top-8) router alone on B200: T=1024 2.70 -> 1.97 us; T=16384 16.8 -> 10.7 us. "H200 gains are larger." | Yes, if our routing still uses `muse_spark_routing` (`muse_spark.py:836`). About 62 x 6 us = 0.4 ms per 16K chunk (<0.2%); about 45 us per decode step (~0.5%). [M] | +1554/-2694, 23 files (port only `route_warp.cuh` + `moe_route_warp.py` + `muse_spark_routing.py` +27/-19) |
| #48947 | 11-12 | `--layernorm-sp-min-tokens N`: extend passes with <= N tokens run replicated, not SP | GB300 TP4 TTFT: 128 tok -14.4%, 256 tok -17.3%, 512 tok -7.0%. Crossover ~1024 tokens; neutral above | ALREADY in patch-U (`layernorm_sp_min_tokens`). [H] | +176/-22, 9 files |
| #50508 OPEN | 11-14 | Muse Marlin tile size from global expert density (divide routes by `global_num_experts` under EP) | "aggregate serving benchmark score +1.55%" on 8 GPUs TP8/EP8 at base 297e54fd: c1 +3.48%, c4 -1.81%, c16 +2.09%, c32 +2.50% | ALREADY in the local clone's uncommitted tree (`sglang/.../muse_spark_fp4_moe.py:56-65,421-427`) and in our earlier patches. patch-U replaces Marlin with its own kernel. Note that someone else is tuning this exact base on this workload shape. [H] | +11/-3, 2 files |
| #46654 | 11-02 | Skip `--prefill-decode-interval` while nothing is decoding | DSV4.1 B200: 122,880-token prompt TTFT 2.546 -> 1.187 s (-53%); removes ~100 ms idle gaps between chunks | Only if we set `--prefill-decode-interval` (the flag is editable; patch-U does not use it). [H] | +59/-11, 4 files |

### A2. Open PRs on Muse / DFlash that matter (not merged; ideas or reference code)

| PR | What it does | Stated gain | Applies to us? |
|---|---|---|---|
| #48785 OPEN | Keep the all-SWA DFlash2 draft's KV on the target's SWA slots instead of its own full-length pool | GB300 TP4: draft KV 18.89 -> 4.36 GB; `max_total_num_tokens` +15.2%; +4.56% output tok/s on a capacity-bound multi-turn 60K-context workload (cache hit 45.5% -> higher) | Probably, and it fits our prefill-dominated, HiCache-bound workload. Draft = 5 layers x 8 KV heads x 128 = 10,240 elements/token, 31% of the target's 16 full layers x 16 x 64 x 2 = 32,768 (`rig/hf/{draft,target}/config.json`). The PR reads the draft through trtllm_mha's SWA page table (Blackwell); Hopper needs the FA3/our verify path. +748/-22, 18 files. [M] |
| #49728 OPEN | Ring-buddy expert replication for Muse (`--ep-num-redundant-experts 256 --ep-dispatch-algorithm ring`) | B300 TP8/EP8 DFlash: c1 +1.2%, c8 +8.4%, c32 +8.0% tok/s | Not as is: it doubles the per-rank expert weights (+~56 GB/GPU on H200), which breaks the +2 GB rule. It confirms that decode EP imbalance is worth ~8% (same idea as our expert lending). [H] |
| #50065 OPEN | Expert TP (`--ep-size 1`) for Muse NVFP4 via `flashinfer.comm.tp_moe_finalize_rmsnorm` | B300 TP8: c1 +2.8%, c8 -0.6%, c32 -12.6% | No: the score is a geometric mean, and FlashInfer 0.7.3 is not in the judge image. [H] |
| #47174 OPEN | Fused all-reduce + norm boundary (1-shot/2-shot push on the CAR-v2 push plane) | Per layer (o_proj -> boundary -> pre-expert GEMM): SM107 TP8 1.02-1.09x; GB300 TP8 c1 1.16x | Possibly. The push plane and multicast exist on H200 (`muse_spark.py:1157`). Only SM10x was measured. +1306/-361. [L] |
| #47517 / #47561 / #47636 OPEN | Blackwell decode: fused AG+norm+FP4 quant; routing metadata on the router stream; TF32 cluster split-K router GEMM | 1-2.6% per layer (SM107) | No (TRT-LLM runner, CuTe DSL SM10x). [H] |
| #48948 OPEN | DFlash: side-stream context projection plus a one-kernel verify commit | Greedy: -0.3 to -0.9% verify step | Marginal. [M] |
| #45613 OPEN | SM90 NVFP4 MegaMoE via FlashInfer (see B) | H200 vs DeepEP+DeepGEMM FP8: prefill TTFT 1.34x, decode ITL 1.13x; vs SM90 FP8 MegaMoE: 0.98x / 1.06x | No: FP8 activations (lossy) and FlashInfer main >= #6517 (not in the judge image). [H] |

### A3. Checked and judged not useful for us

- #46724 (10-31) fused Muse MoE finalize + 2shot_push AR. Kernel 1.25-1.40x at M=64-1024 (TP8, SM107/GB300). It is
  built on the TRT-LLM runner's finalize; patch-U already has its own finalize, so the Hopper Marlin path gains nothing.
  +504/-134. [M]
- #49365 / #49382 (11-11 / 11-13) CAR-v2 refactors (single-word epoch, shared symmetric workspace). The PR reports
  "within +-0.8%" (no gain) and they are large (+518/-631, +1463/-879). Skip. [H]
- #47129 (B200 projection dispatch), #42654 / #48174 (NVFP4 deferred finalize; shared-expert finalize; Muse has no shared
  experts, `muse_spark.py:475`), #48263 (SiLU+NVFP4 activation quant; W4A4 only), #49497 / #46213 (FlashInfer autotune
  and MegaMoE workspace), #49524 (multi-node multimem logits AG), #46720 (CUTLASS SP workspace, which is Blackwell-only:
  `kernels/ops/communication/sp_collective_gemm.py:99-100`): all Blackwell or multi-node. [H]
- #48871 (11-09) skips the swizzled NVFP4 blockscale copy on Marlin. Already done for Muse at
  `muse_spark_fp4_moe.py:206-208`. [H]
- #46186 (radix top-k for sampled verify), #48367 (Gumbel draft sampling), #47512 (SM100 softmax/argmax): sampled paths
  only, and the judge decodes greedily. #47765 (fused simulated-acceptance overwrite): only for `SGLANG_SIMULATE_ACC_LEN`.
  It would make the local rig more realistic (88 -> 37 us/round less sim overhead at bs1) but does not help the judge. [H]
- #47200 (+4808/-363) "generic CUDA runtime fast paths": EAGLE/MTP family, behind `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION`.
  The idea of verifying on vocab shards (skip the full-logit all-gather; R1, -3.6 to -8.1% if disabled) could transfer to
  greedy DFlash verify. [M]
- #45683 (10-30) Muse launch defaults: on Hopper, NVFP4 MoE defaults to `marlin` and memory fraction to 0.85; on
  SM100/103 with LN-SP and EP == TP > 1, MegaMoE is auto-enabled. Information only. [H]
- #49658 / #49649 shortest-prefill-first aging and HiCache-staged prefixes (opt-in policy, no benchmark). #50311
  unified-memory admission host work (H200 Qwen3.5-4B; claims no throughput gain). [M]
- #49704 / #47371 (AMD Muse, 11-10/11-12): plain-Triton Muse verify kernels (`kernels/ops/attention/gqa_verify_splitkv.py`:
  8 query tokens, GQA 8, HD64, FP8 KV, page 16; `swa_verify_splitkv.py`; `dflash_block_splitkv.py`; FP8 P.V in
  `gqa_verify_splitkv_2kv.py`, which is lossy). They are portable to NVIDIA, but patch-U already has a CUDA verify-attention
  kernel. Useful only as a cross-check. MI355X AgentX c28: TPOT 3.71 ms, 16,220 tok/s/GPU. [M]
- #50016 (11-13) bumps sgl-deep-gemm to 0.2.8. The base pins 0.2.3.post2 and FlashInfer 0.7.2 (`python/pyproject.toml:41,80`);
  wheel bumps cannot ride in a python/-only patch. [H]

## B. `--enable-megamoe-for-layernorm-sp`: what it is and whether it fits H200 + NVFP4

What it does (local clone at base):
- Flag doc (`arg_groups/fields/parallel.py:253-261`): "fused MegaMoE for Muse Spark NVFP4 TP4/EP4 or TP8/EP8 LayerNorm-SP
  prefill ... Decode retains the FlashInfer TRT-LLM MoE runner and all-reduce, sharing expert weights ... Requires
  --enable-layernorm-sp, DeepGEMM with post-expert normalization, NVLink/NVSwitch." [H]
- Validation (`arg_groups/layernorm_sp_hook.py`):
  - Requires `--enable-layernorm-sp` (:22-27) and Muse only (:128-129).
  - Requires `--moe-runner-backend flashinfer_trtllm` (:167-171). That is a Blackwell-only runner, and
    `muse_spark_fp4_moe.py:144-154` forces Marlin below SM100.
  - Requires `--moe-a2a-backend none|flashinfer` (:157-161), because "MegaMoE performs its own dispatch/combine".
  - Incompatible with mixed chunk (:46-50).
  - Per-rank token capacity: `ceil(chunk/tp) <= SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` (:58-63, :194-209).
  - Prefill can use breakable CUDA graphs if the largest bucket >= chunk (:72-93).
  - Without MegaMoE, Muse SP needs FlashInfer A2A with BF16 payload (:101-106, :162-166). [H]
- Kernel library: DeepGEMM (`layers/muse_spark/muse_spark_megamoe.py`, docstring :1-7).
  - Kernels: `deep_gemm.nvfp4_mega_moe` (mma `nvfp4xnvfp4`) or `deep_gemm.bf16_mega_moe` (:451/:453).
  - Called with `weight_layout="trtllm"`, so it aliases the TRT-LLM-shuffled weights and scales (:76-138) and adds
    almost no weight memory.
  - Muse's per-expert post-norm runs in-kernel (:439-442).
  - Symmetric buffers come from `deep_gemm.get_symm_buffer_for_mega_moe` over the EP group (:274-316).
  - NVFP4 quantizes the BF16 activations to NVFP4 in `mega_moe_pre_dispatch(group_size=16)` (:406-421), so the math is W4A4.
  - The tile override was tuned "on GB300" (:24-27). [H]
- What it does to the SP collectives (`models/muse_spark.py:888-918`):
  - Without MegaMoE, the expert block is an explicit FlashInfer A2A: `sp_dispatcher.dispatch` -> `experts.forward_dispatched`
    -> `combine`. The dispatcher is built at :1171-1189 with `enable_sp_prefill_a2a=True`.
  - With MegaMoE, `forward_megamoe` takes the BF16 sequence shard and returns the combined sequence shard. Dispatch,
    GEMM1, SwiGLU, GEMM2, post-norm, the top-k weighted sum and combine all run in one persistent DeepGEMM kernel over
    NVLink symmetric memory.
  - So it replaces exactly our expert-input all-gather + output reduce-scatter. The attention-side g/g-bar
    (`layernorm_sp.py:206-285`) stays, and so do the qkv all-gather and o_proj reduce-scatter. [H]
- Hopper support: NO for the Muse path.
  - Muse MegaMoE needs `flashinfer_trtllm` (SM100), TRT-LLM weight layouts and W4A4.
  - In sgl-deep-gemm, `fp8_fp4_mega_moe` and `bf16_mega_moe` dispatch only `arch_major == 10` and are
    `DG_HOST_UNREACHABLE` otherwise (https://github.com/sgl-project/DeepGEMM/blob/release/v0.2.8/csrc/apis/mega_moe.hpp
    L366-402, L510-531). [H]
- DeepGEMM's SM90 MegaMoE (`fp8_mega_moe`, `csrc/apis/sm90_mega.hpp` L26-47, L167-181 on the same tag) is FP8-only:
  - FP8 E4M3 weights with a 128x128 block recipe, and `use_fp8_dispatch` is asserted.
  - In-tree wiring is `layers/moe/mega_moe_sm90.py:28-39, 56-83, 97-149` (DeepSeek-style `w13_weight_scale_inv`), and
    `arg_groups/mega_moe_hook.py:38-48` says "SM90 GPU (block-FP8 experts) or SM100 (MXFP4/NVFP4)".
  - Muse shapes would fit (expert hidden 4096 %512, intermediate 4096/64 = 64 <= 64).
  - But NVFP4 -> FP8 128x128 weights is not exact, and FP8 activations are lower precision than stock's Marlin W4A16.
    That violates the Nov-11 lossless rule. [H]
- Upstream for Hopper NVFP4: #45613 OPEN "SM90 NVFP4 MegaMoE via FlashInfer" (flashinfer-ai/flashinfer#6343, #6517).
  - NVFP4 weights with FP8 activations. The weight transform is claimed exact (scales rebalanced).
  - H200 TP8/attn-DP8/EP8 DSV4-Flash: prefill TTFT 1.34x and decode ITL 1.13x vs DeepEP+DeepGEMM FP8; ~parity with SM90
    FP8 MegaMoE.
  - Needs FlashInfer main (the judge image has 0.7.2), and A8 is lossy for us. Not usable. [H]
- Takeaway for us: MegaMoE itself is unusable. What can be reused is its structure: replace the 0/1 AG + RS around the
  experts with a routed BF16 dispatch/combine.
  - Expected link bytes: P(a given other rank holds >= 1 of a token's 8 experts) = 1 - C(224,8)/C(256,8) ~ 0.66, so a
    lossless BF16 A2A moves ~0.66x the AG bytes on dispatch and ~0.66x the RS bytes on combine. My arithmetic. [M]
  - FlashInfer's NVLink one-sided A2A is the base's own lossless BF16 option (`SGLANG_MOE_NVFP4_DISPATCH=0`). Whether it
    runs on SM90 (it uses fabric handles) is unverified. [L]

## C. Vendor notes on MoE prefill (TensorRT-LLM tech blogs, NVIDIA, 2026)

Blog base URL: https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/ (file names below).

- ISER-MoE: per-layer dynamic expert replication for MoE prefill (`blog32_ISER-MoE_In-Switch_Expert_Replication_for_Load-Balanced_MoE_Prefill.md`,
  updated 2026-11-11; TRT-LLM PR https://github.com/NVIDIA/TensorRT-LLM/pull/19646). [H]
  - Problem: on DSV4-Pro EP8 prefill at 8,192 tok/rank, the most-loaded/mean ratio R = 1.44 per iteration (1.20 at EP4,
    2.24 at EP24). The 4 busiest of 384 experts take 13% of routes.
  - Design:
    - The HALO-Q GPU planner runs every layer with no host step: count exchange through a symmetric buffer, then fill to
      water level T = ceil(mean load), quota repair, and local-first route rewrite.
    - Helper slots: S = 3-4 per rank.
    - Hot experts are multicast through NVLink SHARP into prebuilt aligned groups, using TMA `multimem.cp.async.bulk` from
      4 auxiliary SMs.
    - SAMI multi-port broadcast: each member pulls 1/g of the slices and multicasts them.
    - The copy overlaps the shared expert, and only "helper tiles" wait at a READY gate.
  - Numbers:
    - Planner replay removes 98.4-99.0% of the excess load (R 1.44 -> 1.006 at EP8). A static EPLB plan with the same
      slots reaches only R 1.06-1.07.
    - MegaMoE kernel with replicas: 1.21-1.52x on power-law routing; trace routing mean 1,999 -> 1,624 us (1.23x), within
      2.1% of balanced.
    - E2E prefill-only: +6.9% on GB200 (2,285 -> 2,444 req/s), +12.6% on Rubin, i.e. 99.2% of forced-balance.
    - Disaggregated agentic serving: P90 latency -3.1 to -4.3%, tok/s/GPU +1.4 to +1.9%.
    - Replicas are byte copies, and outputs matched bitwise (lossless).
    - SAMI reached 481 GB/s from 4 SMs (owner-direct: 46 GB/s/SM). Single-port CE multicast: 535/266/127 GB/s per receiver
      at g = 4/8/16.
    - HALO-Q costs 19.6-29.2 us; the copy kernel costs 129-341 us.
  - Constraints: CUDA graphs not supported; NVFP4 CuTe DSL MegaMoE only; CUDA 13.1+ for the TMA multicast copy.
  - For us (Muse on H200): an expert is 3 x 4096 x 4096 x 0.5625 B = 28.3 MB. Four copies (113 MB) take ~0.3 ms at
    ~360 GB/s. Per-rank expert work for a 16K chunk is 16384 x 8 x 6 x 4096^2 / 8 = 1.65 TFLOP, about 3 ms.
    So per-chunk lending is hideable, which matches our "expert lending" sim (-29%).
  - Muse has no shared expert to hide the copy behind. Overlap would have to come from attention or the previous layer.
  - Whether H200 (sm_90) has the TMA multimem bulk copy is unverified. `multimem.st` from SMs or copy-engine P2P are the
    fallbacks. [L]
- Related papers (cited by ISER):
  - UltraEP (https://arxiv.org/abs/2606.04101): exact post-gating per-layer rebalancing with relay fan-out; 94.3% of
    force-balanced, 1.49x over no balancing, R 1.30-4.01 -> 1.01-1.04 (up to 256 GPUs). [H]
  - MegaFlux (https://arxiv.org/abs/2610.00671): replicas computed as their weights stream in, inside the CuTe DSL
    MegaMoE; 8xB200 forward geomean 1.45x (max 2.14x); vLLM DSV4-Pro prefill e2e 1.13-1.26x. [H]
- DWDP: Distributed Weight Data Parallelism (`blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.md`). [H]
  - Design: attention DP; experts sharded; the remote experts of layer l+1 are pulled with copy-engine `cudaMemcpyAsync`
    (no SMs, no collective sync) while layer l's MoE and layer l+1's attention run; ping-pong prefetch buffers.
    TensorList grouped GEMM avoids a 34 us local+remote merge copy (~3%). Round-robin slicing against source-CE
    contention adds +8% TPS/GPU in short compute windows.
  - Numbers:
    - Roofline (DSR1 GB200, bs1): T_compute/T_prefetch = 0.62 @8K, 1.52 @16K, 4.77 @32K; DWDP beats DEP from about 16K.
    - Context-only iteration latency: 1319.9 -> 1131.6 us (-14.3%; sync cost 12.3% and communication 9.6% removed,
      partly lost to power throttling).
    - E2E: 1.06-1.10x TPS/GPU at <= 90 TPS/user, but median TTFT rises (2.5 -> 8.3 s at 20-30 TPS/user).
  - Dense DWDP (`blog31_Dense_DWDP_...Vera_Rubin_NVL72.md`, 2026-11-11) also shards attention and shared weights,
    gathering them 2 layers ahead. It frees 52.7 GiB/GPU (Kimi-K3) and gives +6.1-19.1% TPS/GPU (median 12.5%) on
    agentic load. [H]
  - For us: not applicable. Muse remote experts per layer at DWDP8 are 7/8 x 256 x 28.3 MB = 6.3 GB, ~17 ms per layer at
    ~360 GB/s, against ~22 ms of per-rank expert compute for a 16K-token DP chunk. That is borderline.
    Double buffering needs ~12.7 GB/GPU, which breaks the +2 GB rule.
    Attention-DP puts a whole 74K prompt on one GPU, so c1/c4 TTFT would be ~8x worse. My arithmetic. [M]
- One-sided NVLink AlltoAll (`blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.md`):
  dispatch/combine reach ~80% of NVLink peak at EP8 with enough tokens (GB200). An NVFP4 payload is 28% of BF16 bytes
  (lossy for us). Supports the routed-BF16-A2A idea in B. [H]
- DeepSeek-V4 on Blackwell, agentic workload (`blog26_DeepSeek_V4_on_NVIDIA_Blackwell_...md`): [H]
  - Fused MegaMoE input prep (quantize plus writing activations, scales, ids and weights into the symmetric buffers in one
    kernel) and DeepGEMM MegaMoE: +15.3% throughput on B200 TP4/EP4.
  - PDL on producer -> consumer boundaries.
  - "SWA scratch reuse": blocks of the current long-prefill chunk that fall outside the final window are needed only by
    the current layer, so they map to per-layer reusable scratch. The SWA pool then does not hold the whole chunk.
    Relevant to our SWA-pool sizing with 16K chunks and 46 SWA layers of window 2048.
  - Per-pool cache metrics, `per_request` SWA retention for agent turns, tuned pool ratios.
  - Host path: per-block (not per-token) hashing, native block-key hashing, no re-tokenization.
- MoE as dense GEMM (`blog24_MoE_as_Dense_GEMM.md`): NVFP4 Blackwell low-latency regime, up to 1.12x at 64-208 tokens
  (TP8). Not useful under EP8 (32 local experts, nearly all active at our verify sizes). [M]
- Skip-Softmax sparse attention, up to 1.4x prefill at 128K on GB200
  (https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/).
  It is approximate, so it is excluded by the lossless rule. [H]
- NVIDIA developer blog: no 2025-2026 post found with H100/H200 MoE-prefill numbers. The relevant material is the TRT-LLM
  tech blogs above (searched developer.nvidia.com and blogs.nvidia.com). [M]
