# Source sweep, Nov 17 2026 (window: published / merged / updated on or after Nov 14)

Base for every "applies" call: release/v0.5.23 297e54fd (Oct 28), judge image nvcc 13.0, our tree wt-pl9q
(patch-PL9q3 399,250 B, so about 0.75 KB of patch budget is left). Elasticities from RESEARCH_LOG: first wave 0.60,
decode 0.49 (fixed step cost 0.34, 12.7 ms/step), later-turn prefill 0.17. The judge samples greedily.
Method: `gh` read-only on public repos (sgl-project/sglang: 287 PRs merged since Nov 14, 600 open PRs updated since
Nov 14, keyword-filtered, plus full-text searches for muse / dflash / layernorm-sp), WebFetch / WebSearch with
generic queries. Nothing was built and nothing ran on a GPU. The only local runs were CPU reads of an existing
JIT `.so` (cuobjdump + a throwaway scanner in /tmp).

## Leads

Columns: FW = prefill first wave, DS = decode step cost, LT = later-turn prefill, MEM = memory.

| # | Source / date | Claim | Mechanism | What we would do | FW | DS | LT | MEM |
|---|---|---|---|---|---|---|---|---|
| 1 | [sglang #50799](https://github.com/sgl-project/sglang/pull/50799) (open, Nov 16) | ptxas through CUDA 13.2 can silently miscompile register-input (RS) wgmma. NVIDIA lists it as a known issue in 13.2u2, fixed in 13.3 | Code after an RS wgmma can overwrite the wgmma's A registers while it is in flight. Wrong answers depend on timing, so tests rarely catch them. The PR adds `kernels/jit/utils/wgmma_rs_hazard.py` (304 lines): it reads the build's SASS with cuobjdump, follows loops and predicated waits, and refuses a build when an instruction writes registers that a pending wgmma still reads | **Correctness, not speed.** The judge JIT-compiles with **nvcc 13.0** (affected range). Both of our wgmma kernels read A from registers: `nvfp4_experts_ptx.cuh` (`wgmma_n32/n48/n64`, A = 4 regs) and `verify_attention.cuh` (`wgmma_pv`, A = P regs). My crude scan of the Nov 15 route-rows build (`research/b65/sass/cur/...route_rows.so`) found 128 RS HGMMA in 36 groups (`DEPBAR.LE gsb0, 0x1` pipelining) and **0 candidate hazards** (linear pass + one pass over every back-edge; scanner at `/tmp/sweep17/scripts/rs_scan3.py`). This does not prove the current PL9q builds clean. Next step: run the upstream checker (CPU only, cuobjdump in okc-serve) on the current tree's builds of every variant (route_rows, rows8/16/32, lending, verify_attention) | risk | risk | risk | - |
| 2 | [sglang #50802](https://github.com/sgl-project/sglang/pull/50802) (open, Nov 16) | Muse bf16 MoE on Hopper: MoE block 133.5 -> 111.0 us at 1 token (H200 EP8); "H100 saves the same 22 to 39 us per block" | `fused_post_expert_norm_weighted_sum` falls back to ~10 small torch kernels below 32 tokens (`_MIN_TOKENS_FOR_FUSED = 32`). The PR runs the Triton kernel at every size: the combine drops from 23-37 us to < 5 us, results are batch-invariant, and outputs differ by at most one bf16 rounding (fp32 accumulation in both paths) | **Applies to our layers 0 and 61** (BF16 experts; Hopper path `_forward_triton` -> fallback; checked in base; our patch does not touch `muse_spark_bf16_moe.py` or the finalize file). Hit whenever a verify forward has < 32 tokens, i.e. 1-3 requests (1-user rung always; 4-user mean batch 3.4). Gain: about 45-60 us of a 12.7 ms step, so -0.4% on those steps, about +0.05-0.15% score. Cheapest form is one line, `_MIN_TOKENS_FOR_FUSED = 0` (~0.6 KB diff; the budget is tight). Precision is not lower; the bits change by at most 1 bf16 ulp in two layers. Confirm the layer 0 / 61 call path in wt-pl9q first | - | small | - | - |
| 3 | [sglang #50924](https://github.com/sgl-project/sglang/pull/50924) (open, Nov 17) | Prune the unused last-layer FFN in prefill: -3% prefill on Qwen2.5-7B | Runs the final FFN and final norm only on each request's last-token rows; KV writes are unchanged, bitwise-equal KV and logits. Opt-in env, dense Qwen only, no spec decode / TP > 1 | **Already known**: parked Nov 16 22:55 (RESEARCH_LOG l.3934) for the RULES "skipped work" wording, at about +1% score. New: upstream calls it "mathematically equivalent computation pruning". It is not merged, so stock is unchanged and the rule ambiguity stands. No action unless the rules question is resolved | ~+1.5-2.5% of prefill | - | same | - |
| 4 | [sglang #50800](https://github.com/sgl-project/sglang/pull/50800) / [#50801](https://github.com/sgl-project/sglang/pull/50801) (open, Nov 16-17) | Grouped NVFP4 W4A16 MoE for Hopper: 2-3x faster than Marlin from 2K tokens; DSR1 prefill 1.76x on 8xH100 | Lossless repack of ModelOpt NVFP4, RS wgmma, device-side route plan (graph-safe), one-IMAD E2M1 decode (`*0x1084`, from onnxruntime) | **Nothing to take.** At its own 16K point (DSR1 EP8, H200) it reaches ~166 TFLOPS (8,694 us for 1.44 TFLOP per rank); ours is ~560 TFLOPS (2.94 ms per 16K chunk at the 4096x4096 Muse expert shape). The `0x1084` decode trick is already in our `dequant()`. Decode reference: ~3.3 TB/s at 128 tokens (H200), if useful to compare. Its test "progress while another kernel holds SMs" is the same concern as lending / pipelined co-scheduling | no | no | no | - |
| 5 | [sglang #50002](https://github.com/sgl-project/sglang/pull/50002) (merged Nov 15), [#50228](https://github.com/sgl-project/sglang/pull/50228) (open, Nov 13-17), [#50389](https://github.com/sgl-project/sglang/pull/50389) (merged Nov 15), [#45220](https://github.com/sgl-project/sglang/pull/45220) (open, Oct 20; not in our notes) | Fused all-reduce sites: removing the staging copy saves ~20 us per site at 4K tokens (H200, ~12% of the site); #45220 saves ~1 us per layer at <= 16 rows (B300 TP4) | (a) The GEMM writes its partial straight into the symmetric / peer-mapped buffer (`apply_into` / `mm(out=)`). (b) The consumer kernel (norm / residual) reads the peers' partials and adds them as it loads; a sequence number is published with a stream memory op, no SMs (#50389, TP2). (c) #45220: the all-reduce sits inside the attention-boundary kernel, fp32 sum in rank order = bit-exact with the 1-shot push AR. (d) #50228: fused sites inside the decode CUDA graphs, sharing pull semaphores with stock CAv2 | Reference designs for **queue #5** (decode collectives fused with neighbours, 1-3 us per site). Our log already cites #50002 / #47174 (l.3320); #45220, #50389 and #50228 are new and show the bit-exact form and the graph-capture form. Cost: 6-10 KB of patch, which does not fit the current budget without cuts | - | +1-2% (queue #5 estimate) | small | - |
| 6 | [arXiv 2611.11402](https://arxiv.org/abs/2611.11402) "Relief" (Nov 8) | Per-step load balancing of replicated experts approaches the LP optimum in a few integer-halving passes; CUDA kernel + HW engine | Splits each replicated expert's TOKENS between its copies at every layer of every decode step | Nothing to do. Decode is weight-bound, so splitting tokens doubles weight reads; our replicas move whole experts, and the 4-pass greedy is within 0.01 of the LP (Nov 16). Token splitting in prefill is what lending already does | - | - | - | - |
| 7 | [Baseten, DSV4.1 Flash](https://www.baseten.co/blog/how-to-make-flash-models-even-faster-optimizing-deepseek-v41-flash-1017-fast/) (Nov 10, just before the window) | PDL: the next kernel prefetches weights into L2 during the previous kernel's tail; fused router (-2.7 ms decode) | `cudaGridDependencySynchronize` / trigger; fully graph-captured decode | Reference for **queue #6** (L2 prefetch of dense slices during the experts' AR). PDL works on sm90 and inside CUDA graphs (launch attribute). No number for PDL alone | - | +<=1.3% (queue #6) | - | - |
| 8 | [arXiv 2611.05642](https://arxiv.org/abs/2611.05642) (Nov 3) | TP all-reduce fused into an FP8 GEMM via NVSwitch in-switch reduction hides 54-68% of the AR; GEMM 5-22% slower than `_scaled_mm` (4xH100, video DiT) | NVLS / in-switch reduce of output tiles while later tiles compute | Low. Prefill o_proj is BF16 and is already pulled in place (PL9); decode sites are 1-3 us. Note only | - | low | - | - |

## Checked, known or not applicable (with reason)

- SGLang Muse items already in our notes: #50508 Marlin tile density (log l.3371; our NVFP4 layers do not use Marlin.
  Its numbers come from the same base and loads: +1.55% frontier, yet -1.81% at 4 users, about +-2% noise per
  rung), #50432 (l.3394), #49728 ring-buddy (intel.md; SM10x / FlashInfer only, same idea as our replicas), #50065
  expert TP (SM10x, -12.6% at c32), #50740 draft KV ring (intel.md; fa4 / trtllm_mha only, KV not binding at 0.15),
  #50032 batch-1 host work (intel.md), #48948 / #50084 / #45895 (log), #47517 / #47561 / #47636 (Blackwell).
- #50244 DFlash sparse verify: sampled (top-k) batches only, and the judge is greedy. N/a.
- #50621 DFlash2 fused selection, #50587 compact verify: SM100 / Kimi only.
- #49818 o_proj + reduce-scatter in one CUTLASS kernel (SM100, +1-1.8% over a pull): our PL9 pulls the o_proj
  partial in place. N/a on Hopper.
- #47985 (Nov 2) non-NVFP4 pre-expert norm overlapped with routing (layers 0 / 61): unvalidated upstream, a few us.
  Skip.
- #50741 (merged Nov 17) stream disconnect poll per chunk (-10-25% at high concurrency): the regression came from
  #46586, which is not in our base; base polls `is_disconnected()` only on the non-stream path / timeout. N/a.
- Scheduler / HiCache: #50548 (SWA admission retry; costly only with external-linker lookups), #50469 / #49644 /
  #49666 / #47126 (write_back or buffer-only modes, Rust tree core), #50743 (unified memory), #50213 / #50858
  (new flags not in base), #50883 gc idle freeze (new flag not in base), #50400 (sampling flags; greedy). N/a.
- #50570 FA4 SM90 FP8 WGMMA (head_dim 512; Muse is 64), #51031 / #49928 NVFP4 KV (lossy), #50397 wheel bump
  (image is fixed), #41496 / #50906 / #50926 layernorm-SP for NPU / GLM / Qwen4 (no change to the Muse path), #50766
  / #50747 AgentX launch syncs (GB300 / MI355X; the H200 entry is still the Oct 19 one: TP8/EP8, hicache 120).
- z-lab/dflash: no commits since Aug 18. facebookresearch/sgl-muse-mega: last commit Nov 12 (long context to 1M
  rope rows), before the Nov 16 sweep.
- TensorRT-LLM blogs: only new item is blog 33 "NVFP4 MLA" (Nov 16, fixed Nov 17): 4-bit KV + attention for MLA on
  Blackwell, lossy. N/a. (ISER-MoE and dense DWDP, Nov 11, were in the Nov 16 sweep.)
- LMSYS: latest posts are Nov 12 (consortium) and Nov 13 (NIM); nothing technical after Nov 5 (Muse megakernel,
  covered).
- Baseten blog: the index shows no dates. Fetched the two candidates individually: "Agentic inference optimization"
  (Oct 2, updated Nov 2; agent-written B200 engine, not lossless) and DSV4.1 Flash (Nov 10, row 7). Baseten labs:
  Nov articles are RL only. Modal: Nov 13 company post only. Wafer: latest post Sep 1.
- HF daily papers: Nov 14 none relevant; Nov 16: MMFlash (VLM spec decode), agent batch makespan (client side), n/a;
  Nov 17: BitDecoding-FP4 (lossy KV), LoopFill (looped transformers), n/a. arXiv searches for Nov 2026: MoE load
  balancing (only Relief), TP / SP prefill overlap (none), MoE speculative decoding (none newer than Sep), agentic KV
  reuse (none). At most 5 actionable papers were requested; only 2611.11402 and 2611.05642 are close, and neither is
  actionable.

## Could not access / limits

- Nothing was blocked. The Baseten blog index lacks dates (worked around per post). HF papers pages list titles
  only, so those relevance calls are inferred from titles. The LMSYS index is JS, so it was searched rather than
  listed. arXiv was searched, not browsed listing by listing, so a Nov 2026 paper with unusual wording could be
  missing.
