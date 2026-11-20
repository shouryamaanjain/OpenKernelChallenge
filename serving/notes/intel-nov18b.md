# Source sweep, Nov 18 2026 (b): window Nov 16 to Nov 18, 11:55 UTC

Base for every "in base?" call: the local checkout `sglang/` at 297e54fd (v0.5.23, Oct 28). Our tree is wt-pl9q9
(patch-PL9q9.diff, 399,632 B, so **368 B are left** under 400,000 B). Every lead that changes code needs cuts somewhere
else first. Elasticities used (RESEARCH_LOG): first-wave prefill 0.60, decode 0.49, later-turn prefill 0.17.

Method:
- `gh`, read-only, on sgl-project/sglang:
  - 241 PRs merged Nov 16-18 and 900 open PRs updated since Nov 16, filtered by keyword;
  - full-text searches for muse, dflash, layernorm-sp, Hopper and H200;
  - commits on main since Oct 29 touching `models/muse_spark.py`, `layers/muse_spark/`, `dflash_worker_v2.py`,
    `layernorm_sp.py`, `kernels/jit/csrc/muse_spark` and `kernels/ops/communication`.
- `gh` on vllm-project/vllm (dflash, muse and SP-prefill PRs), NVIDIA/TensorRT-LLM (Hopper / W4A16 PRs),
  facebookresearch/sgl-muse-mega, z-lab/dflash, and GitHub repo and code search for the challenge.
- A helper (Opus) swept the blogs, HF papers and arXiv (its scratch files are in `/tmp/blogsweep/`). I re-fetched the
  two items it ranked that I use here (arXiv 2611.17857, the LMSYS H200 post).
- Nothing was built and nothing ran on a GPU.

Columns: FW = first-wave prefill, DS = decode step, LT = later-turn prefill, MEM = memory.

## Ranked leads

### 1. Prefix-cache misses that chain from turn to turn on hybrid-SWA models (sglang #50059, merged Nov 17)

- **Source:** https://github.com/sgl-project/sglang/pull/50059
- **What it is:** a later turn can match the full-attention KV past the last live SWA window: a branch point. The base
  then caps the post-prefill checkpoint at that branch point (`SWAComponent.prepare_for_caching_req` returns
  `branching_seqlen`). The prompt-end SWA window therefore stays request-owned. Decode retires it
  (`ScheduleBatch.maybe_evict_swa`, which does not depend on `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS`, the
  switch the Muse hook turns off), and the finish insert stores the prompt end as an SWA tombstone. The next turn
  again matches only up to the branch point, and the misses chain.
  - The fix (+10 lines in `UnifiedRadixCache.checkpoint_into_tree`): when the checkpoint that covers the whole
    prompt made a branch insert, also insert the rest of the forward in the same checkpoint, so the prompt end is
    locked before decode starts.
- **Mechanism / claim (upstream: DSV4.1-Flash, MI355X TP2, 1 h multi-turn agentic replay at concurrency 32):**
  - turn misses 4.3% -> 1.1%;
  - P(miss | previous turn missed) 0.80 -> 0;
  - extra prefill tokens 239K -> 56K;
  - TTFT P90 -10.5%.
- **In base?** No. The base has the same branch-cap path and the `swa_branch_inserted` field, but not the fix. Muse
  (hybrid SWA) goes through `create_unified_radix_cache` with the SWA component, i.e. the class the PR fixes.
- **Adopt:** port the 10-line block to the base's `checkpoint_into_tree`; its tail differs from main (prompt-key
  split, PD repoint), so this is a hand port. About 0.7-1 KB of diff, so it needs cuts first.
- **Lossless:** yes. It changes only which KV stays cached. Prefill over a cached prefix is stock behaviour.
- **When it triggers:** upstream says only single-chunk prefills whose decode runs past one SWA window (128 tokens on
  DSV4.1, **2,048 on Muse**). So it hits a turn whose reply is longer than 2,048 tokens and which had a branch point.
  Branch points come from SWA tombstones, which are likelier at 32 users with `swa-full-tokens-ratio 0.15`.
- **Estimate (my guess):** 0 unless our replies exceed 2,048 tokens. If they do, it removes re-prefill of up to tens
  of thousands of tokens per chained miss: a few % of LT at 32 users, so up to about +0.3% score, plus TTFT-gate
  margin. Our 32-user later-turn TTFT p90 (1.41 s against 0.25 s at 16 users) fits some turns missing a large
  prefix, but this fix covers only one cause.
- **Cheapest test (CPU only):** in a recorded multi-turn replay with `--enable-cache-report`, count later turns whose
  `cached_tokens` falls at least one page short of the previous turn's prompt end, and check the previous turn's
  output length. If no reply exceeds 2,048 tokens, drop it.

### 2. Draft KV off the per-token pool: the largest memory lever left (sglang #48785 design; #49664 + #50740 ring)

- **Sources:**
  - https://github.com/sgl-project/sglang/pull/50740 (merged Nov 17)
  - https://github.com/sgl-project/sglang/pull/49664 (merged Nov 12)
  - https://github.com/sgl-project/sglang/pull/48785 (closed Nov 17 in favour of #50740)
- **What it is:** the DFlash2 drafter has 5 layers, all `sliding_attention` with a 2,048 window, and 8 KV heads x 128.
  The base still charges its KV per target token (`resolve_dflash_draft_cell_size` ->
  `kv_cache_configurator`), and the fa4 draft backend forces bf16 draft KV ("fa4 needs K.dtype == Q.dtype").
  - Per rank per token, the cost is:
    - target full layers: 16 x 2 heads x 128 B x 1 B = 4,096 B;
    - target SWA: 46 x 256 B x 0.15 = 1,766 B;
    - **draft: 5 x 1 head x 256 x 2 B = 2,560 B**;
    - total 8.4 KB, which matches our measured ~8.3 KB/token.
  - **The draft is 30% of every KV token, about 7.0 GB per rank at the 32-user rung's 2.75M tokens**, yet the draft
    only ever reads the last 2,048 tokens of each request.
  - #50740 (fa4 and trtllm_mha) keeps a per-request ring of window + block rows: 0.17 GB per rank for 32 requests
    on GB300 TP4, +19.7% target KV tokens, +5.3% throughput on a 60K shared-prefix benchmark.
  - #48785 instead placed the draft KV on the target's SWA slots, charged per SWA token. That keeps the window
    attached to the radix cache, with a HiCache host sidecar; it supported fa4 too.
- **Why it matters to us:** Nov 19 and 20 are choosing between layout D (+3.3 GB) and replica rows (1.7 GB each),
  both paid with `mem-fraction-static`.
  - With ~6-7 GB per rank freed, mem-fraction could drop about 0.045 while the pool keeps the same token count. That
    pays for D plus 1-2 rows at today's peak.
  - Using our own bench numbers (R2 +1.3%, R4 +1.9%, D EV +2.3%), that is about **+1-2% score** over the best single
    option. This is my guess.
- **Lossless:**
  - **SWA-slot form:** yes, as long as the window stays live, because the draft reads the same 2,048 keys.
  - **Ring form:** outputs are unchanged, but the drafter loses the KV of the prefix-hit part until new tokens refill
    the window. Upstream measured acceptance 7.5-17.7% lower over 2,400 tokens after a 6K hit. **Every later turn of
    our workload is a prefix hit**, so this can cost decode and is a rules question ("approximations beyond stock").
  - Prefer the SWA-slot form.
- **Adopt:** the base has no ring at all (`dflash_draft_ring.py` is absent). This means about 1,500 lines upstream
  across the dflash worker, the fa4 metadata in `flashattention_backend.py`, the KV configurator and HiCache. That is
  30-60 KB of patch: **more than a day, and far over the patch budget**. List it for completeness; not for Nov 19/20.

### 3. bf16 MoE combine below 32 rows (sglang #50802, open, Nov 16; carried over from Nov 17)

- **Source:** https://github.com/sgl-project/sglang/pull/50802 (still open, no new commits).
- **What it is:** `fused_post_expert_norm_weighted_sum` drops to about 10 torch kernels below `_MIN_TOKENS_FOR_FUSED =
  32` (`kernels/ops/moe/muse_spark_post_expert_finalize_triton.py:7`, unchanged in wt-pl9q9). Our BF16 layers 0
  and 61 call it from `muse_spark_bf16_moe.py:537` without `slot_expert_ids`, so verify passes with 1-3 requests take
  the fallback.
- **Claim:** MoE block 133.5 -> 111.0 us at 1 token (H200 EP8). The combine drops from 23-37 us to < 5 us.
- **Lossless:** at most 1 bf16 ulp in two layers; fp32 accumulation in both paths, no lower precision.
- **Adopt:** one line (`= 0`), about 0.3-0.4 KB of diff, which is at the edge of the remaining budget.
- **Estimate:** 45-60 us of a 12.7 ms step at 1 user (8 rows) and at 4 users when fewer than 4 requests are active:
  about -0.4% DS on those steps, +0.05-0.15% score (Nov 17 estimate; unchanged).

### 4. Decode all-reduce + norm fusion on Hopper: a new calibration point (sglang #51146 open Nov 18; #45220, #50389, #50228)

- **Sources:**
  - https://github.com/sgl-project/sglang/pull/51146
  - https://github.com/sgl-project/sglang/pull/50228 (open, updated Nov 18)
  - #45220 and #50389 (see sweep-nov17)
- **New fact (#51146, H200 TP8 decode at c8):**
  - Per layer boundary, the stock Hopper path is `all_reduce_1shot_push_kernel` (median 3.1 us) + `fused_add_rmsnorm`
    (median 3.3 us).
  - FlashInfer's fused `allreduce_fusion_kernel_oneshot_lamport` has a 6.7 us median but a **15.0 us mean (long
    tail)**. It is -2 to -5% output throughput at c1-c8 and -8.2% at c64 (DSV3.1).
  - The PR stops auto-enabling it on SM90.
  - Muse is not in `_FLASHINFER_ALLREDUCE_FUSION_ARCHS`, so the base never enabled it for us. **Do not enable
    `--flashinfer-allreduce-fusion-backend` on the judge.**
- **What it means for queue #5:**
  - The ceiling for fusing the norm into our push all-reduce is roughly one norm launch per site: about 2-4 us x 2
    sites x 62 layers = 0.25-0.5 ms of a 12.7 ms step, i.e. 2-4% DS, so **+1-2% score** (my guess, consistent with
    the queue #5 estimate).
  - It must be a push-style kernel; a Lamport-polled one-shot shows a tail on H200.
  - #50228 shows the form captured inside decode graphs; #50389 shows the bit-exact rank-order sum.
- **Lossless:** yes, if the rank-order sum stays the same (bit-exact, per #50389).
- **Adopt:** 6-10 KB of patch (JIT kernel + Muse call sites). **More than a day**, and over budget.

### 5. MoE finalize fused into a pushed reduce-scatter for the SP tail (vLLM #66054, open, MiniMax-M3)

- **Source:** https://github.com/vllm-project/vllm/pull/66054 (updated Nov 12)
- **What it is:** for batches of 4,096+ tokens, the residual stream stays token-sharded. A Triton kernel sums each
  token's routed rows and stores the TP-partial row straight into its owner rank's symmetric-memory mailbox. After
  a barrier, a second kernel sums the slots in rank order, adds the residual and writes the RMSNorm. This replaces
  finalize + reduce-scatter + add + norm.
- **Claim:** 8K-token mixed steps 119.7 -> 106.0 ms (-11.4%) on GB300 TP4; the sharded stream alone gives -5.6%.
- **Relation to ours:** our SP tail already writes the partial into the pull outbox (`partial_out`) and pulls it over
  CUDA IPC copies, then `torch.sum(addends)` on the main stream. What is left is one [rows, 8192] bf16 pass (the
  separate finalize output) plus the separate add + norm. At 16K rows that is about 0.27 GB of traffic per
  layer-chunk, about 0.1 ms of ~9 ms, so <= 1% FW (my guess).
- **Lossless:** yes, if the rank-order sum is kept.
- **Adopt:** a Triton kernel plus wiring, 3-6 KB. The log already says "pulled form for the other SP exchanges: do not
  build for this track". Reference only.

### 6. Expert-parallel balance by fixed token-slot destinations (arXiv 2611.17857, Nov 13, "Fuse-All MoE ... on TPUs")

- **Source:** https://arxiv.org/abs/2611.17857
- **What it is:** each routed token gets a fixed destination slot, so expert placement can move between devices
  without changing where outputs land. On a skewed EP16 prefill, kernel time goes from 2.3x to 1.09x of the balanced
  time. EP8TP2 decode is -21.3% against EP16; serving is +34.5% over Megablox (TPU).
- **Relation to ours:** the same principle as lending and replica rows. It says the post-lending imbalance we
  measured (slowest/mean 1.23) can approach ~1.1.
- **Lossless:** routing semantics are preserved; the paper does not claim bit equality.
- **Adopt:** no code to take (TPU). **More than a day**. Reference for the remaining expert-stage headroom (FW).

### 7. sgl-muse-mega (facebookresearch): nothing new since Nov 12; reusable pieces mapped

- **Source:** https://github.com/facebookresearch/sgl-muse-mega
- **Status:** last commits Nov 12 (contexts to 1M rope rows; honouring `SGLANG_SIMULATE_ACC_LEN` on the fused DFlash2
  path); 4 issues, all PR housekeeping.
- **What it is:**
  - It covers batch-1 decode only, on GB300 (sm_103a, tcgen05): one persistent launch per decoder layer (144 CTAs of
    12 warps), from attention to the next layer's qkv.
  - It reports **12.9 -> 5.9 ms per step** (draft 1.16 -> 0.44, verify 10.9 -> 5.3; 1,450 -> 97 kernels) and 1,109
    tok/s on GSM8K at 8xGB300 with DFlash2 + token tree.
- **Pieces that stand alone:**
  - (a) **Expert-weight L2 prefetch** of the next phase while the current one and the cross-rank exchange run
    (`moe.cuh`). This is our queue #6, here proven at scale; no isolated number.
  - (b) **Readers poll the data itself** (Lamport-style sentinels), with no flags or fences between GPUs. Base CAv2
    and our pulls already do this.
  - (c) **verify_accept:** the verify lm_head with an argmax epilogue, one tagged word per row and rank, no logits
    row. The base already has the shard argmax exchange (`dflash_worker_v2.py` "deferred argmax"). What is left is
    the logits write and read: about 13 MB per step at 32 users, about 5-10 us.
  - (d) **Tensor-parallel experts inside the kernel** at batch 1, i.e. balance by construction. Upstream's form is
    expert TP, #50065, SM10x only.
  - (e) The draft head pre-scores in e4m3, then rescores the top 32 exactly: lower precision, **excluded** by the
    rules.
  - (f) Every cross-GPU wait is bounded and traps instead of hanging (30-60 s): a hang-safety pattern worth copying
    into any new wait.
- **Adopt:** none in 24 h; (a) is queue #6 (<= +1.3%).

### 8. JIT mbarrier wrappers without a "memory" clobber (sglang #51034, merged Nov 18) - correctness check, CPU only

- **Source:** https://github.com/sgl-project/sglang/pull/51034
- **What it is:** in the base, `include/sgl_kernel/mbarrier.cuh` `mbar_init` / `mbar_arrive` / `mbar_arrive_expect_tx` /
  `mbar_wait_parity` lack `"memory"` clobbers. The compiler may then move plain shared or global accesses across
  them (for example, hoist a load of TMA-written smem above the wait).
- **Who uses them:** stock Muse `norm_residual.cuh` and `all_gather_norm_residual.cuh`. Upstream rebuilt 197
  modules on sm_100a: the muse norm_residual SASS was identical and only 6 `wo_a_fused` variants reordered.
- **Our kernels:** they define their own wrappers. Every arrive and wait carries `"memory"` (`nvfp4_experts_ptx.cuh`,
  `verify_attention.cuh`). Only `nvfp4_experts_ptx.cuh:mbar_init` lacks it, which is benign when a
  `__syncthreads`/fence follows the init.
- **Action:** optional. Diff the sm_90a SASS of the two stock Muse norm kernels with the clobber added (CPU,
  cuobjdump), next to the wgmma hazard check. No speed effect.

### 9. Stream priority for side-stream work (sglang #49817, Kimi-K3.1 SP tail, open, updated Nov 18)

- **Source:** https://github.com/sgl-project/sglang/pull/49817 (stacked on #49100 / #49768)
- **What it is:** shared-expert GEMMs run on a side stream created with
  `torch.cuda.Stream(priority=Stream.priority_range()[1])`, so their CTAs dispatch ahead of the routed experts'
  and the joining reduce-scatter starts earlier.
- **Claim:** +2.4-3.9% prefill per 4K-32K chunk over #49768 (8xB300).
- **Relation to ours (checked):**
  - `_part_streams()` in our `layernorm_sp.py` creates default-priority streams. But our SP exchanges are copy-engine
    copies over CUDA IPC (`PullTransport.exchange`), and the reduction sum runs on the main stream after
    `wait_event`. Muse has no shared experts.
  - Priority would therefore only affect SM kernels issued on the side streams (the outbox `copy_` when
    `partial_out` missed).
- **Estimate:** ~0 for us (my guess). A one-token patch, lossless, no hang risk. Only worth a single-GPU
  two-stream probe if a side-stream SM kernel shows up late in the twin's nsys.

### 10. Batched draft context-KV writes, one launch for all draft layers (vLLM #43594, open, updated Nov 12)

- **Source:** https://github.com/vllm-project/vllm/pull/43594
- **What it is:** one Triton launch writes the context K/V of all 5 draft layers instead of one launch per layer.
- **Claim:** 2.5-2.8x on that op, H20. For 5 layers x 8 heads x 128 it is 15.8 -> 5.6 us at 1 row and 347 -> 133 us
  at 8,192 rows.
- **Estimate for us:** about 10 us per decode step (<0.1% DS) and about 2 ms per 74K prompt. **Not worth patch
  bytes.** Listed so it is not re-researched.

## Checked, not applicable (with reason)

- **#46190** (merged Nov 17), confidence-scheduled compact verify for DFLASH:
  - -7% at c4/c8 and -3% at c32 on TP1 Qwen3.8; it gains only at c128+.
  - With trimming at T=0, 8 of 12 outputs diverge from static verify at near-ties.
  - New env and flags, not in base. N/a.
- **#51080** (open Nov 17), PDL for qk-norm / KV-prepare / gate kernels: Qwen3.8 / Muse **Glimmer** kernels. Muse Spark's
  stock norm, all-gather, finalize and qk-norm ops already launch with PDL. N/a.
- **#51116** (merged Nov 18), muse-spark dead-code deletion: no behaviour change. N/a.
- **#51178** (open Nov 18), EP remap + pad mask fused into the Triton router, +13% TPOT on Qwen3-30B EP2: Muse routes
  through its own `FusedMuseSparkRouting` and local-expert offsets, not `StandardDispatcher._map_topk_ids_to_local_experts`.
  N/a.
- **#50830**, skip group selection with one expert group: Muse does not use `biased_grouped_topk_impl`. N/a.
- **#51227 / #50801 / #50800**, grouped NVFP4 W4A16 on Hopper: batch-1 decode is 0.88-0.91x of Marlin, and prefill is
  ~166 TFLOPS against ours at ~560. Nothing to take (as Nov 17).
- **#46724** (merged Oct 31, not in base), fused MoE finalize + 2shot_push all-reduce: the finalize-AR fusion is
  gated to capability 10 (Blackwell) in `muse_spark.py` (`get_device_capability()[0] != 10` -> off). Reference for
  lead 4 only.
- **#50572, #50645**: CAv2 symmetric-workspace rendezvous order (PP x CP startup hang) and the tp_qknorm push-phase
  stride. Neither path is used by our launch (no PP/CP; Muse has no tp_qknorm). N/a.
- **#50883 / #50981 / #50882**, GC idle freeze, refreeze after recapture, GC logging: the base already freezes the GC
  after server warmup (`_freeze_gc_after_server_warmup`) and we do not recapture graphs. N/a unless a long-GC pause
  is seen (`--gc-warning-threshold-secs` exists in base).
- **#50124** (merged), **#48208**: top-logprob host copies. They matter only if the timed run requests per-token
  top logprobs; it does not appear to.
- **#50469 / #50957 / #47650**, HiCache write_back fences: the base default `hicache-write-policy` is `write_through`.
  N/a.
- **#50032** (open, updated Nov 18), batch-1 spec host loop: already in intel.md. At a 12.7 ms step the host is not
  the bound.
- **#45895** (closed Nov 18), TP-split draft fc: already applied by us (log l.590); upstream folded it into #48414.
- **vLLM #67380**, Ulysses SP for Muse TEP prefill on MI355X (-17 to -18% TTFT at 8K/16K chunks): it needs full
  per-rank QKV and O copies (kept in FP8, lossy; in BF16 about 27 GB per rank) and an MXFP4 gather of the MoE input
  (lossy). N/a.
- **vLLM #68219**, Muse latency-specialized decode on GB300 (+31% at c1):
  - its vocab-sharded verify is in the base already (shard argmax);
  - its NVFP4 lm_head / bf16 experts / draft MLP options are lossy;
  - the rest is CuTe DSL on SM100.
  - N/a.
- **vLLM #67547**, fine-grained SWA prefix hits: block-granularity issue in vLLM's manager; SGLang matches at page
  granularity. N/a.
- **LMSYS "Optimizing DeepSeek-V4.1 on H200 with SGLang PD Disaggregation"** (dated Nov 5, published to the site Nov 17;
  https://lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization):
  - Reduce-scatter in place of all-reduce + slice on the CP MoE return (-19 to -22% of that collective, -1.8%
    forward): our SP tail already reduce-scatters.
  - Padding the indexer's key width to a multiple of 64 (4.11 -> 2.46 ms at width 28,799): Muse per-rank GEMM widths
    are multiples of 64. The exception is the lm_head shard (202,048 / 8 = 25,256), which is a multiple of 8 and
    16-byte aligned, so I expect no cliff (not measured).
  - 16K prefill chunks: we already run 16,384 or more.
  - "Bounded replay": lossy.
- **arXiv 2611.22296 SpecSearch** (draft length by hardware and load): that is special-casing the load, and the
  draft-length flags are closed by the Nov 18 decision. **DNeo 2611.21925 / DynaDFlash 2611.19085**: they need a
  retrained drafter. **2611.19455** session-local prompt-lookup drafting: a different drafter. **EchoMoE
  2611.22215, 2611.20565, BitDecoding-FP4 2611.09825**: lossy.
- **TensorRT-LLM:**
  - the blogs have only a Nov 17 edit of blog 33 (NVFP4 MLA);
  - #22058 (fused BF16 lm_head + argmax draft head, open) is EAGLE one-model only;
  - #21250 (Triton FP8-activation MoE on Hopper) is lossy for us.
- **z-lab/dflash:** no commits since Aug 18. Open issues #180 (short-block conv fix) and #172 (GDN rollback) do not
  touch the Muse drafter path.
- **Blogs with nothing new since Nov 14:** Baseten (model performance) and Baseten Labs, Modal research, Wafer (latest
  Sep 1), Liquid (Oct 27), Hazy (Oct 12), Colfax (Sep 7), Tri Dao (Jun 15). The LMSYS SGLang Summit recap (Nov 17)
  has no technical detail.
- **Open Kernel Challenge serving write-ups:** none found.
  - The public serving leaderboard is hidden.
  - GitHub code search finds `serving/RULES.md` + empty `serving/patch.diff` placeholders (two public repositories, both size 0).
  - Other repos are kernel-track only. One repo (Nov 7, per the helper) sizes Marlin `block_size_m` from
    the global expert count, which the base already does.

## Could not access / limits

- alphaxiv was not queried (the arXiv API was used instead). HF daily papers for Nov 17 and 18 were read from title
  lists.
- The Baseten blog index has no dates; it was checked through the sitemap.
- For sglang, only PR titles and bodies were filtered, so a relevant change with an unrelated title could be missed.
  The full-text searches cover muse, dflash, layernorm-sp, Hopper and H200 only.
