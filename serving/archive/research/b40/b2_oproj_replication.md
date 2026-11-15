# Verdict: replicate o_proj under SP ("B2") (Batch 40)

**The idea:**
- Every rank keeps the full o_proj weight [8192, 8192] bf16 (134 MB per layer, 62 layers).
- Under SP each rank all-to-alls its heads' attention output to the rows' owners: [2048 rows, 1024] bf16 = 4 MiB per
  pair, 28 MiB out and 28 MiB in per rank, against the 256 MiB reduce-scatter.
- The owner then runs one [2048, 8192] x [8192, 8192] GEMM on its rows.

**Labels:**
- M-judge = judge JSONs in `research/b33/`;
- R / R2 = read in a source / only in a search summary (as in `research/b38/nccl.md`);
- V = code or the judge image;
- E = estimate.

## Verdict
- **Worth one judge check, but not before two things:**
  - the pipelined-SP check has shown the o_proj side behaves as modelled;
  - the rig has passed a numerics pair (greedy agreement against patch-N) and a memory dry run.
- **Expected:** -0.27..-0.41 ms per layer on top of the pipelined path, **+1.6..+2.5% score**; about +2.8% if the
  all-to-all is itself pipelined against the GEMM.
- **Costs:**
  - +7.3-8.3 GB weights per GPU, paid for with `--mem-fraction-static 0.79`: the margin shrinks from -9.3 to about
    -1.0 GB, still under the +2 GB gate;
  - a numerics class change (fewer bf16 roundings: more precise than stock, so lossless, but not stock's
    arithmetic);
  - the largest mergeability cost of anything on the list: 8 GB per GPU of duplicated weights for a prefill-only
    gain.
- **Order:** below the rebalancer and the pipelined check.

## (a) Memory on the judge
**What the gate measures.**
- RULES.md: "at most 2 GB more GPU memory per GPU than stock, at peak. Raising `--mem-fraction-static` counts: each
  0.01 is about 1.4 GB."
- The JSON reports `gpu_memory: {limit_gb: 2, over_stock_gb: -9.3}` for the scored run (M-judge). That is our
  per-GPU peak minus stock's per-GPU peak over the run.
- The method (allocator peak or driver peak) is not published. Memory notes add that eager forwards allocate on top
  of the pool, so activation peaks count.

**Stock's peak against ours** (M-judge `launch_settings.derived`, scored run 724b81b5):

| GB per GPU | Weights | KV cache | Prefill graphs | Decode graphs | Verify graphs | Draft decode graphs | `startup_available` |
|---|---|---|---|---|---|---|---|
| Stock (mem-fraction 0.85, prefill graphs to 16,384) | 69.85 | 37.64 | 15.79 | 0.33 | 0.25 | 0.08 | 20.68 |
| Ours (mem-fraction 0.73) | 70.30 | 19.68 | 3.14 | 0.42 | 0.34 | about 0.08 | 32.56 |

- **How our KV pool is sized (V, memory notes; M-judge arithmetic):** with prefill graphs capped below the chunk
  size, the pool comes from `--mem-fraction-static`.
  - `startup_available` = total x 0.73 - weights: 140.9 x 0.73 - 70.30 = 32.56 GB, exactly the judge's figure, so
    total = 140.9 GB.
  - The KV pool (19.68 GB, 3.60M tokens, about 5.46 KB per token) is what is left after the draft model, graphs and
    reserves.
- **With +8.3 GB of weights at 0.73:** `startup_available` falls by 8.3 GB, so KV falls to about 11.4 GB, about
  2.1M tokens.
  - That is below 32 users x about 86K tokens = 2.75M. The working set would spill to HiCache at 32 users: do not
    do that.
- **To keep today's pool:** mem-fraction + 8.3 / 140.9 = **0.789 (0.79)**.
  - Peak rises by the 8.3 GB of weights, so over-stock goes from -9.3 to about **-1.0 GB**: 3 GB under the gate.
  - If the shard is kept as a view of the full weight (+7.3 GB), 0.783 suffices and the margin is about -2.0 GB.
- **The all-to-all's own buffers** (a [2048, 8192] receive buffer and a send copy, 32 MiB each) are transient and
  smaller than the 256 MiB reduce-scatter input they replace.

## (b) All-to-all on NCCL 2.30.7
- **API:** the judge image's `libtorch_cuda.so` references `ncclAlltoAll` (V: symbol present). torch 2.14's equal-split
  `all_to_all_single` most likely calls NCCL's native AlltoAll (added in 2.28) rather than a grouped
  `ncclSend` / `ncclRecv` loop (E: from the symbol, not traced).
- **Either way:** 56 directed pairs of 4 MiB over NVSwitch, each rank driving 7 peers through NCCL's P2P channels
  (SM-based CTAs) **unless the zero-SM path is enabled**.
  - NCCL 2.30.7 added "hierarchical zero-SM collectives, AllGather and All2all, that use ... Copy Engines for
    intra-node communication", enabled "with the NCCL_CTA_POLICY_ZERO flag" (R).
  - torch 2.14 exposes `ProcessGroupNCCL.Options().config.cta_policy` (V).
  - So a dedicated group could ask for it. Its Hopper support and window-registration needs are unverified.
- **Published numbers:**
  - all-to-all bus bandwidth on 8 x H100 / H200 NVSwitch of about 300-380 GB/s at large sizes, 10-20% under
    all-reduce (R2: one unverified test-script repository);
  - no per-size table found;
  - small-message floor for NCCL collectives on H100 about 17-23 us (R, b38).
- **Estimate (E):**
  - 32 MiB per rank (28 MiB to peers) at about 250-300 GB/s bus bandwidth (mid-size) plus about 20-30 us fixed:
    about 0.12-0.15 ms;
  - plus two permutation copies (send-side grouping by owner, receive-side head concatenation; 32 MiB each, about
    0.02 ms each): **about 0.16-0.19 ms in total** against the 0.671 ms reduce-scatter.

## (c) The full weight onto each rank, inside `python/sglang/`, not touching `srt/model_loader/`
**Where:** in Muse's `post_load_weights()` (`models/muse_spark.py:1937`; model code, allowed). It is the hook that
already rebuilds derived inference state (`precompute_effective_weight`, `:1947`), and it runs:
- at the end of `load_weights` (`:1934`);
- from `model_loader/loader.py:315-321` for loaders that bypass `load_weights` (dummy, sharded state, remote);
- from `end_weight_update(run_post_load=True)` (`model_executor/model_runner_components/weight_updater.py:317-319`).

For each attention layer:
1. allocate `full = empty(tp, 8192, 1024)`;
2. `tp_group.all_gather_into_tensor(full, o_proj.weight)` (each rank's [8192, 1024] input-dim shard);
3. `full = full.permute(1, 0, 2).reshape(8192, 8192)` (one copy at init);
4. register it as a non-persistent buffer on the attention module, not a Parameter. Weight loading, EPLB and
   state-dict code then never see it.
5. Optionally replace `o_proj.weight` by the column view `full[:, r*1024:(r+1)*1024]` to save 0.98 GB. The decode
   path's GEMM then reads a strided weight (cuBLAS takes the leading dimension), but anything that assumes a
   contiguous `param.data` breaks: weight-update loaders, `get_weights_by_name`. **Keep both; +8.3 GB.**

**What breaks or needs a guard:**
- **Weight updates** (`update_weights_from_disk` / `_tensor` / `_distributed`, RL weight sync): the copy goes stale
  unless the gather re-runs after every update.
  - `_tensor` with the default format and `_distributed` call the model's `load_weights` (V: `weight_updater.py:332,
    378`), so the hook runs.
  - **`load_format="direct"` does not** (`:373, 438-441`: it writes parameters directly). It refreshes only if the
    caller ends with `end_weight_update(run_post_load=True)`.
  - Safer: re-gather lazily on a weight version counter, or reject B2 when weight updates are enabled.
- **`--enable-memory-saver` / weight release-resume (`torch_memory_saver`):** the buffer must be allocated in the
  weights region, or it is neither released nor restored correctly.
- **LoRA on o_proj:** the full weight carries no adapter delta. Reject LoRA with B2.
- **Quantized o_proj** (other checkpoints): restrict to plain half linears, as the pipelined path does.
- **EPLB:** unaffected (experts only). DP attention / PP: already rejected by the SP hook.
- **Layout:** the owner's rows are its block-cyclic shard rows, so the send side groups each destination's rows
  (P sub-blocks of n rows each). One gather per destination, or the permutation copy above.

## (d) Numerics
- **Today:** each rank's [rows, 1024] x [1024, 8192] GEMM accumulates its K = 1024 slice in fp32 and rounds to bf16.
  The ring reduce-scatter then adds eight bf16 partials, rounding after each add (E: NCCL reduces bf16 in fp32 per
  op and stores bf16).
  - So 1 + 7 roundings per output, with a rank-ordered sum.
  - Stock (TP all-reduce) does the same partial-plus-bf16-sum arithmetic in another order.
- **B2:** one GEMM accumulates all K = 8192 in fp32 and rounds once.
  - **Not the same class as stock's arithmetic: strictly more precise** (fewer roundings), so allowed by "no lower
    precision".
  - Its results differ from stock's in the last bits of most o_proj outputs, which the residual stream carries
    forward.
- **The agreement gate** (first / later 0.94 / 0.97 against bounds 0.85 / 0.92 tonight, M-judge) has margin. The
  shift is of the same size as SP's summation-order change, which we already absorbed (E).
  - Still: check greedy agreement against patch-N on the rig before the judge.

## (e) Net saving on top of the pipelined path
Per layer at 16,384 rows (E; o_proj figures from `research/b38/pipeline_model.log`):

| Path | o_proj side per layer |
|---|---|
| unsplit | 0.408 GEMM + 0.671 reduce-scatter = 1.079 ms |
| pipelined P = 4 | 0.863 (no contention) .. 0.948 (1.7x GEMM slowdown) ms |
| B2 | 0.16-0.19 all-to-all + copies, + 0.38-0.40 GEMM (275 GFLOP; K = 8192 runs at least as well as today's K = 1024 GEMM of the same FLOPs) = **0.54-0.59 ms** |
| B2 with a 2-4 part pipelined all-to-all | about 0.45-0.50 ms |

- **Saving over pipelined:** 0.27-0.41 ms per layer, i.e. 17-25 ms per 16K chunk = -2.6..-4.0% of the 0.637 s chunk,
  **+1.6..+2.5% score** (Batch 37: -5% chunk = +3.16%). Up to about +2.8% with the pipelined all-to-all.
- **Later-turn SP batches** (6-9K rows at 32 users) gain in proportion. Nothing changes below the SP threshold.

**Judge check:** only after the pipelined check and the rig numerics pair, then at 32 users.
- Flags: base + `--mem-fraction-static 0.79`.
- Read: TTFT first p90 about 2.5-4% under the pipelined result; `over_stock_gb` about -1.
- Close it if TTFT first does not move by more than 1%, or if over-stock is above +1.
