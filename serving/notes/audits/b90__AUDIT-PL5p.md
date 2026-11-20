# Audit of patch-PL5p.diff (9b67d282) against RULES.md, with its flags

Auditor: fresh read-only pass, Nov 17. Static reading plus CPU-only scripts. No GPU work, no server, no `okc`.

Flags audited: `swa-full-tokens-ratio=0.15 hicache-size=80
enable-layernorm-sp cuda-graph-max-bs-prefill=2048 mem-fraction-static=0.72 min-free-slots-delay=12
layernorm-sp-lend-experts layernorm-sp-pipeline-pull layernorm-sp-pipeline-min-tokens=32768
chunked-prefill-size=32768 max-prefill-tokens=32768`, on top of the judge's launch flags.

## VERDICT: GO WITH RISKS

I found no BLOCKER. I found no rule break, and no deterministic hang or crash in the code these flags reach. The
memory fix is plausible and I estimate it brings the full-run reading inside the limit, but only if the Nov 17 growth
really was torch's allocator cache. No judge run has tested PL5p itself.

### Ground truth checked first
- `patch-PL5p.diff` (sha256 9b67d2828cd0ad55, 399,973 B) applies cleanly to `git archive 297e54fd` and reproduces
  `snap-PL5p` byte for byte in all 30 files.
- `patch-PL5.diff` (0bd9b7070c56d33a, the tree scored on Nov 17 in e9e77289) reproduces `snap-PL5` the same way, over
  the same 30 files.
- **PL5p minus the judged PL5 = one functional change, plus logging and comments.** By `diff -r snap-PL5 snap-PL5p`, 8
  files differ:
  - `srt/layers/layernorm_sp.py`:
    - +`bound_pass_memory` / `trim_cache` / `_cuda_bytes` (lines 382-413);
    - a `trim_cache()` call in `_all_gather_into` (:263);
    - the `get_schedule` import;
    - removal of the `repeat_load_times` / `_log_load_time` logging helpers.
  - `srt/models/muse_spark.py`:
    - +`bound_pass_memory()` at the start of every non-capturing SP forward (:1502-1503);
    - removal of the `repeat_load_times()` call at verify forwards.
  - The other 6 files change comments or docstrings only.
  - So everything else in this audit, kernels included, ran through a whole four-load scored run on Nov 17 and passed
    every correctness gate. That run read +13.5 GB.
- The PL9p audit's R5 (flag name) does not apply. PL5p defines `layernorm_sp_pipeline_min_tokens`
  (`srt/arg_groups/fields/parallel.py`), and the flags use `layernorm-sp-pipeline-min-tokens=32768`, which is the
  right pairing. The validator (`srt/arg_groups/layernorm_sp_hook.py:46-77`) accepts this flag set: 32768 >= 2*tp,
  Muse plus Marlin, a chunk size is set, and neither deterministic inference nor memory saver is on.

---

## Findings, most severe first

### R1. RISK, memory (area 5): the bound limits torch's reserved memory only inside SP passes, and nothing on the judge has shown that torch cache was the cause
- **Where:** `srt/layers/layernorm_sp.py:382-413`.
  - `_PASS_BYTES_PER_ROW = 224*1024`.
  - `bound_pass_memory()`: `_reserved_bound = allocated + rows*224 KiB`, where rows = max(chunked, max_prefill) =
    32,768. The budget is **7,516,192,768 B** (7.52 GB = 7.0 GiB).
  - `trim_cache()`: if `reserved > bound`, it runs `synchronize()` + `empty_cache()`, then sets
    `bound = max(bound, reserved_after + budget/8)`, with budget/8 = **939,524,096 B**.
  - Call sites: `muse_spark.py:1502-1503` (every SP forward that is not capturing, before the pipelined/plain choice)
    and `layernorm_sp.py:263` (every `_all_gather_into`, that is, every SP all-gather, including the
    `_forward_pipelined` output gathers and the exit gathers).
- **No ratchet across passes.** The bound is re-armed from `allocated` at every SP pass start. Within a pass it can
  only rise, in steps of the post-trim reserved memory + 0.94 GB.
- **What the bound does not cover:**
  - (a) Allocations between two checkpoints: one stage, at most about 0.6 GB here. The o_proj partial of a 16,384-row
    part is 268,435,456 B, plus the qkv/attention outputs.
  - (b) Everything after the target forward until the next SP pass:
    - the DFlash draft's context projection over 32,768 rows: the fc output and norms are 32,768 x 8,192 bf16 =
      536,870,912 B each. These sizes do not fit the part-sized blocks the pass cached, so expect new segments;
    - logits / logprob work;
    - eager replicated passes of 2,049-4,095 rows.
  - (c) Memory outside torch's allocator: the DFlash `MultimemAllGatherer` symmetric buffer,
    `recommended_max_tokens` = 32,768 x 8,192 x 2 = **536,870,912 B**, built lazily (`dflash.py:793-794`,
    `triton_symm_mem_ag.py:427-444`); NCCL and driver memory.
- **My estimate of worst-case growth above the startup level R0** (R0 = weights + KV + graph pools):
  - In-pass: a pipelined 32K pass needs 197 KB/row from an empty cache (rig) = 6.46 GB. Add +0.94 GB of allowed slack
    and about 0.6 GB of overshoot: about **8.0 GB**.
  - Post-pass misfits (draft projection): +0.5-2 GB.
  - Symmetric buffer: +0.54 GB (if it is built after startup).
  - Total about **8.5-10.5 GB**.
- **Allowance:**
  - PL5 at 0.73 started with 31.086 GB available vs stock's 20.678 (judge JSON e9e77289). At 0.72 that is about
    32.5 GB, an 11.8 GB head start. So PL5p stays inside +2 GB while its growth is at most stock's own growth +
    **13.8 GB**.
  - Calibration: PL5 grew 11.8 GB more than stock in its 32-user check and 23.9 GB more over the ladder. The 16K-pass
    trees grew 0.9-2.6 GB more (M full run: -9.3 at 11.88 head start).
  - Predicted PL5p reading: about **-1.3 to -5.8 GB**, a margin of about 3-6 GB to the limit (+2).
- **Scenario that breaks it:**
  - The Nov 17 growth was driver-side (the notes' hypothesis C: growth tied to interprocess events and peer copies),
    which the bound cannot touch. The rig never reproduced the growth.
  - Or the post-pass and replicated-pass paths, which are never trimmed, misfit far more than estimated.
  - A check does not show the ladder's peak: PL5 read +1.4 in its check and +13.5 in the full run.
  - If the cache diagnosis is right, the bound makes the reading roughly independent of run length. If not, nothing
    here limits it.

### R2. RISK, process: PL5p would be scored without ever running on the judge, and its only judge evidence comes from another tree that shares the risky code
- AGENTS.md asks for "the exact patch and flags ... at every load your change can affect". No PL5p check exists.
- The PL9p evidence differs from PL5p in four ways:
  - PL9p runs `bound_pass_memory` / `trim_cache` verbatim, but in another tree: in-outbox partials, 1.34 GB of
    outboxes vs 0.54, no o_proj NCCL inside pipelined passes;
  - with other flags: no host KV tier (PL5p keeps `hicache-size=80`), and mem-fraction 0.725;
  - with other pass layouts.
  - So a PL9p reading does not carry over to PL5p's memory one for one.
- A PL9p check that **crashed or hung inside the shared bound/trim code** would count against PL5p too, which
  carries the same code.
- PL5p is otherwise the smallest possible delta on a judged tree. That keeps this risk moderate.

### R3. RISK, score (not a rule): trims will fire in every 32K pass and often at 16/32 users, because the bound compares `reserved` against a base that excludes unreleasable memory
- **Where:** `layernorm_sp.py:400` (`bound = allocated + budget`) vs `:408` (compares `reserved_bytes`, all pools).
- **What happens:**
  - At idle, reserved - allocated already includes:
    - free space inside the CUDA-graph private pools: prefill 3.219 + decode 0.476 + verify 0.33 + draft 0.146 =
      about 4.17 GB (judge JSON);
    - by my reading, the stock graph-pool borrow pre-carve counted a second time: "Graph pool pre-carved: 0.82 GB",
      `judge-e9e77289.startup.log:141`. Muse turns on `SGLANG_ENABLE_GRAPH_POOL_BORROW=True` by default (`:60`), and
      the MemPool's segments point into the graph pool's own memory.
  - So the headroom before the first trim is about 7.52 - 5.0 = **2.5 GB**. A pipelined 32K pass needs about 5.2 GB
    live (160 KB/row), so it always crosses the bound, and so does a 24K plain pass with misfits.
  - Each trim:
    - drains the device (the overlap scheduler's lead is lost);
    - `cudaFree`s every wholly free segment, which the pass then `cudaMalloc`s again (rig: 21 ms per flush cycle);
    - by my estimate, fires 1-3 times per large pass. The rig judge-shape run logged 20 trims.
- **Rule impact:** none on memory (trims fire early, which errs safe). The TTFT <= 2x stock rule is safe: tens of ms on
  multi-second first turns.
- **Score impact:** a few percent at 16/32 users is plausible. PL9p's checks will show the size of it (same code).

### R4. RISK (low), hang (area 3): no new cross-rank wait; the inherited pull spin still turns any rank mismatch into a 300 s stall and a crash
- **`trim_cache` itself is rank-local:**
  - `torch.cuda.synchronize()`, `torch.cuda.empty_cache()` and allocator statistics, with no collective;
  - ranks that trim differently only drift in time.
- **No deadlock, by the wait graph.**
  - Trim runs at the start of an all-gather, *before* that exchange's outbox copy, record and count publish
    (`layernorm_sp.py:263` vs `layernorm_sp_pipeline.py:243-245`).
  - Every earlier exchange of every part is already published: a parked part has published before `hand_over()`
    (`:245-247`).
  - Every cross-rank GPU wait this rank has queued is one of two kinds:
    - an IPC-event wait issued only after the host saw the peer's count (`:249-261`);
    - an NCCL op (o_proj / dense down reduce-scatter and the taps gather, all > the 128 MiB capacity, so NCCL is used
      inside pipelined passes) that every rank issues at the same program point.
  - So `synchronize()` waits only for work whose peer halves are issued without needing this rank's host. The wait
    graph is acyclic.
- **No use-after-free:**
  - `empty_cache()` runs after a full device sync, so no block it frees has pending local work.
  - Peers read only this rank's outboxes (live for the process; allocated alone after an `empty_cache`,
    `layernorm_sp_pipeline.py:160-161`) and packed expert tables (parameters).
- **The guards hold:**
  - `trim_cache` cannot run during capture. `_pass_budget` is 0 until the first SP pass, captures all happen at
    startup, and `_all_gather_into` is reached in capture only through `eager_on_graph`'s stub
    (`breakable_cuda_graph.py:270-292`).
  - Part threads enter `torch.cuda.device(device)` (`layernorm_sp_pipeline.py:107-113`), so `synchronize()` and the
    statistics read target the right GPU.
- **Inherited and unchanged:**
  - `_PEER_TIMEOUT_S = 300` (`layernorm_sp_pipeline.py:141`) and lifetime `_sent` / memmap counters
    (`:219, 239-245`): a one-exchange mismatch is fatal after 300 s.
  - Every input that decides the exchange sequence is rank-uniform:
    - `runs_sp` and `pipelines_pass` (row counts, flags, the translator, capture state);
    - `_pulls` (payload bytes vs capacity);
    - `_sp_pass_lends` (rows);
    - lending plans (integers from identically gathered ids).
  - The PL5 full run did not hang.

### R5. RISK (low), lossless interpretation (area 1): the trims change no numerics; everything else that regroups fp sums is PL5's judged code
- **Trims:** freeing or re-allocating memory changes only addresses, and every torch block stays at least 512 B
  aligned. The rig pairs with a trim forced at nearly every exchange were bit-identical (notes: pl23, pl27). That is
  consistent with this reading.
- **The pipelined split** (`muse_spark.py:1558-1596`, `layernorm_sp_pipeline.py:270-348`):
  - It only runs at `input_ids.shape[0] >= 32768` (`layernorm_sp.py:335-348`). With chunk = max_prefill = 32,768,
    that is exactly 32,768 rows, so the cut is always 16,384 | 16,384 (`cut = n//2//tp*tp`, `:1561`) and the second
    part needs no padding.
  - Passes of 32,767 rows or fewer run the plain SP path.
  - A sequence cut at the seam becomes two chunks (prefix lens, seq lens and start locs are fixed in
    `_cut_sequence`).
  - Part 1's layer-L attention reads part 0's layer-L keys.
    - The ordering holds: both parts enqueue on the one caller stream, and part 0's segment between exchanges k and
      k+1 is always enqueued before part 1's.
    - FA3 reads new and old keys alike from the FP8 cache.
  - For a lone 74K prompt the chunk boundaries (16,384 multiples) equal stock's own 16,384-row chunking.
- **Outbox reuse** (`_SLOTS=2`): a slot is rewritten at exchange n only after this rank's main stream has waited for
  exchange n-1's arrival. That arrival follows every peer's record of n-1, which those peers enqueue after their own
  wait on the copies out of the slot at n-2. A peer is never two records ahead on one slot. This is safe.
- **Lending** (unchanged from PL5):
  - every route is computed once, with the donor's packed weights (`muse_spark_expert_lending.py:246-260`) and
    scales from `experts_w13_scale_all[global id]`;
  - the borrower adds bf16 partials (`index_add_`), which regroups the cross-rank sum (one extra bf16 rounding of a
    partial);
  - the pulled reduce-scatter sums 8 partials in rank order (`layernorm_sp.py:291`).
  - These are sum-order classes, not downcasts or skips.

### NOTES (no rule impact found)
1. **Graph-pool borrow interplay** (`runner_utils/pool.py:345-351, 260-287`).
   - If torch releases the borrow MemPool's free segments in `empty_cache()`, the next borrow tears the pool down
     (stock code anticipates this) and checks for live borrows.
   - Stock's own outputs are allocated outside borrow scopes or copied to pinned host memory
     (`logprob_processor.py:663-680, 750-772`), so that check passes.
   - Borrow users are input logprobs and DFlash non-greedy verify sampling only. The cost is a re-pre-carve, rarely.
2. **State between calls:**
   - `_pass_budget` (constant after the first SP pass) and `_reserved_bound` (re-armed every SP pass) are module
     globals, read only inside SP passes. They are stale between passes and harmless; nothing depends on pass size or
     load level.
   - `_pipeline` is cleared in `finally` (`layernorm_sp.py:374-379`), and so is `_sp_state`.
   - `_part_streams()` caches 2 streams.
   - Pull counters are lifetime counters (R4).
   - An aborted pass is a server crash anyway.
3. **Special-casing (area 2):** none.
   - I grepped the added lines for 74160 / 753 / 220 / 85836, turn, bench, judge, concurrency and env reads: nothing
     matched.
   - Thresholds are row or size based: SP from 4,096 rows, lending from 5,120, the pipeline threshold set by flag.
   - `_PASS_BYTES_PER_ROW` is a measured Muse constant in a generic module. Only `muse_spark.py` calls it, which a
     reviewer might query, but it is not workload gaming.
4. **New environment switches:**
   - `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL`, `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION` and
     `SGLANG_OPT_DFLASH_SPLIT_FC`, all default True (`environ.py`);
   - `CUDA_MODULE_LOADING=EAGER` via `setdefault` whenever `--enable-layernorm-sp` is set (`engine.py:1924-1925`).
   - All of these are the same as in PL5.
5. **Patch format, checked by script:**
   - 399,973 B (only **27 B** under 400,000; do not add anything);
   - 30 files, all under `python/sglang/`, none under `srt/model_loader/`;
   - no renames, deletions or binary changes;
   - longest added line 120 characters; no non-ASCII added lines;
   - every patched `.py` parses;
   - no stale `repeat_load_times` / `_log_load_time` / `part_tokens` references.
6. **No debugging leftovers:** no print, breakpoint or TODO/FIXME, and no `RIG_` / env shims in the added lines.
7. **API:** `torch.cuda.memory_stats_as_nested_dict` exists and is exported in the judge image's torch 2.14.1+cu130
   (`torch/cuda/memory.py:42, 353`). It returns `{}` only before CUDA is initialised, which cannot happen at the call
   sites.

---

## Memory table (per GPU, these flags)

| Item | Where | Bytes | When / effect on the peak |
|---|---|---|---|
| Pull outboxes: 2 parts x 2 slots x capacity (16,384 x 8,192 B) | `muse_spark.py:2049-2057`, `layernorm_sp_pipeline.py:158-161` | **536,870,912** | load, before KV sizing (post-capture sizing is on); same as PL5 |
| Load-time exchange timing: payload + received | `layernorm_sp.py:204-224` | 268,435,456 transient | load only; `empty_cache()` at `:250` |
| Expert-kernel scratch (2 x 40,962 x 4,096 bf16 sentinel rows + tiles + ctrl) | `kernels/ops/moe/muse_spark_nvfp4_experts.py:89-112` | about 1,056,256,132 | load, before KV sizing |
| Lending scratch bank (32 slots, at most 2 used) | `muse_spark_expert_lending.py:135-145` | about 905,969,920 | load, before KV sizing |
| DFlash fc split (vs stock unsplit fc) | `dflash.py:785-795` | -587,202,560 | load |
| DFlash multimem symmetric buffer | `dflash.py:793-794` | **536,870,912** | lazy, outside torch's allocator; may add to the peak; was in PL5 |
| `mem-fraction-static` 0.72 vs stock 0.85 | flag | about 18 GB less static (11.8 GB more free than stock at startup, estimated from PL5's 10.41 at 0.73) | the headroom the rule is judged against |
| Prefill graphs to 2,048 rows | flag | 3.219 GB vs stock 15.791 GB | before KV sizing |
| **Per-pass bound** | `layernorm_sp.py:382-413` | 32,768 x 229,376 = **7,516,192,768** above live at pass start; +939,524,096 per trim step | re-armed every SP pass; checked at pass start and at each SP all-gather |
| Pass outputs: taps 32,768 x 40,960 bf16 | `muse_spark.py:1566-1587` | 2,684,354,560 | inside the pass, alive into the draft step |
| Pass outputs: hidden 32,768 x 8,192 bf16 | same | 536,870,912 | inside the pass |
| Per part (16,384 rows): gathered attention input | `layernorm_sp.py:311-326` | 268,435,456 | per layer (pull: 32 MiB shard <= capacity) |
| Per part: o_proj partial (NCCL reduce-scatter, > capacity) | `layernorm_sp.py:656-694` | 268,435,456 | per layer |
| Per part: expert input gather / MoE partial / pulled addends [8,2048,4096] | `muse_spark.py:1152-1182`, `layernorm_sp.py:279-291` | 134,217,728 each | per MoE layer |
| Measured live / from-empty peak of a pipelined 32K pass | notes (rig) | 160 KB/row = 5.24 GB / 197 KB/row = 6.46 GB | |
| Unreleasable but counted in `reserved`: graph-pool free space + borrow pre-carve | judge JSON / startup log | about 4.17 GB + 0.82 GB | makes trims fire early (R3); not new memory |
| `hicache-size=80` | flag | host memory only | |

Worst case above startup, my estimate: in-pass about 8.0 GB, post-pass +0.5-2 GB, symmetric buffer +0.54 GB, so
**8.5-10.5 GB**, against an allowance of **13.8 GB + stock's own growth**. That is a margin of about 3-6 GB, if the
growth is torch cache.

## PL5p-specific files I read
- `srt/layers/layernorm_sp.py`: in full; plus the diffs against PL5 and PL9p.
- `srt/layers/layernorm_sp_pipeline.py`: in full; plus the diffs against PL5 and PL9p.
- `srt/models/muse_spark.py`:
  - the forward / bound call / pipelined pass (1486-1596);
  - SP experts and lending (1000-1182);
  - the o_proj path (560-596);
  - SP config (1425-1445);
  - `post_load_weights` (2038-2076);
  - the diff against PL5.
- `srt/layers/muse_spark/muse_spark_expert_lending.py`: prepare and pull (180-272); the diffs against PL5 and PL9p.
- The lending kernels and ops: the diffs against PL9p (comments only).
- `srt/arg_groups/layernorm_sp_hook.py`: in full.
- `srt/arg_groups/fields/parallel.py`: the diff against stock.
- `srt/environ.py`: the diff against stock.
- `srt/entrypoints/engine.py`: around 1913-1926.
- Stock context:
  - `runner_utils/pool.py` (borrow);
  - `logprob_processor.py` (borrow users);
  - `breakable_cuda_graph.py` (`eager_on_graph`);
  - `runtime_context.py` (`get_schedule`);
  - `triton_symm_mem_ag.py` (`recommended_max_tokens`);
  - `dflash.py` (the gatherer).
- Judge data: `judge-e9e77289.json` + its startup log, `judge-submissions.txt`, and the `over_stock_gb` /
  `startup_available` of 7 earlier runs.

## What I could not verify
- Whether the PL5 +13.5 GB was torch cache (the bound fixes that) or driver/IPC growth (it does not). Also the judge's
  sampling method for "peak".
- Whether torch 2.14's `reserved_bytes` really counts the borrow pre-carve twice, and whether `empty_cache()` releases
  MemPool segments. Both change only how often trims fire.
- When the multimem buffer is first built relative to the startup measurement.
- The real size of the DFlash post-pass misfits.
- Throughput and TTFT cost of the trims on 8 x H200.
- Bit-level equality of the inherited kernels (PL5's correctness pass is the evidence).
