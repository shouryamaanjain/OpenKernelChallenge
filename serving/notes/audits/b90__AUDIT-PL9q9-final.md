# Audit: PL9q9 final (`patch-PL9q9.diff`, sha256 cc88331d6e82b21b, 399,632 B), Nov 18

Auditor: fresh read-only subagent. I read `RULES.md`, then the whole diff (9,207 lines) and the stock code it calls, and
formed the verdicts below before opening the earlier audits. I did not use the GPU, run `okc`, or touch docker.
Line numbers are in `snap-PL9q9/python/sglang/` unless prefixed `diff:`.

## Overall verdict: GO WITH RISKS (no BLOCKER)

Two caveats come before everything else:
- This tree has never run on the judge. Tonight's checks are PL9q1 (f870a768). Changes since then that only the rig has
  run: the by-expert BF16 path, replicas, three staggered parts, and the slimmer timed exchange.
- `bound_pass_memory` has never been through a judge full ladder.

Recommendations:
- Pick R from the Nov 18 full-run reading, not from a check reading.
- Check the exact PL9q9 patch and flags at least once (4 users exercises the fill, the rows32 replicas and the BF16
  path) before the scored run.

## 0. Mechanical checks (by script)
- `git apply --check --cached` onto the 297e54fd index passes.
  - Note: the local `sglang/` working tree is **not clean**: `muse_spark_fp4_moe.py` is modified.
  - Compare against the index or a clean worktree, never against `sglang/` files.
- 30 files, all under `python/sglang/`. None under `srt/model_loader/` (`muse_spark.py` only imports from it).
- No rename, mode, deletion or binary lines. The longest added line is 120 characters.
- ASCII only. No base64, zlib, eval or exec. No secrets, paths or workload strings ("74K", "220", "users").
- All 10 touched `.py` modules parse.
- 399,632 B leaves **368 B** under 400,000. Any edit must be re-measured.

## 1. Lossless: OK (one LOW note)
I checked each feature against stock on H200 (stock: Marlin W4A16, FA3 with the FP8 KV cache, BF16 layers 0/61 on the
Triton fused MoE, replicated drafter fc).

| Feature | Numerics vs stock |
|---|---|
| NVFP4 expert kernel (`nvfp4_experts*.cuh`, `kernels/ops/moe/muse_spark_nvfp4_experts.py`) | Same precision, other fp32 sum order (details below). |
| Verify attention (`verify_attention.cuh`) | Same as FA3 up to fp32 merge order (details below). |
| Split drafter fc (`models/dflash.py:774-796, 869-871`) | Same precision; the cuBLAS kernel per N may change bits. |
| SP prefill with rank-local experts (`muse_spark.py:_forward_sp_experts_gathered`) | Same sums, other rounding order. |
| Per-pass lending (`muse_spark_expert_lending.py`) | Same precision, an extra bf16 rounding of a partial sum (see note). |
| Decode replicas (`muse_spark_expert_replicas.py`, `replica_moves` cuh:291) | Same precision, other grouping. |
| Pipelined parts + CUDA IPC exchanges (`layernorm_sp_pipeline.py`) | Computes what chunked prefill of the part size does. |
| Allocator bound (`layernorm_sp.py:422-460`) | No numeric effect. |
| By-expert BF16 path (`muse_spark.py:1165-1234`) | Same precision as stock's Triton path (details below). |

Notes on the rows:
- **NVFP4 expert kernel.**
  - Packing permutes codes and re-encodes the E4M3 block scales exactly. Zero-scale blocks get zeroed codes.
  - The w13 global scale is `[:, 0]`, as in stock's Marlin prep (`modelopt_quant.py:2756`).
  - The bf16 rounding points `rb()` follow Marlin's write-outs. SiLU is built with the same `--use_fast_math` flags as
    stock's activation.
  - The combine is the stock finalize's math in another fp32 order.
  - It is batch-dependent: the A vs W path depends on per-expert counts, as Marlin's tiling does.
  - `to_bf16` only changes the payload of one NaN (0xFFFF to 0x7FFF).
  - I could not check bit parity with Marlin by running it.
- **Verify attention.**
  - Q, P and the new K/V rows are e4m3 (`cvt.rn.satfinite`). P uses FA3's offset-8 form with an unrounded row sum.
  - The cluster split merge is fp32. The gate and norm use approximate ex2/rcp/rsqrt, the same class as Triton.
  - satfinite against torch's cast differs only for |x| >= 480, where stock gives NaN.
- **Split drafter fc.** Column slices, then a multimem all-gather.
- **SP prefill with rank-local experts.**
  - Reduce-scatter instead of all-reduce. With pull, the sum is fp32 in rank order with one bf16 rounding, which is
    more precise than NCCL's bf16 steps.
  - No skipped work: each rank runs its experts on every row, padding included.
- **Lending.**
  - Every route still runs once, on byte-identical weights.
  - Masks and packs are derived from identical all-gathered ids and a host plan in integers.
  - `index_add_` of bf16 outputs into a bf16 partial (lending.py:344) rounds once more than stock's single
    finalize.
- **Decode replicas.**
  - The rows are byte copies with the same scales. A moved expert keeps its token set, so it takes the same A/W path.
  - Its contribution joins another rank's partial before the all-reduce.
- **Pipelined parts.**
  - Later parts read earlier parts' KV from the FP8 cache, exactly like stock's own chunked prefill.
  - Part boundaries (16,384 / 10,928) differ from stock's 16,384 chunks; this is the same class as any chunk-size flag.
- **By-expert BF16 path.**
  - Per-expert `torch.mm` with reduced-precision reduction off, so cuBLAS split-K reduces in fp32 and rounds once to
    bf16, like Triton's fp32-accumulate kernel.
  - Same JIT `silu_and_mul`. The zero row equals stock's zero-filled `-1` slots.
  - The finalize slices are equal and of at least 2,048 rows, so the Triton kernel runs in every slice. This fixes the
    q9 audit's < 32-row tail.
  - Counts and the sort come from the same contiguous `topk_ids`.

LOW note (lending): one more bf16 rounding of a partial sum, on lent routes only, whose membership depends on the
pass's routing.
- This is the same class as the bf16 roundings inside NCCL's ring and TP-size changes. It is not "lower precision".
- A strict reader could call it batch-dependent rounding. Stock Marlin and Triton tile choices are batch-dependent too.

## 2. No special-casing: OK
Nothing reads user counts, prompt lengths, token ids or timing. Every threshold applies uniformly and is a measured
crossover or an arbitrary capacity:
- `_SP_GATHERED_EXPERTS_MIN_TOKENS` 4096, `_SP_LENDING_MIN_TOKENS` 5120, `_SP_SORTED_BF16_MIN_TOKENS` 8192.
- `_MIN_PART_TOKENS`, `_MAX_PARTS`, `SOURCE_ROWS`, `_MIN_MOVED_ROUTES`, `_PASS_BYTES_PER_ROW`.
- `_SM90_MAX_TOKENS {4096: 512, 8192: 64}`.

Constants that come close:
- `_MAX_ROWS_PER_LAUNCH` 20,480 and `_WARM_UP_SHARD_ELEMENTS` are sized from a 16,384 chunk. They are capacities, not
  behaviour.
- `_LEAN_WINDOW` 2048 is the model's sliding window.
- `_decode_steps` uses powers of two up to 1,024 tokens, not 1/4/16/32.
- `_SM90_MAX_TOKENS[8192] = 64` falls between the 4-user (32 tokens) and 16-user (128 tokens) loads. It is a measured
  crossover; keep its measurement in the log.
- `min-free-slots-delay=12` is a workload-tuned value of a stock flag. It is allowed, but it only acts at 32 users.

The fixed-shape kernels (32 experts per rank, 4096, top-8, sm90) are model-specific with exact fallbacks. That is a
mergeability point, not workload special-casing.

## 3. Hang risks: OK, with RISK (low) items
Collectives and waits, and why each is safe:
- **Load time, collective and rank-uniform:**
  - one `all_gather_object` per MoE layer (`expert_lending.prepare`);
  - in `PullTransport.__init__`, two all-gathers; `usable` is agreed by an all-gather (pipeline.py:230);
  - in `prepare_pull_transport`, gloo barriers and `_min_over_ranks`;
  - `warm_up_collectives`.
- **Per pass:**
  - Ranks agree on every branch before an exchange: `runs_sp(rows)`, `pipeline_cuts`, `_sp_pass_lends/sorts`, `_pulls`
    and `partial_out` (bytes), the lending plan (atomic int histogram of identical ids), and `replicas.filled`.
  - `trim_cache`, `_unreleasable` and `bound_pass_memory` are rank-local but contain no exchange.
- **Pull exchanges:**
  - A rank records its event, then publishes its count in a /tmp memmap. Peers spin on the host until every count is
    there, and only then queue `cudaStreamWaitEvent`.
  - So no device wait ever targets an unrecorded event. Host syncs inside a pass (`trim_cache`, `read_counts`, the
    `.cpu()` of the fill) can stall but cannot deadlock.
  - Outbox reuse holds: a slot is rewritten only after `arrived(k)`, which is behind every peer's `posted(k)`, which
    is behind their copies of k-1.
  - `next_outbox` and `exchange` pick the same slot. No exchange sits between `partial_out` and its reduce-scatter
    (checked in `run_experts` and `row_parallel_gbar_matmul`).
- **Baton:**
  - Exactly one thread runs at a time; no lost wake-up; `keep_order` always has a running earlier part to hand to.
  - The turn order is a pure function of program order, so it is identical on every rank.
- **KV order:**
  - Every earlier part enqueues its layer-L KV write before a later part's layer-L attention.
  - The reason: attention follows the layer's first exchange, and the round robin gives each earlier part a turn
    after it reached L.
- **Pass shapes:**
  - Two parts: largest part 20,480 = outbox rows.
  - Three parts: largest 15,024 = capacity, exactly; `<=` keeps it on pull.
  - Passes are at most 32,768 rows (chunked prefill), so there are at most 2 or 3 parts.

RISK items:
- **R3a (low, 3-part variant). Untested on 8 ranks and on the judge.** Staggered admission
  (pipeline.py:49), 10,928-row parts, and part 2's outboxes.
  - Any deviation turns into a host spin, then `RuntimeError` after 300 s (pipeline.py:274-280), i.e. a crashed run.
  - Cheapest test: one judge check with `part-tokens=10928` at 16 or 32 users.
- **R3b (low). The persistent expert kernel relies on co-residency** (grid = #SMs, one CTA per SM). It spin-waits
  across CTAs (cuh:942/953 counters, 1147/1796 sentinel polls).
  - With these flags I found no SM-using kernel that can be resident beside it. The router side stream is joined
    first. Lending, readback and IPC copies are copy-engine work. NCCL is on main. HiCache is off.
  - A future side-stream kernel would stall it. One that waits on another rank could deadlock (for example the NCCL
    side-stream fallback when IPC is "unusable").
- **R3c (low). Pre-existing deadlock paths stay reachable.**
  - The `_split_pass` `except Exception` fallback: a rank-local exception such as OOM sends one rank down the NCCL
    path while its peers pull.
  - `MultimemAllGatherer._build`'s `except: return None` after a partial rendezvous.
  - Either ends in a timeout or crash, not a silent wrong result.
- First-use builds are at load or capture:
  - routing JIT, QK-norm specializations, lending kernels, verify attention;
  - expert variants: rows8, rows32 and full during decode capture; route_rows if a prefill graph above 1,024 tokens is
    captured.
  - Any remaining Triton specialization compiles on all ranks at once.
  - `CUDA_MODULE_LOADING=EAGER` covers module loads.
- An exception inside a part unwinds the local threads cleanly (`_PartAbandoned`). Peers crash at 300 s. That is the
  same end state as stock: a crash.

## 4. State kept between calls: OK (mergeability RISK)
- **Module globals:** `_sp_config`, `_pipeline` (reset in `finally`), `_pull_transport` (per-part `_sent` counters
  stay in lockstep only if every rank runs identical exchanges, which holds), `_pass_budget`, `_reserved_bound` and
  `_unreleasable` (rank-local; `_unreleasable` is read once and never refreshed, so it loosens the bound).
- **Caches:** the IPC managers, intentionally leaked, so mappings live for the process; the lending scratch; the expert
  scratch with its call-parity counters and sentinel rows (correct only if every call completes, which holds); the
  verify plans and workspace; the multimem state; `_capture_inputs`.
- **Replica table:**
  - Built once per layer from the last 8,192 rows of that layer's first lending pass, then never refreshed.
  - It is deterministic across ranks: integer numpy, float64 sums of integers below 2^53, identical gathered ids.
  - Acceptable under the rules (like stock EPLB, it adapts to observed routing; nothing is special-cased). But
    outputs' rounding then depends on serving history.
  - It needs rank-identical routing every call. One divergent token would mis-assign other requests' routes, a wider
    blast radius than stock EP.
- **Global torch flag** (`allow_bf16_reduced_precision_reduction`, muse_spark.py:1193-1213): saved and restored in
  `finally`. There is no hand-over inside, and no other GEMM-issuing thread. It is process-global, so a maintainer
  would want a scoped context.

## 5. Memory: OK at R <= 2, RISK at R = 3; my arithmetic does not contradict -8.9 GB and +1.75 GB/row
Per rank, at the judge's shapes:

| Item | Size | Where it lands |
|---|---|---|
| Expert-kernel scratch (inter + zbuf, two copies at 20,481 rows; tiles; ctrl) | 1.056 GB | static |
| Lending scratch (2 borrowed rows + scales) | 56.6 MB | static |
| Pull outboxes, 2 parts (4 x 335.5 MB) | 1.342 GB | static |
| Pull outboxes, 3 parts (6 x 246.2 MB) | 1.477 GB | static |
| Replica rows | R x 60 x 28.31 MB = R x 1.70 GB (1.58 GiB) | static |
| Verify attention workspace | 4.6 MB | static |
| Split fc | saves 587 MB of weights | static |
| Pass bound: reserved <= live + 32,768 x 224 KiB = **7.0 GiB** | 7.0 GiB | transient |
| Multimem fc buffer, 32,768 x 8,192 bf16 (outside torch's allocator, built at the first eager call) | 512 MiB | transient |
| Lent-row gathers, by-expert BF16 (<= 0.9-1.6 GiB per call, inside the bound), part-thread cuBLAS workspaces | small | transient |
| Load-time timed exchange: 9 x capacity (3.0 GB / 2.2 GB), freed before KV sizing | - | not in the serving peak |

- Static items are allocated before post-capture KV sizing. They shrink the KV pool, not the peak.
- The peak is set by `mem-fraction-static` plus the serving transients and any memory outside torch's allocator.
- +0.012 per replica row = 0.012 x 137.3 GiB = 1.65 GiB = **1.77 GB** of peak. The bank needs 1.58 GiB, so KV stays flat
  and slightly grows.
- Your formula gives -8.9 GB for the q9 replay at 0.72. Readings per variant, against the +2 GB limit:

| R / fraction | Nominal | Pessimistic (+1.7 fit error, +0.5 three-part or fragmentation, +0.8 bound overshoot) | Margin at pessimistic |
|---|---|---|---|
| 0 / 0.72 | -8.9 | -5.9 | 7.9 |
| 1 / 0.732 | -7.1 | -4.1 | 6.1 |
| 2 / 0.744 | -5.4 | -2.4 | 4.4 |
| 3 / 0.756 | -3.6 | -0.6 | 2.6 |

- Failure mode: if the bound does not hold in a full ladder, every variant is flagged. The Nov 17 precedent is a check
  at +1.4 and the full run at +13.5; the unbounded replay gives +9..+12 GB at 0.72.
- Rule: predicted(R) = M18_full − (0 to 1.0, the q9 BF16 saving, judge-unverified) + 1.77 R must be <= 0 GB (2 GB
  margin). With M18 = −5 that allows R <= 2; with M18 = −3, R <= 1.
- Never size R from a check reading alone.

## 6. Patch rules: OK
See section 0. The 368 B margin is the only thin item.

## 7. TTFT: OK (RISK low at 32 users)
- Recent judge TTFT ratios were 0.38-0.80 against the 2.0 limit.
  - The larger 32,768 passes are offset by throughput.
  - `min-free-slots-delay=12` acts only at 32 users (allocatable < 12), and was already in the 0.38-0.46 readings.
- No wait sits on a request path except failure timeouts. The fill and the first-pass `synchronize` cost about a
  millisecond, once.
- Without the host tier, later-turn TTFT at 32 users depends on the KV pool (about 3M tokens) holding 32 contexts.
  Only tonight's 32-user PL9q1 reading shows it.

## 8. Mergeability and other findings
The three things a maintainer would object to most:
1. **A hand-tuned persistent NVFP4 kernel on by default.**
   - 2,200 lines of H200-tuned `#define`s, cross-CTA spin-waits on co-residency, NaN-sentinel signalling.
   - Enabled by default (`SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL=True`), along with the verify kernel and the split
     fc.
   - That changes stock behaviour and memory for every Hopper Muse user, for example 1.06 GB of scratch per GPU.
2. **Distributed machinery in Python.**
   - Threads passing a baton, a /tmp memmap of counts plus IPC events, and a 300 s spin.
   - The flag validation does not reject multi-node TP. There, rank 0's tempfile and CUDA IPC fail at load.
3. **Global and frozen state.**
   - A process-global torch flag toggled in forward.
   - Replicas frozen from the first large pass.
   - `CUDA_MODULE_LOADING=EAGER` forced for every `--enable-layernorm-sp` user (engine.py:1925). It costs startup time
     and module memory for all models.

Bugs and minor items the checklist does not cover:
- **Unusable-IPC fallback (layernorm_sp.py:268-272, LOW).** After the timing exchange decides "unusable", it drops a
  transport whose outboxes the peers have IPC-opened and never close. `empty_cache()` then frees exported memory
  while it is still mapped by importers. That is undefined behaviour or a leak of up to 1.48 GB per GPU. Not reached
  on the judge if IPC is usable, as PL5 shows.
- **Large passes crash (LOW).** A pass above `max(chunked_prefill_size, max_prefill_tokens)` would index past the
  outboxes (`IndexError`), so it crashes. The scheduler's chunking prevents it today.
- **Two padding-row edge cases.** Padding rows with duplicated top-k ids would double-count in route-row combine, but
  only on rows that are dropped. Cross-CTA waits cannot deadlock on NaN (0xFFFF is remapped).

## Where I disagree with or add to the earlier audits
- I agree with `AUDIT-PL9q9.md`: the < 32-row tail is now fixed by equal slices.
- I agree with `AUDIT-PL9q-nov19.md` R1-R3 (thresholds included).
- New here:
  - the unusable-IPC mapping hazard;
  - the multi-node gap in the flag validation;
  - the co-residency caveat if any side-stream kernel is added;
  - the explicit note that this tree has had no judge check.
- I rate lending's extra bf16 rounding LOW, not OK-silent.

## Single most likely failure on the judge
With R >= 2: a memory flag, from the full ladder reading more than the bound model predicts. The bound has never run a
judge full ladder, and each replica row spends 1.77 GB of margin. With R = 0: a crash or disagreement from a path the
judge has never run (three parts, by-expert BF16, replicas on 8 ranks), which the exact-config check should catch.

## What I could not verify
- Bit parity of the NVFP4 kernel with Marlin, and of the verify kernel with FA3, on real weights.
- Behaviour on 8 real ranks of three parts and replica moves.
- The judge's full-ladder peak and the calibration's one-anchor linearity.
- Device memory of `CUDA_MODULE_LOADING=EAGER`.
- Whether the judge captures a prefill graph above 1,024 tokens (route_rows build at capture).
- CE versus SM use of IPC peer `copy_` on the H200.
- Torch 2.14 symmetric-memory accounting.
