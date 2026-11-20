# Audit of patch-PL9p.diff (68823d4d) against RULES.md, with the planned flags

Auditor: fresh read-only pass, Nov 17. Static reading only (no GPU, no server, no `okc`).
Flags audited: `swa-full-tokens-ratio=0.15 hicache-size=80 enable-layernorm-sp cuda-graph-max-bs-prefill=2048
mem-fraction-static=0.725 min-free-slots-delay=12 layernorm-sp-lend-experts layernorm-sp-pipeline-pull
layernorm-sp-pipeline-part-tokens=16384 chunked-prefill-size=32768 max-prefill-tokens=32768` on top of the judge's
launch flags (judge JSON e9e77289).

## VERDICT: GO WITH RISKS

No BLOCKER found: I found no rule break, no deterministic hang and no deterministic crash in the code paths these flags
reach. The main open risk is the memory peak over the full four-load run. The code bounds it by design, but reading the
code cannot prove the bound holds, and the cause of PL5's +13.5 GB has been confirmed only on the rig, not on the judge.

Ground truth checked first:
- The patch applies cleanly to the git objects of 297e54f (`git show 297e54f:<path>`) and reproduces `snap-PL9p`
  byte for byte, all 31 files. NB: the working tree `sglang/` is NOT stock: `python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`
  has an uncommitted local edit there (the patch does not apply to it). The judge applies to clean 297e54fd, so this
  is fine, but do not use `sglang/` as "stock" for that file.
- PL9p has never run on the judge. It differs from the judged PL5 (0bd9b707, e9e77289) in 18 files. These include the
  whole memory bound, the in-outbox partials, generalised part splitting, `keep_order`, larger outboxes and the replica
  code.

---

## Findings, most severe first

### R1. RISK, area 5 (memory): the full-run peak cannot be shown from the code; the bound covers only part of it
- Where: `srt/layers/layernorm_sp.py:439-469` (`_PASS_BYTES_PER_ROW`, `bound_pass_memory`, `trim_cache`); called at
  `srt/models/muse_spark.py:1512` (start of every eager SP pass) and `layernorm_sp.py:323` (every SP all-gather).
- What happens:
  - The bound is `allocated_bytes(at pass start) + 32,768 x 224 KiB = +7,516,192,768 B`.
  - `trim_cache` compares torch `reserved_bytes` with the bound only at the pass start and at each SP all-gather.
  - When over the bound it runs `synchronize()` + `empty_cache()`, then raises the bound to reserved + budget/8
    (0.94 GB). The bound resets at every SP pass.
- What the bound does not cover:
  - (a) Allocations between two checks. One layer stage at 16-20K rows is about 0.3-0.7 GB: the `addends` of a pulled
    reduce-scatter, gathered inputs, the route table.
  - (b) Everything after the pass, until the next SP pass:
    - the DFlash draft's prefill work while the gathered taps are alive (32,768 x 40,960 x 2 = 2.68 GB);
    - logits / input-logprob work;
    - eager *replicated* passes of 2,049-4,095 rows. These are frequent at 4 users: about 4 x 753-row later turns.
      They allocate in sizes that vary from pass to pass and are never trimmed until the next SP pass.
  - (c) Allocations outside torch's caching allocator:
    - the DFlash split-fc `MultimemAllGatherer` symmetric buffer, 32,768 x 8,192 x 2 = 536,870,912 B, allocated lazily
      at the first eager call, probably after KV sizing. It was already present in PL5;
    - NCCL / driver allocations.
- What the bound buys, by my estimate:
  - Judge PL5 at 0.73: startup free memory is 31.09 GB (build) vs 20.68 GB (stock), i.e. the build starts with
    10.4 GB more free. At 0.725 that is about 11.1 GB. PL9p's bigger outboxes come out of the KV pool, not out of free
    memory.
  - Staying within +2 GB therefore needs the build's runtime growth T_b <= ~13.1 GB + stock's own runtime growth.
  - With the bound working as designed, T_b is about the live peak of a 32K pipelined pass (rig: 4.94 GiB, or
    197 KB/row = 6.46 GB) + 0.94 GB + a stage of overshoot. That is about 7-8.5 GB, a margin of about 4 GB.
  - That margin holds only if PL5's +13.5 GB really was torch-cache growth (the rig replay's diagnosis). The other
    candidate the notes record is (C): driver growth tied to interprocess events and peer copies. The bound cannot
    touch (C), and no judge run has excluded it yet.
- Scenario that breaks it: a full four-load run where the growth is not (or not only) torch cache. Or the 4-user phase,
  where many replicated eager passes of varying sizes run with no SP pass in between to trim.
- Mitigation already planned (checks at 4/16/32 reading <= -1.0 GB) is necessary but not sufficient. Nov 17 showed a
  single-load check does not show the full ladder's peak (+1.4 GB vs +13.5 GB).

### R2. RISK, area 3/5 (performance, TTFT): trims will probably fire several times in every large pass
- Where: `layernorm_sp.py:455` (`bound = allocated + budget`) vs `layernorm_sp.py:463` (compares *reserved*).
- What happens:
  - At pass start, `reserved - allocated` already includes memory the trim cannot release. That is the free space
    inside CUDA-graph private pools: prefill 3.22 + decode 0.48 + verify 0.33 + draft 0.15 GB per the judge JSON. It
    also includes fragmented segments.
  - So the real headroom before a trim is about 3.5 GB, not 7.5 GB, while a 32K pipelined pass needs about 5-6.5 GB
    live.
  - Expect a `synchronize()` + `empty_cache()` at several all-gathers per 32K pass, until the bound has ratcheted up
    (+0.94 GB per trim). Each one drains the host's lead and the GPU queue, and later cudaMallocs re-grow the cache.
    The notes measured 21 ms per flush.
- Rule impact: none directly; this costs throughput. The TTFT <= 2x stock rule is unlikely to trip: the cost is a few
  percent of a ~1 s pass.
- What I could not verify: whether graph-pool free space really shows up as reserved-minus-allocated in this torch
  build.

### R3. RISK, area 3 (hang becomes a crash): the pull transport's host spin raises after 300 s; exchange counters are lifetime-global
- Where:
  - `srt/layers/layernorm_sp_pipeline.py:158` (`_PEER_TIMEOUT_S = 300.0`) and `:277-283` (a busy spin on a shared
    memmap, raising `RuntimeError` on timeout);
  - `_sent[part]` (`:236`) and `_recorded[rank, part]` (`:196`) count exchanges over the whole process lifetime.
- What happens:
  - Every pulled exchange waits on the host until every peer has recorded exchange #n of the same part.
  - If one rank ever performs one more or one fewer pulled exchange than the others, every later exchange is
    mismatched. The result is a 300 s stall, then a crash (or, with a +-2 offset, a read of the wrong outbox
    generation).
- Verified uniform: every input to the decisions that feed the count is rank-uniform. Those decisions are:
  - `_pulls`: payload size vs capacity, and `_pipeline`;
  - `partial_out`;
  - `pipelines_pass`: the batch, the translator flag, capture state;
  - `split_extend_batch` refusals: a deterministic function of the batch;
  - lending plans: integer plan from an exact int32 histogram of identically all-gathered ids;
  - the part turn order: deterministic baton.
  - So I see no mismatch path in normal operation.
- Residual scenarios:
  - one rank stalls for more than 300 s inside a pipelined pass (OS stall, a first-time compile of a new Triton
    specialization on one rank only);
  - an exception or OOM on one rank only. That is a crash anyway.
- Also: the busy spin holds the GIL in 5 ms slices. Harmless here: the other part threads are parked on semaphores.

### R4. RISK (low), area 1 (lossless interpretation): several changes regroup or reorder fp sums. None is a downcast, a skip or a new approximation class.
- (a) Expert lending: `srt/layers/muse_spark/muse_spark_expert_lending.py:345`.
  - For a taken row, `partial.index_add_(0, rows, outputs)` adds two bf16 partials and rounds once more. The
    borrower's partial becomes `bf16(bf16(own routes) + bf16(borrowed routes))`. The donor's partial lacks the route.
  - Stock rounds each rank's partial once, then all-reduces. Large prefill all-reduces go through NCCL rings, which
    round per hop.
  - So this is a regrouping of the cross-rank sum with one extra bf16 rounding of a partial, the same class as the
    reduction's own rounding.
  - Every route is still computed exactly once with the right weights and scales. Verified:
    - donor mask `expert_lending.cuh:89-108` and borrower pack `:111-205` use the same (expert, split) pairs on the same
      gathered ids;
    - `num_slots = sum(loan.routes)` (`muse_spark_expert_lending.py:340`) >= rows taken, because a row routes to an
      expert at most once. So the `if (slot < num_slots)` guard (`expert_lending.cuh:191`) never drops a route;
    - padding slots add exact zeros (`:204`);
    - scales come from `experts_w13_scale_all[global id]`, weights from the donor's table `[global - donor*32]`;
    - an expert is lent at most once, and a borrower never borrows its own expert.
- (b) Pulled reduce-scatter (`layernorm_sp.py:348`): `torch.sum(addends, dim=0)` sums the 8 bf16 partials in rank
  order, in fp32, rounded once. Stock uses NCCL/custom AR order. Precision is at least stock's.
- (c) Persistent NVFP4 expert kernel:
  - It claims every bf16 rounding point of the Marlin chain is kept, with only the fp32 sum order different (8 K-slices
    reduced by the reducer warp).
  - The combine reassociates `topw * rsqrt(var+eps) * (z*w)` vs stock's `((z*w)*rsqrt)*s`
    (`muse_spark_post_expert_finalize_triton.py`).
  - SiLU uses `__expf`.
  - Verified: the global-scale choice matches stock Marlin (both take `w13_weight_scale_2[:, 0]`;
    `modelopt_quant.py:2739-2756`), as do the post-norm eps and weight-first order.
- (d) Verify attention kernel:
  - It reproduces stock's fused QK-norm sum tree. `norm_lanes` is computed from Hq+Hkv rows, which matches stock,
    because FA3 does not use the fused KV store.
  - The FP8 P matrix and online softmax follow FA3, using `ex2.approx` and `rcp.approx` for 1/l and the sigmoid gate.
  - The window convention matches stock: FA3 `window_size=(sliding_window-1, 0)`, the kernel `window = (sliding-1)+1`
    keys including self (`muse_spark.py:299-301, 406`). lean8s / attn8 masks checked.
  - I cannot verify bit equality with FA3's epilogue and the Triton gate by reading.
- (e) Column-sliced GEMMs: `gemm_ag` is newly enabled on SM90 for M<=512 (n=4096) and M<=64 (n=8192)
  (`muse_spark_all_gather.py:37-49`). The DFlash fc is split over TP (`dflash.py`). cuBLAS may pick different K-order
  algorithms per N.
- (f) `apply_into` (o_proj into the outbox) may take a split-K / CuTe path where `apply` takes `F.linear`
  (`unquant.py:635-690`). The notes say torch.mm(out=) == F.linear bit for bit for these shapes.
- Judge history: PL5 ran all of (a)-(e) and passed correctness (later-turn agreement 0.97; prefill KL 0.047 vs bound
  0.11).

### R5. RISK, process: PL9p takes `--layernorm-sp-pipeline-part-tokens`, and the PL5 flag no longer exists
- `srt/arg_groups/fields/parallel.py`: `layernorm_sp_pipeline_min_tokens` was removed and replaced by
  `layernorm_sp_pipeline_part_tokens`.
- Submitting PL9p with PL5's flag set (`layernorm-sp-pipeline-min-tokens=32768`) is an unknown flag. That is a server
  crash, and a lost run.

### NOTES (no rule impact found)
1. Area 5: the lending scratch is a full 32-slot bank, `_scratch(... w13_shape=experts_w13.shape)` at
   `muse_spark_expert_lending.py:135-145`, i.e. 905,969,920 B. At most 2 slots are ever used (`MAX_BORROWED_EXPERTS=2`).
   849 MB is never read. It is allocated at load, before KV sizing, so it costs about 100K KV tokens, not peak
   memory. Sizing it to `[2, ...]` would return the memory.
2. Area 3: no deadlock from `trim_cache()`'s per-rank `synchronize()` (worked through):
   - Every cross-rank GPU wait is one of two kinds. (i) An IPC-event wait, issued only after the host saw the peer's
     record count: `layernorm_sp_pipeline.py:277-289`. (ii) An NCCL collective that all ranks enqueue in the same order.
   - Every host-blocking wait waits only for work enqueued earlier in that same order: trim's synchronize, lending's
     `read_counts`, the pull spin.
   - So the wait graph is acyclic. `empty_cache` after a synchronize frees no block with pending use. The IPC-exported
     memory (outboxes, packed expert tables) is live for the whole process.
3. Area 1: outbox reuse is safe. Rank R rewrites part p's slot s, either by copy or by producing the next partial in
   place (`next_outbox`, `:239-247`), only after its own previous exchange of that part completed on the main stream.
   That exchange waited for every peer's record of it, and each peer records only after its main stream waited for its
   copies out of R's slot s. Reads always precede the rewrite.
4. Area 3: the persistent expert kernel needs all 132 CTAs co-resident.
   - Kernels running at the same time only delay it: NCCL on part streams in the fallback transport, HiCache I/O.
     Pull copies are copy-engine `cudaMemcpyAsync`.
   - Generation parity `gen / gridDim.x & 1` (`nvfp4_experts.cuh:1934, 2093`) stays right even if up to G-1 CTAs of the
     same launch exit before a late CTA reads it. Empty route-row launches skip both the read and the increment.
   - `LaunchKernel` has PDL off by default (`sgl_kernel/utils.cuh:392`), and the kernel has no `griddepcontrol.wait`.
     That is fine as it stands.
   - The sentinel 0xFFFF can never be produced, because `to_bf16` remaps it (`nvfp4_experts_ptx.cuh:301`). W-path
     tiles are gated by counters, not sentinels. So the wait loops (`nvfp4_experts.cuh:1148, 1796, 942, 953`)
     terminate.
5. Area 4, state kept between calls; all safe for pass size changes and across load levels:

   | State | Reset or lifetime | Bounded? |
   |---|---|---|
   | `_pass_budget`, `_reserved_bound` | reset every SP pass | yes |
   | `_pipeline` | per pass, cleared in `finally` | yes |
   | `_pull_transport._sent` / memmap counts | lifetime, see R3 | yes |
   | `_part_streams` | 8 streams | yes |
   | expert-kernel scratch (sentinel rows, two parity copies, counters, `prev_routes`) | self-restoring protocol; the first call starts from a clean init | yes |
   | verify-attention partials/counters | zeroed by the last arriver | yes |
   | `verify_attention_plan` cache | key: (requests <= 32, window, kv heads, power of 2 of the page-table width) | yes |
   | lending scratch | overwritten per loan; unused slots never read | yes |
   | `FullCudaGraphBackend._capture_inputs` | fixed at capture, small | yes |
   | DFlash `_fc_gatherer` | stock lazy state | yes |
   | replica tables | not allocated: `layernorm_sp_expert_replicas` = 0, so `spare_rows=0` and `replicas=None`; the kernel reads an all-zero table (`rep_n=0`) | n/a |

   Nothing carries results between requests. The pipelined pass equals chunked prefill at 16,384-row cuts. That gives
   the same chunk boundaries as stock's 16,384 chunking for a single long prompt; a merged remainder differs only in
   rounding.
6. Area 2: no workload special-casing. I grepped the added lines for 74160, 753, 220, 85836, user counts, "turn",
   "bench", "judge" and env reads; none appear.
   - All thresholds are row/size based with stated reasons:
     - SP from 4,096 rows;
     - lending from 5,120 rows;
     - `_MIN_MOVED_ROUTES` 512;
     - kernel builds by token count, 1,024 / 20,480 rows per launch;
     - `_SM90_MAX_TOKENS {4096:512, 8192:64}`;
     - parts of 16,384 with a 4,096-row merge rule.
   - Model-specific constants are gated by shape and capability checks: 32 local experts, 4096 width, top-8,
     `_LEAN_WINDOW=2048`, Hopper only.
   - Review flags an upstream reviewer might raise:
     - `_PASS_BYTES_PER_ROW = 224 KiB` is "measured" on this model but lives in generic `layernorm_sp.py`;
     - several comments cite "recorded routing" as the basis for tuning constants (lending caps, `_MIN_MOVED_ROUTES`);
     - a forward-path `torch.cuda.synchronize(); empty_cache()` would be questioned for performance.
   - None of this reads as benchmark gaming.
7. Environment switches that change behaviour:
   - New, default ON: `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL` and `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION`
     (`environ.py`); both are Muse + SM90 gated.
   - New, default ON: `SGLANG_OPT_DFLASH_SPLIT_FC`. This applies to every DFlash draft with an unquantized fc at TP>1.
     The spec is fixed `SINGLE_GROUP` (`dflash.py:685`), so it is correct.
   - `CUDA_MODULE_LOADING=EAGER` via `setdefault` whenever `--enable-layernorm-sp` is set (`engine.py`). This raises
     context memory at start-up, before KV sizing, for every SP user.
8. Area 3, first use inside a timed request:
   - Warmed at load:
     - NCCL protocols (`warm_up_collectives`);
     - IPC peer mappings (the timed exchanges, plus `prepare()` touching each peer table);
     - lending kernels;
     - routing JIT and QK-norm Triton shapes (`prepare_before_cuda_graph_capture`, inherited by
       MuseSparkForConditionalGeneration);
     - all four expert-kernel builds and the verify kernels (during graph capture, since prefill graphs up to 2,048
       rows reach the route-row build).
   - Still lazy:
     - the first pipelined pass imports `two_batch_overlap` (milliseconds);
     - the DFlash multimem rendezvous and Triton compile at the first eager draft call. That call is a collective,
       entered uniformly; it is stock code and was present in PL5.
9. Area 3, capture: SP collectives are never captured. `min_tokens` 4096 > graph max 2048, and `runs_sp` sees the
   bucket. The new captured collectives vs stock SM90 are the `gemm_ag` push all-gathers in decode/verify graphs
   (rank-uniform shapes, judged since PL5). Finalize-AR fusion is Blackwell-only, so on H200 the expert kernel's
   un-reduced partial is reduced by the separate all-reduce, as in stock (`muse_spark.py:826-881`).
10. `trim_cache`'s `empty_cache()` releases segments of the graph-pool *borrow* MemPool. Stock anticipates this: the
    next borrow tears the pool down (`runner_utils/pool.py:348-351`). The teardown raises only if a borrowed tensor is
    still alive, the same invariant stock already enforces at every graph replay.
11. `staged_write_back.cuh`: coalesces runs of destination pages into one D2H copy. Same bytes, correct.
    `freeze_gc` disables GC during capture. Both are benign.
12. Edge cases I checked that do not apply:
    - `is_sharded` would mis-detect a 1-row SP pass, but SP needs >= 4,096 rows.
    - lean8s reads one page-table entry just before the window (P-2048). It is masked, and the index is always a valid
      pool row.
    - The verify kernel's FP8 cast saturates where torch's cast would give NaN on |x| > 448. That cannot be worse than
      stock.

---

## Memory items (per GPU, with the audited flags)

| Item | Where | Bytes | When allocated / effect on the peak |
|---|---|---|---|
| Expert-kernel scratch: inter + zbuf (2 x 40,962 x 4,096 bf16), token/inter tiles (2 x 23,504 x 8,192 B), prev_routes, ctrl, empty replica table | `kernels/ops/moe/muse_spark_nvfp4_experts.py:87-110` | 671,121,408 + 385,089,536 + 40,960 + 4,096 + 132 = **1,056,256,132** | weight processing, before KV sizing: shrinks the KV pool, not added to the peak |
| Lending scratch bank [32,512,32,1152] + [32,256,32,1152] u8 + scales | `muse_spark_expert_lending.py:135-145` | **905,969,920** (849,346,560 never used) | load, before KV sizing |
| Lending: all ranks' scales, 60 MoE layers | `muse_spark_expert_lending.py` `prepare` | ~122,880 | load |
| Pull outboxes: 2 parts x 2 slots x capacity 2 x 20,480 x 8,192 | `layernorm_sp_pipeline.py:178`, capacity at `muse_spark.py:2059` | **1,342,177,280** (PL5: 536,870,912) | `post_load_weights`, before KV sizing; +805 MB vs PL5 comes out of the KV pool |
| Load-time exchange timing: payload + 8 x received | `layernorm_sp.py:209-237` | 3,019,898,880 (transient) | load only; `empty_cache()` at `:288` |
| IPC mappings of 7 peers' outboxes and 60 x 2 x 7 expert tables | `layernorm_sp_pipeline.py`, `muse_spark_expert_lending.py` `prepare` | 0 physical on the importer (I assume NVML counts it on the exporter) | load |
| Verify-attention workspace (132 x 128 x 68 fp32 + 132 int32) | `muse_spark_verify_attention.py` `verify_attention_workspace` | 4,595,712 + 528 | model construction |
| Custom AR v2 push reserve, now also on SM90 | `muse_spark_gemm_ag.py` `reserve_projection_workspace` | <= 4,194,304 | construction |
| DFlash fc split over TP | `dflash.py` | -587,202,560 vs stock (83,886,080 instead of 671,088,640) | load |
| DFlash MultimemAllGatherer symmetric buffer, max_tokens = 32,768 | stock `triton_symm_mem_ag.py` via `dflash.py` | **536,870,912** | lazy, at the first eager call, probably after KV sizing, outside the torch allocator: **adds to the peak**; was in PL5 |
| `FullCudaGraphBackend._capture_inputs` | `full_cuda_graph_backend.py` | small (dummy batch tensors per bucket) | capture |
| `CUDA_MODULE_LOADING=EAGER` | `engine.py` | unknown (all module code) | context creation, before KV sizing |
| Replica rows | flag off | 0 | not allocated |
| Prefill CUDA graphs (max bs 2,048 vs stock 16,384) | flag | 3.219 GB vs 15.791 GB (judge, PL5) | before KV sizing (post-capture sizing) |
| `mem-fraction-static` 0.725 vs 0.85 | flag | about -17.5 GB of static budget (1.4 GB per 0.01) | the main source of headroom |
| `chunked-prefill-size` / `max-prefill-tokens` 32,768 | flag | eager SP passes of up to 32,768 rows | transient, see below |
| **Per-pass bound** | `layernorm_sp.py:439-469` | 32,768 x 229,376 = **7,516,192,768** above live allocated at pass start | re-armed every SP pass; checked only at pass start and at each SP all-gather |
| Pass transient: taps output (32,768 x 40,960 bf16) | `muse_spark.py` `_forward_pipelined` | 2,684,354,560 | inside the pass; alive into the DFlash draft step after it |
| Pass transient: hidden output | same | 536,870,912 | inside the pass |
| Per part (16,384 rows): o_proj addends [8, 2048, 8192] bf16 | `layernorm_sp.py:336-348` | 268,435,456 | per exchange |
| Per part: MoE addends | same | 134,217,728 | per exchange |
| Per part: gathered hidden for attention | | 268,435,456 | per layer |
| Per part: gathered expert input | | 134,217,728 | per layer |
| Per part: route table | | ~2.3 MB | per layer |
| Per part: lending index_select and outputs | | <= a few MB | per layer |
| Whole 32K pipelined pass, measured on the rig | notes | 197 KB/row = ~6.46 GB (160 KB/row live) | |
| `hicache-size=80` | flag | host memory only | |
| `swa-full-tokens-ratio=0.15` | flag | re-splits the KV budget only | |

Does the bound limit RESERVED memory over a whole run? Only partly; see R1 and R2.
- At every checkpoint inside an SP pass, `reserved <= max(allocated_at_start + 7.5 GB, live + unreleasable + 0.94 GB)`.
  Between checkpoints, at most one stage's new segments can be added.
- Between SP passes nothing is trimmed: the DFlash draft step, logits work, and replicated eager passes of
  2,049-4,095 rows.
- Paths outside the bound: symmetric memory (multimem), NCCL/driver allocations, and anything allocated by threads or
  streams before the next SP checkpoint.
- Graph capture happens before KV sizing, so it does not count against the bound.

---

## Patch-format compliance (verified with a script)
- Size 398,128 B (< 400,000). Longest added line: 120 characters. No non-ASCII added lines.
- 31 files, all under `python/sglang/`, none under `srt/model_loader/`. 12 new files, 19 modified. No renames,
  no binary changes, no deletions.
- Readable source; the inline PTX is plain text. All patched Python files parse. A simple AST undefined-name scan of
  all patched .py files found nothing.
- No stale references to `_triton_config`, `repeat_load_times` or the removed PL5 flags.
- No debugging leftovers: no prints, no breakpoints, no TODO/FIXME, no `RIG_*` shims.

## Files of the diff and coverage (every hunk read)
1. `kernels/jit/csrc/kvcacheio/staged_write_back.cuh`: read; page-run coalescing, same bytes.
2. `kernels/jit/csrc/muse_spark/expert_lending.cuh`: read fully; histogram, mask, count/pack kernels, slot bound.
3. `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh` (2,197 lines): read fully; schedule, producer/loader/helper/
   consumer/reducer, sentinels, combine, generation parity, replica code (inactive).
4. `kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh`: read; operand checks, launches, grid = SM count.
5. `kernels/jit/csrc/muse_spark/nvfp4_experts_ptx.cuh`: read; primitives, `to_bf16` sentinel remap, dequant.
6. `kernels/jit/csrc/muse_spark/nvfp4_experts_routes.cuh`: read; route-row layout, launch partition.
7. `kernels/jit/csrc/muse_spark/verify_attention.cuh` (1,958 lines): read fully; attn8, attn8w, lean8s, merges, window
   masks, workspace checks.
8. `kernels/ops/attention/__init__.py`: read; SM90-only registration.
9. `kernels/ops/attention/muse_spark_qk_norm_rope_store.py`: read; rename to public plus `warm_up`.
10. `kernels/ops/attention/muse_spark_verify_attention.py`: read; plans, workspace, op.
11. `kernels/ops/communication/muse_spark_all_gather.py`: read; SM90 `projection_max_tokens`.
12. `kernels/ops/moe/__init__.py`: read; registrations.
13. `kernels/ops/moe/muse_spark_expert_lending.py`: read; op wrappers.
14. `kernels/ops/moe/muse_spark_nvfp4_experts.py`: read; scratch sizes, variants, packing, scale encoding.
15. `kernels/ops/moe/muse_spark_routing_jit.py`: read; `load_kernels`.
16. `srt/arg_groups/field_order.py`: read.
17. `srt/arg_groups/fields/parallel.py`: read; new flags.
18. `srt/arg_groups/layernorm_sp_hook.py`: read; validation (the audited flags pass it).
19. `srt/entrypoints/engine.py`: read; `CUDA_MODULE_LOADING=EAGER`.
20. `srt/environ.py`: read; 3 default-on switches.
21. `srt/layers/communication/muse_spark_gemm_ag.py`: read.
22. `srt/layers/layernorm_sp.py`: read fully (diff plus the patched file around it); exchanges, bound, trim, pipeline
    glue.
23. `srt/layers/layernorm_sp_pipeline.py`: read fully, plus a diff vs PL5; baton, `keep_order`, PullTransport, split.
24. `srt/layers/muse_spark/muse_spark_expert_lending.py`: read fully; plan, prepare, pull, run_experts.
25. `srt/layers/muse_spark/muse_spark_expert_replicas.py`: read; confirmed unused with these flags.
26. `srt/layers/muse_spark/muse_spark_fp4_moe.py`: read; kernel gating, post-norm weight.
27. `srt/layers/muse_spark/muse_spark_nvfp4_moe.py`: read; packing, lending prepare, scratch allocation.
28. `srt/model_executor/runner/base_cuda_graph_runner.py`: read; `gc.disable` during capture.
29. `srt/model_executor/runner_backend/full_cuda_graph_backend.py`: read; `_capture_inputs`.
30. `srt/models/dflash.py`: read; split fc, plus the stock MultimemAllGatherer checked for size and fallback.
31. `srt/models/muse_spark.py`: read fully (diff plus patched context): verify dispatch, MoE reorder, SP gathered
    experts and lending, pipelined forward, warm-ups, `post_load_weights`.

(31 entries = the 31 `diff --git` headers of the patch.)

## What I could NOT verify by reading
- Bit-level equivalence:
  - the NVFP4 kernel against the Marlin chain: dequant bit tricks, E5M3 scale encoding, `__expf` SiLU, epilogue
    rounding;
  - the verify kernel against FA3's epilogue (rcp/ex2 approximations) and the Triton gate.
  The authors' claims plus PL5's judge correctness pass are the only evidence.
- The actual peak memory on the judge over the four loads, and the judge's measurement method (NVML process memory vs
  device used; sampling rate). Whether the PL5 growth was torch cache or driver/IPC. How graph-pool free space appears
  in `reserved_bytes`. When the multimem buffer is first allocated relative to KV sizing.
- Runtime behaviour:
  - CUDA IPC event semantics across GPUs on the judge (they worked in PL5);
  - NCCL's ordering of collectives issued on several streams of one communicator (only relevant if the pull transport
    is judged unusable at load and the collectives fallback runs);
  - how often trims actually fire and what they cost;
  - the TTFT ratio.
- The rig results cited in the notes (bit-identity pairs, soak runs).
