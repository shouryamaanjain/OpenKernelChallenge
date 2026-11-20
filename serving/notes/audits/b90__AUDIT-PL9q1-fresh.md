# Fresh delta audit: patch-PL9q1 vs patch-PL9p (plus tonight's flags)

This was a static, CPU-only read: no GPU, no servers, no `okc`. Paths are relative to `snap-PL9q1/python/sglang/` unless
they say otherwise.

## VERDICT: GO WITH RISKS (no BLOCKER)

The delta does what it claims:
- It changes no computed value.
- It special-cases nothing.
- It adds no collective and no new way to hang.
- Every caller of the expert kernel still passes the new host check.

The one real risk is memory. The new bound lets torch keep up to `_unreleasable` more cache than PL9p's bound did, about
1 GiB on the rig and 0.8-1.6 GB expected on the judge. Lowering `mem-fraction-static` to 0.72 takes back about 0.75 GB
of that. The net change against PL9p at 0.725 is between -0.75 GB and about +0.85 GB at the peak, and the worst case
only occurs when the bound is binding in a long run. The code cannot show where the full-run peak lands.

---

## Patch-format checks (by script)

- `patch-PL9q1.diff`: 398,920 B (< 400,000), sha256 `f870a768954557d5...` (matches).
- 31 files, all under `python/sglang/` (24 `.py`, 7 `.cuh`): 12 new, 19 modified.
  - No file under `srt/model_loader/`.
  - No renames, no binary changes, no mode changes other than `new file mode 100644`.
- Longest added line: 120 characters. No non-ASCII added lines, no CR characters.
- The patch was applied with `git apply` to a clean `git archive 297e54fd` copy in `/tmp`. The result is byte-identical
  to `snap-PL9q1/python/sglang` (`diff -rq` is empty), so the submitted file is the audited tree.
- `diff patch-PL9p.diff patch-PL9q1.diff` shows only the three hunks below plus the matching index and hunk-header lines.
- `diff -ru` between the trees: exactly the three files. The four device sources are byte-identical to PL9p (`cmp`):
  - `nvfp4_experts.cuh`
  - `nvfp4_experts_ptx.cuh`
  - `nvfp4_experts_routes.cuh`
  - `expert_lending.cuh`
- Every flag exists as a field in this tree (`srt/arg_groups/fields/*.py`). That covers `min_free_slots_delay`,
  `layernorm_sp_pipeline_part_tokens`, `layernorm_sp_lend_experts`, `layernorm_sp_pipeline_pull`,
  `cuda_graph_max_bs_prefill`, `swa_full_tokens_ratio` and `enable_hierarchical_cache`.
- The flag list matches the brief. Against PL9p's, the only flag change is `mem-fraction-static` 0.725 -> 0.72.

---

## Findings, most severe first

### R1. RISK (memory rule): the bound is looser by `_unreleasable`, which is read once per process and never refreshed

**Where:** `srt/layers/layernorm_sp.py:444` (`_unreleasable`), `:452-464` (`bound_pass_memory`) and `:467-476`
(`trim_cache`, unchanged).

**Bound arithmetic, with chunked-prefill-size = max-prefill-tokens = 32,768:**
- budget = 32,768 x 229,376 = **7,516,192,768 B (7.00 GiB, 7.52 GB)**.
- New bound at the pass start: `allocated + U + 7.52 GB`, where U = `_unreleasable`.
- Old bound: `allocated + 7.52 GB`. Under the old bound U sat inside the budget; now it does not.
- Within a pass, trims behave as before: after a trim the bound becomes `max(bound, reserved_after_trim + 939,524,096)`.
  The bound is recomputed at every pass start, so it does not ratchet across passes.
- **It cannot grow without limit.** At every checkpoint, reserved <= `allocated_at_pass_start + U + 7.52 GB`. Allocations
  between two checkpoints can add to that, as they could in PL9p.
- **Worst case:** U = 0.96-1.04 GiB on the rig (pl40-a2/b2/c, measured as inactive split blocks in the large pool) and
  about 0.8-1.6 GB expected on the judge. That gives about 8.3-9.1 GB of torch reserve above live at a checkpoint,
  against 7.52 GB for PL9p.

**Memory effect against PL9p's planned run (0.725), per GPU, at the peak:**

| Change | Effect on the peak |
|---|---|
| Lending scratch: 905,969,920 -> 56,623,360 B (-849,346,560 B) | Allocated at load, before post-capture KV sizing (`kv_pool_runtime.py:59-80`: headroom = `pre_model_load_memory x (1 - mem_fraction_static)`). The freed bytes go into the KV pool (about +100K tokens), so the peak does not change. |
| `mem-fraction-static` 0.72 vs 0.725 | Headroom grows by about 0.005 x ~140 GiB = about **-0.75 GB** at the peak. The KV pool shrinks by about the same, so with the scratch saving the pool ends about +0.1 GB (matches the planned pool of about 3.05M tokens vs PL9p's 3.04M at 0.725). |
| Looser bound | **0 to +U** (about +0.8..+1.6 GB) of dynamic cache. The full amount appears only when the allocator's misfit growth fills the cache up to the bound, i.e. in long runs of mixed pass sizes. U itself (graph-pool and split free space) is held in both trees and sits inside the static share. |
| **Net vs PL9p** | **about -0.75 GB (bound not binding) to about +0.85 GB (bound binding, U = 1.6 GB)** |

The earlier PL9p audit estimated PL9p at about -3.6 GB vs stock. On that basis PL9q1 lands at about -4.3 to -2.75 GB.
That estimate is inherited; I did not re-derive it.

**How U can come out wrong.** It is read once, at the first eager SP pass, right after `synchronize()` and
`empty_cache()`:
- **Too high: the bound becomes looser for the rest of the run.**
  - This happens if, at that moment, a live tensor pins a split segment whose free remainder will be released later.
    Candidates are forward-batch metadata allocated before `model.forward`, or a live graph-pool borrow block (borrowing
    is on for Muse via `arg_groups/muse_spark_hook.py:21`).
  - The overshoot is limited to the free space of segments pinned at that moment.
  - The first SP pass needs at least 4,096 rows, but prefill graphs stop at 2,048. So the read happens after capture
    and KV sizing, with little eager history.
- **Too low: performance only.** If later activity (for example a re-carved borrow pool, which double-counts graph-pool
  space in `reserved`) raises the true unreleasable amount, the bound trips more often, as in PL9p.

**Per rank:** U is per process, so it can differ between ranks. It only changes when a rank trims locally: its own
`synchronize` + `empty_cache`, with no collective. The worst outcome is a rank that trims becoming a straggler. Outputs
and hang risk are unaffected.

**What would close this risk:** a judge reading of the whole ladder. A check at one load does not show the full-run
peak (the Nov 17 lesson). A check reading of <= -1.0 GB leaves room for the +0.85 GB worst case only if the check
readings are representative.

### N1. NOTE (crash surface, not reachable today): the launcher check no longer guarantees `rows >= NEXP`

**Where:** `kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh:42-47`.

A short bank is now accepted for any call. Safety rests on a caller invariant: every id is either < rows or not local.
I traced every read of the weight bank to check what happens if that invariant breaks:
- The A-path weight loads are raw bulk copies with no bounds check. They would read past the allocation:
  - `tma_load_ef(p.w1 + bank_row(e)*NMT1*ASTG ...)` in `nvfp4_experts.cuh:548` (build_order early unit), `:825-848`
    (producer), `:1884` and `:1900` (warp0 first and second unit), `:2017` and `:2156` (rows8 early and STAG2 units).
- The W path uses tensor maps whose dimensions come from `rows` (`launch.cuh:76`). An out-of-range row there would be
  zero-filled.

Today the invariant holds by construction:
- The pack kernel writes only `loan` in [0, kMaxBorrowed) or -1 (`expert_lending.cuh:186-198`). Unused pairs carry
  expert -2 and split 0, so `taken_slot` returns -1 for them.
- `kMaxBorrowed` (2) == `MAX_BORROWED_EXPERTS` (2) == scratch rows.
- `to_loans` CHECKs the pair count, so a Python/C++ mismatch fails loudly instead of reading out of range.

If anyone later raises `kMaxBorrowed` without the Python constant, the size check catches it. If both are raised, the
scratch grows with them, so that is safe too.

### N2. NOTE (hang review of the new first-pass `synchronize()` + `empty_cache()`): no new risk found

- **Where it runs:** at `muse_spark.py:1511-1512`, only when `sp_active and not torch.cuda.is_current_stream_capturing()`.
  - `runs_sp` requires `ForwardMode.EXTEND` and at least 4,096 rows (`_SP_GATHERED_EXPERTS_MIN_TOKENS`, flag default
    4096). Prefill graph capture (max 2,048) and its eager warm-ups never reach it.
  - The DFlash verify step (TARGET_VERIFY) and the draft model never reach it.
  - Decode-shaped autotune dummy runs (DECODE/TARGET_VERIFY) never reach it.
- **Symmetric across ranks:** every TP rank runs the same batch, so `runs_sp` agrees on all of them. `_unreleasable`
  goes from -1 to a value >= 0 at the same pass on every rank, and can never go negative again (reserved >= allocated).
- **No collective.** A device-wide sync waits only for this rank's queued work. That work (earlier NCCL, custom-AR,
  multimem and IPC-event waits) depends only on peer work that peers queued earlier in the same program order.
  - The host-side `/dev/shm` handshake in the pull transport is complete before a GPU wait is issued, so no GPU work
    waits on a later host action of the same process.
  - The call runs on the main thread before `_split_pass` starts the part threads.
- **No in-flight peer read can be cut off.** Peers read only memory that is live in this process: the outboxes and the
  expert tables. `empty_cache` returns only segments that are entirely free.
- **Already exercised:** the same `synchronize` + `empty_cache` already runs at this call site in PL9p whenever
  `trim_cache` trips. Rig runs with forced trims were clean (pl23).
- **Cost:** once per process, a few ms on the first large pass (one sync, one cache flush, and cudaMallocs to regrow).
  That is negligible against the 2x-stock TTFT gate.

### N3. NOTE (borrow pool interaction): the first-pass `empty_cache` can release borrow-pool segments

The next borrow then tears the pool down (`runner_utils/pool.py:348-351`, stock-anticipated). The teardown raises only
if a borrowed tensor is still alive, the same invariant stock enforces at graph replay.

There are two borrow users:
- DFlash verify probabilities (`dflash_utils.py:980`), whose tensors die within the step;
- logprob processing.

At temperature 0 the verify path probably does not borrow at all. Same behaviour as PL9p's trims, so nothing new in kind.

### N4. NOTE (cosmetic): some comments and docstrings are now slightly stale

- `launch.cuh:18-19` still describes the scales as "[rows] fp32".
- The Python op docstring at `kernels/ops/moe/muse_spark_nvfp4_experts.py:302-303` says "[bank rows] (32, plus any
  replica rows)", which no longer fits the scratch (2 weight rows, 32 scales).
- The comment at `layernorm_sp.py:442` says the unreleasable bytes are "free space in CUDA graph pools". The rig measured
  inactive split blocks in the large pool. The code measures whatever `empty_cache` cannot return, so it is correct
  either way.

---

## Claims verified

**A(i). No weight row >= 2 is read in the borrowed call.**
- The borrowed call passes `local_start=0`, `replica_table=None` (the empty `no_replicas` table, count 0) and ids in
  {0, 1, -1} (`muse_spark_expert_lending.py:278-294`, `expert_lending.cuh:186-205`).
- Its size is `num_slots = sum(loan.routes) >= 512` (`_MIN_MOVED_ROUTES`). So it uses the `full` build (<= 1,024 tokens)
  or `route_rows` (> 1,024), never the A-only builds. Those builds would also map correctly (identity `amap`).
- **Id mapping:**
  - `local_slot` (`nvfp4_experts.cuh:251-258`) maps -1 to NEXP. `hg[k] = NO_ID` because `rep_n = 0` (`:1983-1988`).
  - The route-row layout (`nvfp4_experts_routes.cuh:75-79, 107, 227`) keeps only ids in [0, NEXP).
  - So `S.cnt[e] > 0` only for e in {0, 1}.
- **Every weight access goes through `bank_row(S, d.e)` or `alias_row(mv.ha, e)` for a scheduled unit:**
  - A units use `AORD(S, oa)` with `oa < n_active - n_wexp` (`:37-39, 646, 769-772, 788-791`).
  - W units use `order[o]` with `o < n_wexp` (`:756-757`).
  - The dynamic pool uses `j0 + q < nA` (`:869-876`).
  - The early units use `order[a0/NMT]` with `a0 < nA <= n_a*NMT` (`:529-548`), or set bits of the routed mask
    (`:2015-2024`).
  - `order[]` is written only for experts with routes (`:503-504`).
  - `bank_row = amap[e] = alias_row(NEXP*0x01010101, e) = e` with no replicas (`:2109`, `:268-274`). The route-row build
    has `REPLICAS = false` (`:166`).
- **Nothing else touches the bank:**
  - The only `prefetch_l2` targets x (`:2149`).
  - The sentinel restore and the L1 touches read `inter`, `zbuf` and `prevr`, never the bank (`:1048-1110`).
- The tensor maps are built with `dims[2] = rows x NMT`, which covers exactly the 2-row bank.

**A(ii). All 32 scale slots are read, and they exist.** Warps 1..NCW-1 copy `p.gs1/gs2[bank_row(S, e)]` for e = 0..31
(`nvfp4_experts.cuh:2132-2134`). The scratch keeps `slots = w13_shape[0] = 32` scale entries
(`muse_spark_expert_lending.py:139, 143-144`), and the host check enforces `scale_rows >= NEXP`.

**A(iii). The device code is unchanged.** All four device `.cuh` files are byte-identical. In `launch.cuh` only the
check lines changed (`:42-47`). The tensor maps and `Params` are built exactly as before.

**Callers vs the new check** (`rows >= 1`, `rows <= 36`, `scales >= rows`, `scales >= 32`, both scale vectors the same
length):

| Caller | Bank rows / scales | Passes |
|---|---|---|
| Regular `_forward_experts_kernel`, no replicas (`muse_spark_fp4_moe.py:578-593`) | 32 / 32 | yes |
| Regular path with replicas (`muse_spark_expert_replicas.py:52-66`, `muse_spark_nvfp4_moe.py:166-174`) | 32+R / 32+R | yes for R <= 4 (unchanged constraint; replicas are off tonight) |
| Lending's own call (`muse_spark_expert_lending.py:320-331`); `experts_w13` is the bank's first 32 rows when replicas are on | 32 / 32 | yes |
| Borrowed call | 2 / 32 | yes |

The lending scratch's other users:
- `prepare` touches only row 0 (`:240-241`).
- `_pull` fills slots `< len(borrowed) <= 2`. `plan_loans` caps `hosts[borrower] < 2`, and `pack_borrowed_rows`
  asserts `<= 2` pairs.
- Nothing else reads the scratch shape.

**Memory bound (B):**
- **The first read cannot happen at a bad moment:**
  - not inside a capture (guarded);
  - not during load or capture, because SP needs at least 4,096 rows;
  - not with the pass's own tensors allocated (it runs before any pass allocation).
- **Per-rank values** only change local trim timing.
- **The bound has a limit:** about live + U + 7.52 GB at checkpoints (R1).
- **No new hang or ordering risk** (N2).
- **State kept between calls:** `_unreleasable` lives for the process lifetime, and `_scratch` is cached per (device,
  shape). Neither affects outputs.

**C. Nothing else differs** between the trees or between the two patch files.

## Rules questions

- **LOSSLESS:** yes.
  - The scratch rows receive exact copies of the owner's packed rows. The scales are copied exactly, the kernel is the
    same and the routes are the same.
  - The bound changes only when `empty_cache` runs. Torch allocations stay 512-B aligned, so no kernel path depends on
    which addresses come back.
  - Rig evidence: pl36-1, PL9p vs PL9q1 with forced lending, bit-identical on every row; greedy 24/24.
- **SPECIAL-CASING:** none. The only new constant is `rows = _MAX_BORROWED_PER_RANK`, which is the kernel's loan limit.
  `_unreleasable` is measured at run time. Nothing depends on the workload or the load levels.
- **HANG / CRASH:** no new collective, the extra sync is symmetric across ranks, and all callers pass the host check.
  - The launcher's host code changed, so the JIT build key changes. That is compiled at startup as before, with no new
    lazy compile.
  - Rig evidence: pl36-2 ran PL9q1's borrowed calls (loans 63, borrowed 7) with no exceptions and no OOM.
- **MEMORY:** see R1. Net against PL9p at 0.725 is about -0.75 GB to +0.85 GB at the peak. Against stock (inherited
  estimate) that is about -4.3 to -2.75 GB.

## Not verified

- The value of U on the judge, and whether the full four-load peak stays <= +2 GB. That needs a judge run.
- That the launcher compiles with the judge's toolchain. I did not compile it; the rig runs pl36-1 and pl36-2 did.
- pl41 (PL9q1 with tonight's exact flags, judge shape + soak) had no status line yet when I looked.
- Whether the DFlash greedy verify path or logprobs use graph-pool borrowing on the judge (N3).
- The inherited PL9p-vs-stock memory baseline (-3.6 GB).
