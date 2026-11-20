# Batch 80 job B: CE5 validation audit (chain_pull, then queue m, queue n), updated as steps finish

**Tree:** snap-CE5 983726a2e89344d4.

**Tool:** `research/b80/audit_run80.py RUN_DIR --log server-{a,b}.log --min-tokens N`. It runs b76's checks (tracebacks
beyond the stop's, distinct warnings, refusals, retractions / aborts, host-tier lines, replica fills per rank and hash,
o_proj and lending lines, per-turn cached / completion counts, cold artifacts) and adds:
- the pulled-gather counter (`RIG_LOG_PULL`: logs at 1, 10, 100, …);
- "(least of" lines and the late repeat;
- SP-sized prefill batches;
- the allocator OOM warnings.

**Baseline noise, every rig server since X13:**
- 8 × "CUDACachingAllocator … memory allocation failed with OOM … 207,618,048 bytes": DFlash sampling pre-warm's
  graph-pool borrow on the rig, followed by "borrowing=False";
- the stock CustomAllReduce / dtype warnings;
- 2 shutdown tracebacks (`CancelledError`) per stopped server.

## (1) Where the late "least of" lines sit, against the judge's cut

**Judge rule (M, 20 saved judge JSONs):** `startup_log.text` keeps the first ~8 KB and the last 24.0-24.5 KB before the
first request.

**Rig, CE5 pull side (`sppair-tp4-e128h64-plCE5/server-b.log`):**
- 25 "(least of 4 ranks)" lines: 4 ranks × 5 at load (lines 105-124), and 5 from rank 0 at the first verify forward
  (lines 333-337, glued after a tqdm bar).
- From the last of them to the first request (the warm-up's "Prefill batch", line 517): **21,306 B**, inside 24 KB on
  the rig.
- Of those bytes, 9.4 KB are rank-prefixed lines and 11.9 KB are other lines. The other lines are mostly rig-only: the
  8 allocator OOM warnings, shim lines, full tqdm bars, "Engine startup timings".
- Doubling the per-rank part for 8 ranks would give ~30.7 KB (cut), but that overstates the judge, whose content
  differs. Hence the direct judge measurement below.

**Judge, measured on its own saved logs, Nov 14-16 runs with prefill graphs capped at 2,048:**
- The first "Capture target verify CUDA graph begin" line is **17.4-19.0 KB before the cut**, against a 24.0-24.4 KB
  tail. **Margin 5.2-6.7 KB.**
- CE5's late block lands right after that line and adds ~1.3 KB, so **it is kept**.
- **With T (no host tier, the Nov 18 flags)** the 4.6-4.8 KB of host-tier lines after verify capture disappear (they
  were in all four Nov 16 tails). The margin grows to ~10 KB.

**A later hook, if more margin is ever needed (judge bytes from the line to the cut):**

| Point | Bytes before the cut | What it needs |
|---|---|---|
| Last verify-capture batch | ~15.0-16.9 KB | model code only: log when capturing and the verify batch size is the smallest captured (1) |
| Draft verify capture end | 12.4-14.0 KB | code in the DFlash worker |
| DFlash sampling pre-warm | 7.1-11.7 KB | code in the DFlash worker |
| Scheduler's "max_total_num_tokens=…" line | 7.9-10.9 KB | code in the scheduler (frozen class) |

**None is needed for the Nov 18 flags.**

## Steps

| Step (logs) | Proven | Not proven / findings |
|---|---|---|
| **pull 1: dummy pair, 8K chunks, SP from 1,024 tokens, flag 1 in flight** (`sppair-tp4-e128h64-plCE5`, a = no flag, b = flag) | **Pair:** rel L2 0.0 on every shard (bit-identical on the rig: same cuBLAS choice per block here). Both servers: 0 non-shutdown tracebacks, 0 refusals / retractions / aborts. **Counter:** pulled gathers 0 on a, ≥ 10 on b. Both the "1" and the "10" lines (b lines 219-232, 15:00:09-10) come from the prefill graph capture, before ready (line 339): 512 shard rows = 2,048-token buckets. Serving added fewer than 90 more calls (no "100" line; 7 SP-sized batches × 5 layers = 35 fits). So the counter proves that the capture took the pulled path. **That serving forwards take it is proven by step 2** (the wrong-peer control breaks the output). **Load lines:** a has 15 "(least of)" lines (4 × 3 + 3 late), b has 25 (4 × 5 + 5 late). **SP g line** (rig, ranks share one GPU): all-gathered 872.7 ms against pulled-1 12.4 ms at 4,096 rows; meaningless as speed, but present and parsed. **TP all-reduce line:** 27,006 us each on the rig (NCCL, custom all-reduce disabled on PCIe-only detection). Not a speed number | **The counter cannot separate serving forwards from graph warm-ups.** Only lower bounds (1 / 10 / 100). Memory at ready is not in the pair log |
| **pull 1b: same pair, 3 in flight** (`pl3CE5` b) | rel L2 0.0. 0 non-shutdown tracebacks. Counter ≥ 10 (512 rows). 25 load lines | — |
| **pull 2: negative control, wrong peer** (`plbCE5` b) | FAILS as it must (rel L2 1.27). The b server is clean otherwise (0 non-shutdown tracebacks, 25 load lines). The pulled counter shows 0, because `RIG_LOG_PULL` was not set for this step, so the control is visible only through the wrong rows | — |
| **pull 3: dummy pair 16K, lending + replicated o_proj + 2 replica rows, KV 60K** (`plxCE5`) | b (flag) reached ready (15:20:28) with 0.92 GiB free per rank. The load lines are present. Nothing about the pull path is proven: **b HUNG at its first request** (see "Finding: rank-asymmetric multimem fallback" below) | **b: watchdog after 300 s** (15:27:57, one batch of size 1 in flight, /health 503 throughout, no traceback). At the first request, only TP3 logged "multimem all-gather disabled (CUDA driver error: out of memory … cuMemCreate)". TP0-2 logged nothing. **a (WITHOUT the pull flag) crashed: `torch.OutOfMemoryError` at the first large SP forward,** in `sp_exit_gather` (layernorm_sp.py:202) asking 256 MiB with 170 MiB free; avail mem after capture was 2.7-3.9 GB per rank. The other ranks then died on ncclRemoteError. Rig capacity, the same class as X13's first shape step, on the side without the flag, so **not a pull-flag finding**. But the pair cannot compare until a is rerun with a smaller pool. Open: whether CE5's free memory at ready is lower than X14's with the same flags (load-time transients should be returned before KV sizing) |
| **pull 4: 4-rank multi-turn soak, every flag + pull 1, 8K chunks, prefill graphs to 2,048, KV 400K** (`vattn-tp4-e128h64-pullCE5`) | Nothing: **the server never reached ready** | The launch failed after 62 s. All 4 ranks hit `torch.OutOfMemoryError` (16-32 MiB asked, 2-10 MiB free) in target prefill graph capture, after "Memory pool end. avail mem=5.92 GB" (KV 400K + SWA 320K + draft pool). The summary's "tracebacks 4" are these 4 capture OOMs and its "pulled qkv gathers 10 (shard rows 512)" comes from the 2,048-row prefill graph capture (lines 231-244, 15:30:34-35, before the OOM), not from serving. Rig capacity: 400K tokens is too large a pool with lending, o_proj and 2 replica rows on one 80 GB GPU. **The soak has to be rerun with a smaller pool (≤ 60K, as in step 3r) before it counts** |
| **pull 5: real-like weights (no shared experts), lending + o_proj + 2 replica rows, 8K chunks, graphs to 640, pool 200K; a = no pull, b = pull 1** (`sppair-tp4-e128-real-plrCE5`) | Nothing about the pull flag: **neither side served a compared prompt** | **a** reached ready with 1.32-3.44 GB free on the shared GPU. It served the 151-token warm-up, then at the 1,300-token prompt two ranks hit `torch.OutOfMemoryError` (64 / 128 MiB asked, 34 MiB free) in `muse_spark_layers.py:117` under `self_attn_input_norm`. The others died on the NCCL watchdog (remote process exited). a left 1 hidden dump (the warm-up). Its multimem line was symmetric (all 4 ranks, "overlapping devices"), so the build fitted at ~1.5 GB free. **b** never reached ready: the DFlash `prewarm_sampling` → flashinfer `top_p_renorm_probs` `empty_like` asked 198 MiB with 80 MiB free (the allocation behind the 8 baseline allocator warnings, which here also failed its fallback). Free after draft-verify capture: a 3.44 / 3.44 / 3.41 / 1.55 GB, b 3.21 / 3.18 / 1.95 / 1.32 GB. The pull outbox explains ~128 MiB of that (4 ranks × 2,048 rows × 8,192 × 2 B); the rest is ordering on the shared GPU. **"5 first layer: FAIL" is not a numerics result: b has no dumps.** Rig capacity: pool 200K on real-like, unshared expert weights. A rerun needs `MAX_TOTAL_TOKENS` ≤ 45-60K. Queue m's pull rungs are all on the dummy e128h64 model, so as planned **no real-like-weights run exercises the pull flag**. The dummy pairs already carry real attention values through the pulled path (steps 1/1b/2), so this gap is about stacking with real expert values, not the copy itself |
| **pull 3r: dummy pair 16K, lending + o_proj (no replica rows), pool 45K** (`sppair-tp4-e128h64-plyCE5`, queue m0) | The new shim works: `multimem_disabled_per_rank: {}`, no hang, a clean crash. Nothing about the pull path | **Both sides ran out of memory in the first 16K-row eager forward.** Free at ready: a 6.0-4.1 GB, b 5.8-3.9 GB (last value per side = what the card had left). a: `muse_spark_layers.py:187` asked 128 MiB with 32 MiB free. b: `muse_spark_expert_lending._borrowed_outputs` → `muse_spark_nvfp4_experts` asked 40 MiB with 22 MiB free. No dumps, and no rec-a.json. **Root cause, shared with steps 3 and 5 and the queued 5r:** CE5's `engine.py:1925` does `setdefault("CUDA_MODULE_LOADING", "EAGER")` under SP (2.2 GB per rank, 8.8 GB on the card). `launch.sh` overrides it only with `RIG_LAZY=1`, and queue m exports that at line 34, **after** 5r. None of the `run_sp_tree_pair` steps had it. The shape runs had it ("# env CUDA_MODULE_LOADING=LAZY"), so X13's o_proj + 2 replica rows shape run had 13.5 GB free and these pairs ~4 GB. Prefill graphs at PGM 640 took ~7 GB more (free 15.4 → 8.5 GB during their capture). Reported to main with the rerun advice: `RIG_LAZY=1`, and if needed `--cuda-graph-backend-prefill disabled` on both sides |
| **pull 3s: 3r again with `RIG_LAZY=1`: dummy pair 16K, forced lending + replicated o_proj, a = no pull, b = pull 1, pool 45K** (`sppair-tp4-e128h64-plzCE5`, queue m) | **PASS. rel L2 0.0 on all 8 dumps:** hs + aux of the two 16,384-row passes, the 616/640-row graph pass and the 3,616-row tail. Both logs have "# env CUDA_MODULE_LOADING=LAZY". 0 non-shutdown tracebacks, 0 CUDA OOM errors, 0 refusals / retractions / aborts. `multimem_disabled_per_rank: {}` (the shim skips the build). Lending active on both sides (`stages 10, loans 55, borrowed 6-10`), o_proj exchanges ≥ 10 on both. **Pull counter:** a 0, b "1" at 15:52:29 and "10" at 15:52:53, **both after ready (line 359) and at 4,096 shard rows**: the two 16,384-row serving passes × 5 layers. Unlike steps 1/1b, **this proves that serving forwards took the pulled path** (PGM 640 < the 1,024-token SP floor, so capture never pulls). Load lines: a 15, b 25. Free at ready (last value): a 12.0 GB, b 12.8 GB (ordering noise, no cost visible) | The pair is bit-identical because on the rig both gathers produce the same rows in the same order (same cuBLAS choice per block), as in step 1 |
| **5r: real-like weights (unshared experts), forced lending, a = no pull, b = pull 1, pool 45K, lazy, PGM 640, 8K chunks** (`sppair-tp4-e128-real-plqCE5`, queue m; dumps kept in `rig/keep/plqCE5-{a,b}`) | Both servers clean: 0 tracebacks, 0 OOM, `multimem {}`. b's pull counter: "1" at 325 shard rows (the 1,300 pass), "10" at 2,048 (the first 8K pass). **11 of 12 dumps bit-identical:** the 8,192 passes (with lending), the 808-row TP pass and the 3,616-row SP pass, which takes the same plain SP expert route_rows build as 1,300 | **The 1,300-row pass (first eager SP pass, 325 shard rows) differs:** tap 0 rel 6.84e-2, last tap 1.16; the first token differs (logits are flat on this model). **Structure (see the 5r section below):** 13 rows bit-identical at tap 0, 12 of them in rows 0-102. The o_proj-flag control (plq-a vs plr-a) has the same magnitude but **0 identical rows**. So the difference enters through attention's q/k/v (the flag's own path), not through a per-row op |
| **queue m: 16-m-tile A/B (X13 vs CE5 kernels)** (`logs/ab-w16.out`) | mean rank x0.924 at 16,384 rows, x0.918 at 8,192; slowest rank x0.912-0.927 | timing only |
| **queue m: twin runs** (`twin-ce5-long`, `twin-ce5-ag`, `twin-ce5-pull`) | exit 0. Numbers are in the coordinator's log entry | timing only |
| **queue m: shape, Nov 18 flags (lending + 4 replica rows), KV 100K, lazy** (`shape-snap-CE5-rep4`) | 2 of 2 rungs clean. 13 + 52 requests, every reply 220 tokens, every later turn's cached prefix ≥ 90%. 0 non-shutdown tracebacks, 0 refusals / retractions / aborts, 0 CUDA OOM. Replica fills 20 (5 per rank), hashes on all ranks. Lending active. 21 SP-sized batches. **Free at ready 14,837 MiB vs X13's 13,797 with the same flags: CE5 costs no memory** | — |
| **queue m: shape, Nov 19 flags (lending + o_proj + 2 replica rows), KV 95K, lazy** (`shape-snap-CE5-op2`) | 2 of 2 rungs clean, same checks; o_proj exchanges ≥ 10; fills 20; **free 14,579 MiB vs X13's 13,563** | — |
| **queue m: shape, pull flags (Nov 19 + pull 1), KV 95K, lazy, judge SP floor 4,096** (`shape-snap-CE5-pull`; one of the soak stand-ins) | 2 of 2 rungs clean: 13 + 52 requests, all 220-token replies, cached prefixes ≥ 90%, 0 non-shutdown tracebacks, 0 OOM, no refusals / retractions / aborts, `multimem {}`. Fills 20, o_proj ≥ 10, lending active. **Pulls during serving:** "1" and "10" after ready (line 364), at 4,096 shard rows; 7 SP batches (≥ 4,096 tokens: 8,734, 14,502, 5 × 16,384) × 5 layers = 35 pulls, so no "100" line. Load lines 25. Free 14,347 MiB (Nov 19 without pull 14,579: the flag costs ~0.23 GB on the card, ~58 MiB per rank on the rig) | The audit's `sp_sized_prefill_batches` counts from 1,024; the shape rungs use the judge's SP floor of 4,096, so pass `--min-tokens 4096` for them |
| **queue m: replica chain on CE5 (stopped by hand at 17:36 in step c)** (`chain-CE5-rep*`, `sppair-tp4-e128-real-rpsnap-CE52`) | **R1 kernel PASS** (96 steps, 0 failed, 836 moves, max err 2.5e-3, 1,195 of 1,202 controls caught). **R2 pair** (real-like, lazy, lending flag, replicas off / 2 rows): all 7 prefill dumps bit-identical, verify slices differ as designed (slice 0 within rounding), PASS / PASS. Both servers clean (0 non-shutdown tracebacks, 0 OOM, `multimem {}`), and b's replica rows filled 10 per rank | The R2 prefill passes, including the 1,300-token prompt, ran as prefill graph replays (PGM defaults to 8,192 in this script; the dumps are bucket-sized: 832, 1,536, 2,048), so they say nothing about the eager 1,300 pass of 5r. Steps c (controls) onward and the rest of queues m / n / o are to be re-queued |

## Finding: rank-asymmetric multimem fallback (explains the step 3 b hang)

**Mechanism (`triton_symm_mem_ag.py`, stock file, unchanged by CE5):**
- `MultimemAllGatherer` builds its symmetric buffer lazily, on its first eager call (`__call__` → `_build`, lines
  495-554).
- `create_state` does `symm_mem.empty(max_tokens × hidden)` (a per-rank `cuMemCreate`), then `symm_mem.rendezvous`,
  which is a collective.
- `_build` catches any exception **per rank**, logs "multimem all-gather disabled (…)" and returns None. That rank then
  uses NCCL `tensor_model_parallel_all_gather`. Nothing tells the other ranks.
- If one rank fails at `empty` and the others do not, the others block in the rendezvous while the failed rank blocks
  in NCCL. **Deadlock.**

**The step 3 b log matches this exactly:**
- TP3 logged the cuMemCreate OOM at the first request.
- TP0-2 logged nothing. On the rig the rendezvous always fails on all ranks with "detected allocations from overlapping
  devices" (warm-V3, real-qV5, real-lnR1: all four ranks log it in the same second). Here none of them logged it, so
  they never got out of the rendezvous.
- Then the watchdog fired at 300 s with one batch in flight and no traceback.
- **Why one rank:** the 4 ranks share one GPU's free memory (0.92 GiB at ready). The first three `cuMemCreate`s fit
  and the fourth did not.

**Who calls it in CE5:**
- Our DFlash split fc (`models/dflash.py:793`, `SGLANG_OPT_DFLASH_SPLIT_FC`, default True; in every patch since K).
  It is sized `recommended_max_tokens(include_prefill=True)` = max(chunked prefill, max prefill tokens, running ×
  draft tokens) rows × hidden × 2 B. That is 256 MiB at 16K rows × 8,192, and 512 MiB with queue n's 32K flags.
- Stock `logits_processor.py:517`, at decode size.
- Under capture `_build` returns `_UNINIT`, so the graphs hold NCCL. The build happens at the first eager call, which is
  the first request's prefill chunk above the 2,048-row graph cap. That is after KV sizing, from the memory left over.

**Judge risk: low, not zero.**
- Each judge rank has its own GPU. patch-U's scored run showed ~25.8 GB `startup_available` on rank 0 at 0.78, so a
  256-512 MiB `cuMemCreate` fails only if one rank is nearly full.
- Not patch-U's hang: the build happens at the first request, in the 1-user rung, which passed. U hung ~7 min after
  ready.
- It would matter if a future conf pushed mem-fraction to the edge, or if a rank's memory differed (lending / replica
  rows sized per rank).

**Rig consequence:**
- Any rig pair with 16K+ chunks near the memory edge can hang this way instead of failing cleanly: queue m0's 3r (16K,
  pool 45K), queue n (16K / 32K).
- A hang there is a rig artifact, not a tree defect, when only one rank logs the multimem OOM.
- On the rig multimem never works anyway (overlapping devices), so disabling the gatherer on the rig loses nothing.

**Fixes (not applied: research/ only):**
- **Rig:** a shim switch that constructs `MultimemAllGatherer(enabled=False)` (or makes `_build` return None) under
  `RIG_*`. Results are identical, since the rig always falls back.
  Ready to paste into `rig/shim/sitecustomize.py`, before the final `_Finder` line. The line matches once in
  snap-CE5 and in stock:
  ```python
  if os.environ.get("RIG_NO_MULTIMEM") == "1":
      # One GPU: the multimem rendezvous always rejects overlapping devices, and the lazy build at the first request
      # can OOM on ONE rank and leave the others in the rendezvous (deadlock). Start on NCCL instead.
      _SOURCE_PATCHES.setdefault("sglang.srt.distributed.device_communicators.triton_symm_mem_ag", []).append(
          ("        self._state = self._UNINIT if enabled else None\n", "        self._state = None\n"))
  ```
- **Tree (optional, ~15 lines, fits in the 14.3 KB left under the cap):** in `_build`, try the `symm_mem.empty`, then
  all-reduce a success flag over the TP **cpu_group** (gloo, MIN) **before** the rendezvous. If any rank failed, every
  rank frees its buffer and returns None. Repeat the agreement for `multicast_ptr == 0`. Every rank reaches `_build` in
  the same call (same batch, same shape tests), so the extra gloo collective is symmetric. Alternative: build eagerly in
  post-load, before KV sizing, with the same agreement step.

**Coordinator's decisions (15:40 UTC):**
- The tree stays CE5, frozen. There is no tree-side fix; the hazard is noted as a latent stock hazard for the PR notes.
- **Rig:** since 15:35 UTC the shim makes `_build` return None at once when `RIG_SHARED_GPU=1`; `RIG_MULTIMEM=1`
  restores the attempt. Servers launched after 15:35 take NCCL on all ranks from the start, so their logs have **no**
  "multimem all-gather disabled" line. Servers launched before (step 5 a, ~15:31) still try the build.
- Step 3 is rerun as 3r (queue m0: no replica rows, pool 45K).
- Step 4 is not rerun. Queue m's rungs with the pull flags stand in for the soak: shape -pull (1 and 4 conversations ×
  13 turns), shape16 -c16op2, the cold ladder and the second eager rung.
- **Audit check from here on:** `audit_run80.py` prints `multimem_disabled_per_rank`, `MULTIMEM_ASYMMETRIC`,
  `watchdog_timeouts` and `cuda_oom_errors`. After 15:35 the expected value is `multimem_disabled_per_rank: {}`.

## 5r: what the 1,300-row difference is made of (CPU analysis of the kept dumps)

**Tap 0 (layer 0 output, `aux-0` columns 0-8191) of the 1,300-row pass:**

| pair | rel L2 | median row | bit-identical rows |
|---|---|---|---|
| a vs b (pull flag) | 6.84e-2 | 7.6e-3 | 13: 0, 1, 2, 11, 15, 46, 47, 58, 72, 73, 74, 76, 102 |
| a vs plr-a (o_proj flag, no pull) | 6.75e-2 | 7.7e-3 | 0 (row 0 differs) |
| b vs plr-a | 7.91e-2 | 8.2e-3 | 0 |

- Pull pair, in more detail:
  - Differing rows have 65-91% of their elements different, about 2 bf16 ulps.
  - 44 rows exceed 0.05: routing flips.
  - The difference vectors are uncorrelated across rows (mean |cos| 0.013).
  - Median per 100 rows: 6.4e-3 in rows 0-99, then 7.4-8.2e-3.
- **Inference.** A per-row source (o_proj, experts, norms, residual) leaves no positional pattern, as the o_proj control shows. The
  pull pair keeps rows 0-2 and a few other early rows bit-identical, and none after row 102 (chance under a per-row source: ~1e-12).
  - That is the signature of some q/k/v elements differing by one bf16 rounding in a fraction of rows. A row stays identical only
    while every key it attends to is identical.
  - It is not stale pulled rows. Rows 3-10 differ only by ulps, and causality rules out the big-error rows at 17+ as their cause.
  - So the qkv projection's output differs in-server (input or GEMM), although `tests/block_gemm_bits.py` gave identical
    bits for 4 × 325 vs 1,300 rows in a standalone process.
- **Experts excluded:**
  - All 5 layers of `muse-L5-e128-real` have NVFP4 experts. There is no BF16-expert layer. The BF16 GEMMs are attention q/k/v/o/gate and the
    pre/post expert projections; the router is F32 (TF32 on).
  - The 1,300 pass takes SP-gathered experts with counts None (`_SP_LENDING_MIN_TOKENS` = 5,120), our route_rows build (more than 1,024 tokens),
    1 launch.
  - The 3,616 pass takes the same build (2 launches) and is bit-identical.
  - Cross-call state (two scratch copies alternating by generation / grid, sentinel restore, two ctrl sets, a route table that is fully
    written by the layout kernels before the expert kernel reads it, fixed-order reducer and combine) is restored every call.
- **Tests sent to main:**
  - T1: a dummy pair with lazy loading, PGM 640, lengths 1100-3616, without / with the pull flag. Steps 1/1b ran 1,300 inside a
    2,048-row graph and never pulled at 325 rows.
  - T2: an in-server shim in `_pulled_gather_matmul` that compares each peer block's input with an NCCL all-gather, and its output with
    `F.linear` over the same rows.
  - Queue o: o2 separates size from first pass; o1 decides run-to-run noise.
- **Relevance to the judge:**
  - With default flags the judge's SP floor is 4,096 tokens (`_SP_GATHERED_EXPERTS_MIN_TOKENS`), so the smallest pulled
    shard there is 512 rows (n = 2,304). The 5r pair lowered the floor to 1,024, which made the 325-row shard possible.
  - In-server, the pulled form was bit-identical at 904 and 2,048 shard rows (5r) and at 4,096 (3s). The standalone test
    covers 512-2,048 at n = 2,304.
  - The 1,300 difference has the shape of a rounding-order change (ulp-level in q/k/v, no garbage rows), not of a wrong
    copy.
