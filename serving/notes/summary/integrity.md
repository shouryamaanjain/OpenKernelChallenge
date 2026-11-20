# Integrity fact sheet: serving track entry (SGLang v0.5.23 patch)

> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,
> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are
> `notes/handoffs/<file>`;
> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are
> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying
> `final/patch-PL9q31.diff` to SGLang v0.5.23.

Scope: the final submitted patch `patch-PL9q31.diff` (sha256 prefix ae3519153e7e10f3, 399,971 B, 38 files), its
applied tree `research/b125/q31/tree-cand31/python/sglang` (called **T/** below), and the rules in `RULES.md`.
Paths are relative to `serving` unless they start with T/. "Log" = `rig/RESEARCH_LOG.md`.

Final scored run: job 39c62dbb, PL9q31 with the Nov 19 flags, score 2.8166, VALID: decode KL 0.012, prefill KL
0.051, agreement first 0.95 / later 0.97, memory -6.8 GB against the +2 GB limit (log:8052-8059). Exact flags:
`serving_flags` in `rig/logs/judge-39c62dbb.json`.

---

## (a) The two failed / out-of-rule scored runs

### Nov 16, job da946602 (patch-U): hung, scored as "crashed"

- What the judge returned: `status = crashed`, `error = ClientPayloadError`, crash event "SGLang's scheduler
  watchdog stopped the server: a scheduler made no progress within its timeout (a hang ...)", note "No server
  exception was captured" (`rig/logs/judge-da946602.json`, `result.crash`; text log `rig/logs/judge-da946602.txt:40-44`,
  ran 17:46). Flags included `--mem-fraction-static 0.78`, `--layernorm-sp-lend-experts`,
  `--layernorm-sp-replicate-o-proj` (same JSON, `serving_flags`).
- Timeline: ready 03:35:25, pod killed 03:47:40; no rung reported; the same patch had passed a 32-user check that
  night (log:2274-2280).
- Where it hung: default 300 s watchdog, so the hang began at most 435 s after ready; with the 10-slot scored
  ladder that is inside the 4-user rung if the judge goes load by load (log:2340-2345, from `research/b68/hang.md`).
- Root cause: **never established.** The CPU hang audit found "no concrete defect" (log:2335-2339;
  `research/b68/hang.md`); the rig could not reproduce it (1-user 13/13, 4-user 52/52 judge-shaped rungs,
  log:2307-2310); a 635,559-call fuzz of patch-U's expert kernel found no hang (log:2414-2415). Leading hypothesis
  (explicitly "no proof"): CUDA lazy module loading / first-use kernel builds and first large NCCL messages
  happening mid-serve beside kernels that wait on other ranks, a documented deadlock class with a matching public
  SGLang report (log:2422-2429, 2451-2489). Other ranked suspects: the 2-part pass band, mem-fraction 0.78, lending
  at small passes (log:2346-2351).
- What we changed:
  1. Removed everything recent from the candidate line (pipelining, JIT RMSNorm, /generate rider) -> patch-V7
     (log:2298-2303).
  2. `CUDA_MODULE_LOADING=EAGER` when SP is on (patch-V8, log:2430-2436); still in the final tree:
     T/srt/entrypoints/engine.py:1924-1925, comment in patch-PL9q31.diff:6828-6831.
  3. Load-time warm-ups of the config-specific kernels and of large collectives (patch-V9, log:2491-2498); cold-cache
     ladder showed no late builds of our kernels (log:2706-2714).
  4. Process rules: no scored run of a tree whose loads 1 / 4 / 16 were not checked on the judge; checks load by
     load with a diagnostic branch (log:2297-2299, 2352-2359; memory note okc-serving-work-state.md:82).
  5. Later: a peer-wait timeout so a stalled peer raises instead of hanging: `_PEER_TIMEOUT_S = 300.0`
     (T/srt/layers/layernorm_sp_pipeline.py:146; "a stalled peer raises after 300 s ... intended", log:4572).
- No later scored run hung (Nov 17, 18, 19, 20 all completed; log:4096, 5604, 8052).

### Nov 17, job e9e77289 (patch-PL5): passed, score 2.607, but memory +13.5 GB over stock

- Judge record: `result.passed = True`, `frontier.score = 2.607`, `gpu_memory.over_stock_gb = 13.5`,
  `gpu_memory.limit_gb = 2` (`rig/logs/judge-e9e77289.json`). The 32-user check of the same patch and flags an hour
  earlier read +1.4 GB (log:4109-4112).
- Why it was submitted: the 32-user CHECK's memory was compared with the cap, but a scored run is
  the whole 1/4/16/32 ladder on one server; "My error" (log:4089-4095, 4127-4128).
- Root cause (established on the rig by allocation recording + replay, not by a judge log, which returns none):
  PyTorch's CUDA caching allocator grew over a long run of SP passes of varied sizes; blocks cut for one pass size
  do not fit another pass's tensors, so new segments are mapped while old ones sit wholly free. Not a leak: every
  1 MiB+ block dies inside its pass; no OOM because torch frees cache on a failed cudaMalloc (log:4176-4210). The
  replay model reproduces the judge pattern: flat to 16 users, +12 GiB at the 32-user rung (log:5059-5060;
  memory note okc-serving-memory-calibration.md:15 "unbounded PL9q1 +22..25 GiB ... the Nov 17 +13.5 GB event").
- What we changed:
  1. A per-pass bound on reserved memory: PL5m `trim_idle_cache` (log:4130-4144) -> PL5n `bound_pass_memory` /
     `trim_cache` (log:4231-4241) -> final: T/srt/layers/layernorm_sp.py:402-435 (`_PASS_BYTES_PER_ROW = 160 * 1024`;
     empties the cache only when reserved exceeds live + 160 KiB x largest pass rows).
  2. Lower `mem-fraction-static` (0.73 -> 0.72 -> 0.7406 in the final flags).
  3. A calibrated predictor of the judge's reading from rig allocation replays (memory note
     okc-serving-memory-calibration.md:10-13).
  4. Result: every later scored run inside the rule: Nov 18 -6.8 GB (log:5604-5606), Nov 20 -6.8 GB (log:8054-8055).
- The Nov 17 run stayed on the board as "passed 2.607" (log:4516-4517); it was not withdrawn. The board keeps the
  best run, which is now the valid 2.8166 (log:8066).

---

## (b) Audits of our patch against the rules

### Count

- **26 written rules-audit reports** (every one by a fresh read-only agent): 16 in `research/b90/`, plus b111,
  b112, b119/AUDIT-opus-1, b121, b124, b126, b127 (three), b130.
- **2 rules audits recorded only as text elsewhere**: the Nov 14 audit "E16" (`research/intel.md:2717-2844`,
  log:597-616) and a peer session's compliance audit of the 2.7543 run, PL9q12 (log:7440-7452).
- **2 audit briefs** (not audits): `research/b109/AUDIT-BRIEF-nov20.md`, `research/b119/AUDIT-BRIEF.md`.
- **8 technical (non-rules) audits**: b49 first-use, b53 rank-order, b55 wall, b59 x2, b68 hang, b75 py_audit,
  b76 x13 validation, b80 ce5 validation.
- Plus GPT (Astra) co-reviews R19, R21, R22 of the last deltas (log:7643, 7779-7783, 7865-7869).
- **No audit returned a blocker or a NO-GO.** Verdicts were "GO WITH RISKS", "SUBMITTABLE (WITH RISKS)" or "submit
  as is". Per-audit detail is in the appendices.

### Summary table (newest first)

| Audit | Audited | Verdict | Top findings and disposition |
|---|---|---|---|
| `research/b130/audit/AUDIT-block16.md` (Nov 20 00:10) | flag idea `--speculative-num-draft-tokens 12/16` on T/ | "nothing crashes; one large fast path is lost" (:8) | B1: fused verify attention falls back to stock at block != 8 (:10-21). Idea closed, not submitted (log:7986, 7997) |
| `research/b127/audit-final/AUDIT-PL9q31-final.md` (Nov 19 21:11) | **final patch** PL9q31 + flags | "SUBMITTABLE WITH RISKS" (:3) | R1 rank-identical lattice scores never measured on 8 ranks (:163); R2 second-search latency (:164); R3 ladder incomplete (:165), later green (log:7880); R4 29 B size margin (:166); R5 SASS alignment (:167). Nits: dead `full_like` fallback (:169). Accepted; PL9q31 chosen (log:7916) |
| `research/b127/audit-bar/AUDIT-PL9q30-q31.md` (Nov 19 20:22) | barrier fix PL9q30 / PL9q31 | q30 "SUBMITTABLE", q31 "SUBMITTABLE WITH RISKS" (:3-9) | Confirms the cross-warp race of PL9q26/27 at PTX level and that `tl.debug_barrier()` closes it (:14-30, 70-104); notes the q26 and q27 audits had missed it (:121-122). Fixed by the barrier (log:7724, 7769-7778) |
| `research/b127/audit-q27/AUDIT-PL9q27.md` (Nov 19 18:53) | consensus delta PL9q27 | "SUBMITTABLE WITH RISKS" (:3) | F1 MEDIUM second-search cost (:18); F2 LOW thin comment (:44); F3 INFO dead fallback (:60); F4 INFO JIT (:69). PL9q27 then WITHDRAWN for a nondeterministic wrong result found by stress tests, which the audit had not seen (log:7671-7694) |
| `research/b126/AUDIT-PL9q26-full.md` (Nov 19 18:30) | full PL9q26 diff + flags | "SUBMITTABLE WITH RISKS" (:3) | R1 MEDIUM/LOW rank identity of lattice scores (:24-42; measured bit-identical on 4 ranks, log:7563-7565); R2 LOW/MEDIUM history ring outside memory planner, on by default, 1-2 GiB at default request cap (:44-56; "PR-quality debt, not touched", log:7560-7562: **open**); R3 16 users not checked (:58); R4 size (:65); R5/R6 INFO |
| `research/b124/AUDIT-PL9q25.md` | PL9q25 | "SUBMITTABLE" | two cosmetic comment concerns, fixed in q26 (AUDIT-PL9q26-full.md:256-257) |
| `research/b121/AUDIT-proposal-independence.md` | lookup proposals | "No systematic dependence found" (:10) | U1 rank-identical proposals have no runtime guard (:18-20): accepted, rests on 4-rank tests |
| `research/b119/AUDIT-opus-1.md` | PL9q14-q22 lookup builds | "submit as is" (:64) | F1 eager fallback compiles mid-run; F3 ring allocated before free-memory check: unchanged in PL9q31, no logged decision (Appendix C) |
| `research/b112/AUDIT-last-run.md` | PL9q12 + D + 4 replica rows at 0.7754 | "GO WITH RISKS" (:1) | an exact resend of a scored run's patch + flags is a duplicate on the judge, not run (job 9c8a69be; log:6838-6846) |
| `research/b111/AUDIT-planB-tonight.md` | PL9q12 plan B | "GO WITH RISKS" (:1) | see Appendix C |
| Peer session audit (log:7440-7452) | PL9q12 (2.7543 run) | "within the rules, no hard violation" | lending BF16 add (borderline precision); `SGLANG_SPEC_TP_SYNC` "rng" for every model; default-on generic changes; replica table chosen once; soft memory budget; host spin on pull counters; verify-attention wording. "Decision: none of the hardening edits tonight ... Recorded as debt" (log:7450-7452) |
| 16 x `research/b90/AUDIT-*.md` (Nov 17-18) | V9, PL5p, PL9p ... PL9q12-final | all "GO WITH RISKS", 0 blockers | Appendix A and B |
| Nov 14 E16 (`research/intel.md:2717-2844`) | wt-next candidate | ranked risk list, no blocker | most fixed on Nov 14 (log:597-616); Appendix C |

### What the audits did NOT catch

- The cross-warp race in the lookup's apply kernel (PL9q26 / PL9q27) passed two audits; it was found by our own
  stress tests and root-caused at 20:09 on Nov 19 (log:7724), then confirmed by audit-bar (:121-122). The race
  fired in PL9q26's own kernel 6 times in 100,000 graph-only calls at 32 requests (log:7803). PL9q31 has the barrier.

---

## (c) Four named findings, in the FINAL tree

### (i) Lending-combine BF16 add

- Code: T/srt/layers/muse_spark/muse_spark_expert_lending.py:275-322 (`run_experts`). The rank first computes its
  own experts' partial with lent routes masked (:294-307), then runs the borrowed experts on the rows it took over
  (:312-321, `_borrowed_outputs` :243-272), then **`return partial.index_add_(0, rows, outputs)`** (:322). Both
  `partial` and `outputs` come from our NVFP4 experts op, which allocates `out = torch.empty_like(hidden_states)`
  (T/kernels/ops/moe/muse_spark_nvfp4_experts.py:307), i.e. BF16. The kernel accumulates each row's routes in FP32
  and rounds once to BF16 ("kernel sums in fp32", log:5185).
- When it runs: SP prefill passes of >= 5,120 rows with `--layernorm-sp-lend-experts` (on in the final flags):
  T/srt/models/muse_spark.py:130, 1096.
- Exact with respect to stock? **No, not bit-exact.** For a borrower's rows, the borrowed routes' sum is rounded to
  BF16 separately and then added to the rank's BF16 partial in BF16: one extra BF16 rounding against stock's single
  FP32-accumulated sum per rank (AUDIT-PL9q9-final.md:67-68, 83-87; peer audit log:7441-7444). Same format (BF16), no
  lower-precision type, no skipped route ("Every route still runs once, on byte-identical weights",
  AUDIT-PL9q9-final.md:65). Rated LOW ("not 'lower precision'", AUDIT-PL9q9-final.md:83-87, 264) and "borderline
  precision point" by the peer audit (log:7441). For comparison, stock's cross-rank BF16 all-reduce also rounds per
  step; our pull reduce-scatter sums in FP32 in rank order with one BF16 rounding (AUDIT-PL9q9-final.md:61-62).
- Earlier defect fixed: duplicate rows in `index_add_` (a row holding both borrowed experts added twice with BF16
  atomics, nondeterministic; `research/intel.md:6701-6704`). Final code packs such rows into one slot: comment at
  T/srt/layers/muse_spark/muse_spark_expert_lending.py:317-318.
- Disposition: **accepted, not changed** ("none of the hardening edits tonight ... Recorded as debt", log:7450-7452).

### (ii) Verify-attention scaling wording

- Code: T/kernels/jit/csrc/muse_spark/verify_attention.cuh:1-3 (header: "Query and new cache rows bit-identical to
  the stock chain; output = FA3's up to f32 sum order (f32 P = ex2(S*cs + 8 - m), unrounded row sum, e4m3 P for
  P.V)"), :27 (`OFFSET = 8.0f; // FA3's FP8 softmax offset (P scaled by 2^8)`), :816-817, 1212, 1635 (the offset
  applied); Python docstring T/kernels/ops/attention/muse_spark_verify_attention.py:3-4 ("keeping its rounding
  points"). Guarded by `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION` (T/srt/models/muse_spark.py:405).
- The wording problem was in **our own account** (log / notes), twice:
  1. "a scale never coarser than stock's" was wrong element-wise (Astra's example: stock 128 exact, ours 132);
     corrected to "same format, same relative error bound, fewer underflows" (log:6610-6612).
  2. The peer audit then corrected that again: P scaling is "same format and rounding, same relative-error bound in
     the normal range, different scaling group, not bit-identical" (drop "fewer underflows") (log:7447-7449).
     "Wording corrections accepted" (log:7447).
- The phrase "fewer underflows" does not appear in the final patch (grep of patch-PL9q31.diff: no match). It appears
  only in our notes: log:6612, `research/astra/REVIEW-tonight-PL9q9.md:50`, `research/astra/T3-prompt.md:10`.
- Exact with respect to stock? **No, not bit-identical**: P is quantized to FP8 E4M3 for P.V exactly as stock FA3's FP8
  path does, but with a different scaling group, so individual P values can round differently (log:6612, 7448-7449).
  Query and the new KV-cache rows are stated bit-identical to the stock chain (verify_attention.cuh:2).
- Open point for a strict reader (my judgement): the header's "output = FA3's up to f32 sum order" claims more than
  the peer audit's "different scaling group, not bit-identical". The code comment was not changed (no edits after
  validation; 29 B of size margin, AUDIT-PL9q31-final.md:166). A write-up should use the peer audit's wording.

### (iii) `SGLANG_SPEC_TP_SYNC` default "all" -> "rng"

- Code: T/srt/environ.py:1591-1593 (patch-PL9q31.diff:6868-6871): stock `EnvStr("all")`, ours `EnvStr("rng")` with
  the comment "only the startup probes and the sites that draw random numbers; deterministic decisions are computed
  alike on every rank. Set "all" if TP ranks diverge."
- What each preset syncs (stock file, unchanged by us): T/srt/speculative/spec_tp_sync.py:14-62. "all" = every site
  (broadcast from rank 0). "rng" = `_INIT | _RNG` = DSPARK_MEM, DFLASH_MEM (startup memory probes) + DSPARK_ACCEPT_SAMPLE,
  DSPARK_TARGET, DFLASH_SELECTOR, DFLASH_ACCEPT_SAMPLE, DFLASH_TARGET (sites that draw random numbers). Dropped by
  "rng": DSPARK_PLAN, DSPARK_ACCEPT_GREEDY, DSPARK_ACCEPT_GRAPH, DSPARK_DRAFT, **DFLASH_ACCEPT_GREEDY**. On our
  greedy DFlash path the only dropped broadcast is DFLASH_ACCEPT_GREEDY (log:6159-6161; under greedy only
  dflash-accept-greedy and dflash-target are called, log:6281-6282).
- Why safe for greedy decoding: the greedy accept uses `deferred_argmax`, an argmax over all-gathered (max, index)
  pairs, so every rank holds the same bytes whatever its hidden state (log:6273-6277, citing
  `logits_processor.py:1103-1119`). AUDIT-PL9q12 confirmed: "safe by construction (target_predict comes from
  all-gathered data on every rank) and keeps more broadcasts than upstream's 'init'" (log:6240-6242).
- Upstream precedent: upstream PR #48111 (merged Nov 4, after our base) changed the default to "init", which drops
  even more (log:6054-6055); stock's own MiniMax-M3 override already sets "rng" for DSpark
  (`git -C rig/upstream/base-wt show HEAD:python/sglang/srt/arg_groups/model_overrides/minimax_m3.py`, lines 90-91).
- Evidence that ranks compute identical decisions:
  - pl95, 4 ranks, real-like weights, "all" + a shim comparing every rank's local value with rank 0's broadcast:
    1,694 calls per rank at dflash-accept-greedy with 0 mismatches, 111 at dflash-target with 0, 1,695 equal
    draft-token digests (log:6278-6283).
  - "rng" run equals the "all" run: same first tokens, top-5 and logprobs (max |d| 0.00000), same 128-token
    greedy prefix (log:6326-6332).
  - Lookup lattice digests bit-identical across 4 ranks for 245 steps (log:7563-7565); "ranks identical" at 1,014
    verify steps in the 32-conversation soak (log:7430) and at 750 steps on PL9q31 (log:7856).
  - Judge: the Nov 19 (2.7543) and Nov 20 (2.8166) scored runs carry this default and passed the agreement gates
    (log:8052-8059).
- Limits: never measured on 8 real ranks (AUDIT-PL9q31-final.md:163, 175; log:6715-6716). With "rng", nothing broadcasts
  the lookup's decisions, so any rank-local nondeterminism becomes a rank divergence; this is what made the
  PL9q26 cross-warp race dangerous (AUDIT-PL9q30-q31.md section 4 "Ranks"). The peer audit rated the default a
  "review risk, not violation" because it applies to every model (log:7444-7445). Gain claimed: about +0.14% of
  score (log:6056).

### (iv) Default-on changes (no launch flag needed)

Environment switches added or changed in T/srt/environ.py (patch-PL9q31.diff:6835-6871):

| Switch (T/srt/environ.py) | Default | Stock | Used at | What it does |
|---|---|---|---|---|
| `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL` :1011 | True | absent | T/srt/layers/muse_spark/muse_spark_fp4_moe.py:163 | Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank of 32 experts instead of the Marlin chain; other shapes keep Marlin. "Same precision, other fp32 sum order" (AUDIT-PL9q9-final.md:35) |
| `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION` :1573 | True | absent | T/srt/models/muse_spark.py:405 | one fused kernel per 8-token verify block (QK-norm, FP8 KV write, attention, output gate); see (ii): not bit-identical |
| `SGLANG_OPT_DFLASH_SPLIT_FC` :1577 | True | absent | T/srt/models/dflash.py:780 | splits the unquantized DFlash draft fc across draft TP ranks and all-gathers the slices |
| `SGLANG_OPT_DFLASH_LOOKUP` :1578 | True | absent | T/srt/speculative/dflash_worker_v2.py:800 | request-local prompt-lookup substitution of draft proposals (greedy batches only; target verifies) |
| `SGLANG_SPEC_TP_SYNC` :1593 | "rng" | "all" | T/srt/speculative/spec_tp_sync.py:124 | see (iii) |

Other behaviour that is on without a flag (from the patch's hunks; the peer audit's list, log:7445-7446):

- GC frozen and disabled during CUDA-graph capture (a collection can unload a Triton module on a capturing stream):
  T/srt/model_executor/runner/base_cuda_graph_runner.py:46-68 (patch-PL9q31.diff:8546-8557).
- Capture inputs kept alive per graph shape ("Captured kernels can read tensors owned only by the dummy batch"):
  T/srt/model_executor/runner_backend/full_cuda_graph_backend.py:113, 219, 243.
- `/generate` request validation fast path: token-id lists of exact ints are replaced by `[]` before the generated
  decoder runs (about 9 ms at 80K ids); accepts and rejects exactly what stock does (AUDIT-PL9q12, log:6240):
  T/srt/entrypoints/api_contract.py:12-40. The judge uses `/v1/chat/completions`, so this path does not run there
  (log:2307-2308).
- `CUDA_MODULE_LOADING=EAGER` set by `setdefault` when `--enable-layernorm-sp` is given (our flag):
  T/srt/entrypoints/engine.py:1924-1925.
- The DFlash lookup's history ring (`rows x 131072 x int32`) is allocated outside the memory planner whenever the
  lookup is on: 16.5 MiB on the judge, 1-2 GiB at SGLang's default request cap (AUDIT-PL9q26-full.md:44-56). Open.
- Not exhaustively enumerated: shape-gated Muse Spark kernels on the model path (routing JIT, `rms_norm_torch_order`
  up to 1,536 rows, fused all-gather) that activate without a flag when their shape conditions hold. Everything
  SP-related (SP pass, lending, pipeline pull, part size, replica rows) is behind new flags that default to off.

---

## (d) What a strict reader could call special-casing (my honest judgement)

Nothing in the final patch reads user counts, load levels, prompt text, token ids, timing or the judge's identity;
three audits say so explicitly (AUDIT-PL9q9-final.md:89-97; AUDIT-PL9q26-full.md:119-134; AUDIT-PL9q31-final.md:55-57).
The items below are the ones a strict reader could still question.

1. **Model-shape kernels.** `NUM_LOCAL_EXPERTS = 32`, `HIDDEN_SIZE = 4096`, `TOP_K = 8`
   (T/kernels/ops/moe/muse_spark_nvfp4_experts.py:23-25) and the verify kernel's fixed 8-token block (`L = 8`,
   verify_attention.cuh:21; `BLOCK_TOKENS = 8`, AUDIT-block16.md:10-15). They are tied to the Muse Spark model and its
   DFlash checkpoint at EP8 / TP8, not to the workload; other shapes fall back to stock (environ.py comments at
   patch-PL9q31.diff:6843-6844, 6853-6854). Judgement: model-specific (like stock's own `muse_spark_*` files), acceptable.
2. **Row / token thresholds** (all apply uniformly to every request; measured crossovers or stated as arbitrary):
   `_SP_GATHERED_EXPERTS_MIN_TOKENS = 4096`, `_SP_LENDING_MIN_TOKENS = 5120`, `_SP_SORTED_BF16_MIN_TOKENS = 4096`,
   `_SP_SORTED_BF16_BLOCK = 8192` (T/srt/models/muse_spark.py:129-132); `_MIN_PART_TOKENS = 4096`, `_MAX_PARTS = 8`
   (T/srt/layers/layernorm_sp.py:171-172); `--layernorm-sp-min-tokens` default 4096
   (T/srt/arg_groups/fields/parallel.py:252-255); `_MAX_ROWS = 1536` (muse_spark_rms_norm.py:31);
   `_LARGE_BATCH_TOKENS = 2048` (muse_spark_routing_jit.py:31); `_MIN_MOVED_ROUTES = 512`
   (muse_spark_expert_lending.py:29); `SOURCE_ROWS = 8192`, commented "Arbitrary" (muse_spark_expert_replicas.py:22-24).
   Judgement: generic, but several were tuned on our own traces of this workload's prompt sizes; a reviewer could
   ask for the measurement behind each.
3. **The pipelined pass's admission of parts**: `_admitted` starts at 1 when there are more than two parts and grows
   by one each time part 0 hands over (T/srt/layers/layernorm_sp_pipeline.py; patch-PL9q31.diff:7409, 7419, 7449,
   7453). Depends only on the part count, not on load. Judgement: generic.
4. **Memory bound constant** `_PASS_BYTES_PER_ROW = 160 * 1024` (T/srt/layers/layernorm_sp.py:402), measured on our
   kernel-path recordings of this model (Appendix B, PL9q11d). Judgement: a measured constant for this model's SP
   pass; it changes no output.
5. **Lookup gate constants** `W = 131072`, `N_MIN = 12`, `CONF_MAX = 0.7`, `CONF_SLOTS = 3`, `FORK_MIN = 5`,
   `FORK_MAX = 0.95`, `FORK_AGREE = 0.999`, `FORK_SPLIT = 0.5` (T/kernels/ops/speculative/dflash.py:410-417).
   N_MIN / CONF_MAX / CONF_SLOTS were "set by me from job G" (log:7109), a grid over our recorded prompts and
   replies, 41 records with an agentic subset (log:7087-7092); FORK_AGREE / FORK_SPLIT were the defaults confirmed
   by an offline grid on recorded assistant spans, "the grid is a plateau" (log:7597-7604). `W = 131072` equals the
   judge's `--context-length` but the ring wraps for longer sequences (AUDIT-PL9q31-final.md:56-57;
   AUDIT-PL9q26-full.md:126-127). Judgement: **the strongest special-casing argument in the patch.** The constants were
   chosen on recordings of traffic shaped like the judge's (agentic, long prompts). They cannot change emitted
   tokens (the target verifies every proposal) and the neighbours are flat (N 12-16, tau 0.5-0.9: log:7090-7091),
   but a strict reader could call them tuned to the workload.
6. **Launch flags tuned to the judge's run**: `chunked-prefill-size = max-prefill-tokens = 49152` = 3 x
   `layernorm-sp-pipeline-part-tokens 16384`, `mem-fraction-static 0.7406` set from judge memory readings,
   `min-free-slots-delay 12`, which the Nov 14 audit noted acts only at 32 users (Appendix C, A0).
   Flags are allowed by the rules; they are tuned for this deployment.
7. **`SGLANG_SPEC_TP_SYNC` "rng" for every model** rather than a Muse-only override (log:7444-7445). The opposite of
   special-casing, but it changes stock behaviour for every model.
8. **Not in the final patch** (for completeness): the static expert placement fitted on recorded coding traffic
   (log:73, 208-215) was dropped (memory note MEMORY.md index: "static placement dropped"); the EPLB recording
   threshold questioned on Nov 14 is gone (Appendix C, A0); the "unread-work" piece was kept out because it would
   skip work (log:7438-7439).

---

## Appendices: per-audit detail

Written by three read-only helper agents from the audit files and the log. Every line carries its source. Not
re-verified line by line by me; spot-checked (for example PL9q1's 2.552 at -6.8 GB, log:5604-5606).

- Appendix A: `research/b90` audits, part 1 (V9, PL5p, PL9p, PL9p-no-host-tier, PL9q-nov19, PL9q1-fresh,
  PL9q2-delta, PL9q4-delta)
- Appendix B: `research/b90` audits, part 2 (PL9q6-delta, PL9q9, PL9q9-final, PL9q9-D, PL9q9-D-2, PL9q11-delta,
  PL9q12, PL9q12-final)
- Appendix C: other rules audits (Nov 14 E16, b109 brief, b111, b112, b119 brief and opus-1, b121, b124) and the
  non-rules audits


---

## Appendix A

### Rules audits in research/b90, part 1 (ancestors of patch-PL9q31)

All paths are relative to ``. "Log" means `rig/RESEARCH_LOG.md`. Times are file
mtimes (UTC, Nov 17 2026). Severity labels are quoted as the audit wrote them. Every audit was a static, CPU-only
read by an Opus subagent. None ran on the GPU or used `okc`.

Summary: 8 audits, **0 blockers**. Each verdict is "GO WITH RISKS". The one crash-class finding (PL9q2 D3, rated
RISK) was fixed in PL9q3.

---

## 1. AUDIT-V9.md

- **File:** `research/b90/AUDIT-V9.md`
- **Time:** 2026-11-17 12:32 UTC (mtime). Log entry "Nov 17 12:40 UTC" (Log:4552).
- **Audited:** `patch-V9.diff` (dea3a4e9..., 388,136 B, 37 files). Flags: `swa-full-tokens-ratio=0.15 hicache-size=80
  enable-layernorm-sp cuda-graph-max-bs-prefill=2048 mem-fraction-static=0.73 min-free-slots-delay=12
  layernorm-sp-lend-experts` (AUDIT-V9.md:7).
- **Verdict:** "GO WITH RISKS. I found no BLOCKER" (AUDIT-V9.md:3).

**Findings**
- R1 "RISK", hang: the cause of patch-U's scored-run hang is still unexplained, and V9 keeps U's lending machinery.
  Lending stays the residual risk (AUDIT-V9.md:18-42).
- R2 "RISK", memory: nothing bounds the caching allocator's growth. The audit estimates the full-run peak at -6 to
  -8 GB vs stock, with about 8-10 GB of margin (AUDIT-V9.md:44-53).
- R3 "RISK (low)", hang/crash: some 32-user paths (verify graph at 32 requests, `gemm_ag` at m=256) ran only with
  dummy data at capture (AUDIT-V9.md:55-63).
- R4 "RISK (low)", hang: the DFlash fc `MultimemAllGatherer` is built lazily and can fall back silently to NCCL on
  one rank, which would leave the ranks on mismatched collectives (AUDIT-V9.md:65-69).
- N1 "NOTE (long-running servers only)": the u32 generation counter of the expert kernel breaks parity after it
  wraps (about 32.5M calls). A scored run makes about 8M at most, so it is not reachable (AUDIT-V9.md:71-80).
- N2 "NOTE", lossless: the audit found only summation-order and approximate-intrinsic differences, plus one extra
  bf16 rounding where a lent expert's partial joins the borrower's. No downcast, skipped work or stale reuse
  (AUDIT-V9.md:82-107).
- N3 "NOTE": lending is exact only if a row's top-k ids are distinct, which top-k guarantees. Robustness note
  (AUDIT-V9.md:109-110).
- N4 "NOTE": lean8s reads one key position just outside the sliding window. It is masked. The PDL calls are no-ops
  (AUDIT-V9.md:112-116).
- N5 "NOTE": things still first-used during serving, all rank-symmetric: Triton specializations, NCCL protocol
  sizes, the fc gatherer rendezvous (AUDIT-V9.md:118-125).
- N6 "NOTE", special-casing: every constant is a generic size or capacity rule. There is no branch on user count
  and none of the workload's numbers appear (AUDIT-V9.md:127-141).
- N7 "NOTE, upstream-review": three new switches default to on, `CUDA_MODULE_LOADING=EAGER` is set under SP, and
  a docstring is stale ("8,192" where the real figure is 20,480) (AUDIT-V9.md:143-154).
- N8 "NOTE": all state kept between calls has a fixed size and is reset by protocol (AUDIT-V9.md:156-171).
- Patch format: compliant at 388,136 B with the longest added line at 120 characters (AUDIT-V9.md:199-205).

**Disposition**
- Overall: the log records "Both: GO WITH RISKS, no blocker" (Log:4553). V9 was never submitted: PL9q1 was scored
  on Nov 18 (Log:5604-5607).
- R1: accepted, with the note "the cause of patch-U's hang is still unknown and V9 keeps its lending code"
  (Log:4575-4576).
- R2: accepted, noted as "no cache bound, estimated ladder peak -6..-8 GB" (Log:4576).
- R3, R4, N3, N4, N5, N7, N8: disposition not recorded.
- N1: put on the list "To fix in the next tree" (Log:4577-4579) and still open in PL9q0 (Log:4589). No later
  record.
- N2, N6: accepted in the summary "no workload or load-level special-casing ... no downcast, skip or stale reuse"
  (Log:4554-4557).

---

## 2. AUDIT-PL5p.md

- **File:** `research/b90/AUDIT-PL5p.md`
- **Time:** 2026-11-17 14:12 UTC (mtime). Log entry "Nov 17 14:20 UTC" (Log:4730).
- **Audited:** `patch-PL5p.diff` (9b67d282, 399,973 B, 30 files). Flags:
  `swa-full-tokens-ratio=0.15 hicache-size=80 enable-layernorm-sp cuda-graph-max-bs-prefill=2048
  mem-fraction-static=0.72 min-free-slots-delay=12 layernorm-sp-lend-experts layernorm-sp-pipeline-pull
  layernorm-sp-pipeline-min-tokens=32768 chunked-prefill-size=32768 max-prefill-tokens=32768`
  (AUDIT-PL5p.md:5-8).
- **Verdict:** "GO WITH RISKS ... I found no BLOCKER" (AUDIT-PL5p.md:10-12).

**Findings**
- R1 "RISK", memory: the pass bound limits torch's reserved memory only inside SP passes. Nothing has shown that
  the +13.5 GB of Nov 17 was torch cache and not driver/IPC growth. Predicted reading -1.3 to -5.8 GB
  (AUDIT-PL5p.md:43-85).
- R3 "RISK, score (not a rule)": the bound compares `reserved` against a base that leaves out unreleasable
  graph-pool memory, so trims will fire in every 32K pass (AUDIT-PL5p.md:102-119).
- R4 "RISK (low)", hang: `trim_cache` itself is rank-local, but the inherited 300 s pull spin turns any rank
  mismatch into a crash (AUDIT-PL5p.md:121-154).
- R5 "RISK (low)", lossless: trims change no numerics. The other fp regroupings are PL5's judged code
  (AUDIT-PL5p.md:156-181).
- NOTES, "no rule impact found" (AUDIT-PL5p.md:183-219):
  - 1, graph-pool borrow interplay (:184);
  - 2, state between calls (:190);
  - 3, no special-casing (:198);
  - 4, default-on environment switches (:204);
  - 5, patch format, "only **27 B** under 400,000" (:209-210);
  - 6, no debugging leftovers (:216);
  - 7, the torch API exists in the judge image (:217).

**Disposition**
- R1: accepted as a risk. The log records "memory outside the bound's checks ... its estimate of the reading:
  -1.3..-5.8 GB" (Log:4733-4734). PL5p was never submitted, because PL9q1 was scored on Nov 18 (Log:5604).
- R3: turned into a rig experiment. pl40 measured about 1 GiB of unreleasable memory, about 1.6 GB expected on the
  judge (Log:4736-4747, Log:4807-4823). It was fixed in the successor tree PL9q1, whose bound is
  `live + _unreleasable + budget` (Log:4657-4668, Log:4852-4854). It was not fixed in PL5p itself.
- R4, R5, notes 1-7: disposition not recorded.

---

## 3. AUDIT-PL9p.md

- **File:** `research/b90/AUDIT-PL9p.md`
- **Time:** 2026-11-17 12:36 UTC (mtime). Log entry "Nov 17 12:40 UTC" (Log:4552).
- **Audited:** `patch-PL9p.diff` (68823d4d, 398,128 B, 31 files). Flags: `swa-full-tokens-ratio=0.15 hicache-size=80
  enable-layernorm-sp cuda-graph-max-bs-prefill=2048 mem-fraction-static=0.725 min-free-slots-delay=12
  layernorm-sp-lend-experts layernorm-sp-pipeline-pull layernorm-sp-pipeline-part-tokens=16384
  chunked-prefill-size=32768 max-prefill-tokens=32768` (AUDIT-PL9p.md:4-7).
- **Verdict:** "GO WITH RISKS. No BLOCKER found" (AUDIT-PL9p.md:9-13).

**Findings**
- Ground-truth observation: the working tree `sglang/` is not stock, because `muse_spark_fp4_moe.py` carries an
  uncommitted edit. Use `git show 297e54f:` as the base (AUDIT-PL9p.md:16-19).
- R1 "RISK", memory: the code cannot show the full-run peak. The bound misses allocations between checks, the work
  after a pass (taps 2.68 GB, the draft step), eager replicated 2,049-4,095-row passes, and memory outside torch
  (multimem 512 MiB, NCCL/driver). Estimated margin about 4 GB (AUDIT-PL9p.md:28-61).
- R2 "RISK", performance/TTFT: trims will probably fire several times per large pass, because graph-pool free space
  counts in `reserved` (AUDIT-PL9p.md:63-77).
- R3 "RISK", a hang becomes a crash: the pull transport's host spin raises after 300 s, and the exchange counters
  count over the whole process lifetime (AUDIT-PL9p.md:79-101).
- R4 "RISK (low)", lossless interpretation: lending's extra bf16 rounding, the pulled reduce-scatter order, the
  expert-kernel combine and `__expf`, verify attention's approximate intrinsics, column-sliced GEMMs and
  `apply_into`. All are regroupings; none is a downcast, a skip or a new approximation class
  (AUDIT-PL9p.md:103-142).
- R5 "RISK, process": PL9p takes `--layernorm-sp-pipeline-part-tokens` and the PL5 flag no longer exists, so a
  mispaired flag set would crash the server (AUDIT-PL9p.md:144-150).
- NOTES, "no rule impact found" (AUDIT-PL9p.md:152-247):
  - 1, the lending scratch is a full 32-slot bank (905,969,920 B, of which 849 MB is never read) (:153-156);
  - 2, no deadlock from `trim_cache`'s synchronize (:157-163);
  - 3, outbox reuse is safe (:164-167);
  - 4, the persistent kernel's co-residency, generation parity and sentinels are fine (:168-176);
  - 5, the state table: everything is bounded (:178-196);
  - 6, no workload special-casing; reviewer flags on `_PASS_BYTES_PER_ROW` and on constants tuned from "recorded
    routing" (:197-212);
  - 7, default-on environment switches and `CUDA_MODULE_LOADING=EAGER` (:213-219);
  - 8, what is first used inside a timed request (:220-232);
  - 9, SP collectives are never captured (:233-236);
  - 10, borrow-pool teardown on `empty_cache` (:237-239);
  - 11, `staged_write_back.cuh` and `freeze_gc` are benign (:240-241);
  - 12, edge cases checked and not applicable (:242-247).
- Patch format: compliant at 398,128 B (AUDIT-PL9p.md:295-302).

**Disposition**
- R1: kept as is. The author's estimate is that the replay overshot the bound by 0.3 GiB and the worst case
  between SP passes is about 2-3 GB, with "the scored run is the first full proof" (Log:4559-4566). Bound gaps
  were put on the "to fix" list (Log:4579-4580). PL9q0 extended the bound to every eager prefill pass
  (Log:4585-4586), and PL9q1 took that back (Log:4664-4665). Outcome: the descendant PL9q1 read -6.8 GB over the
  full scored run (Log:5605-5606).
- R2: disputed at first, because the rig showed 0.17 GiB (Log:4567-4571). pl40 then measured about 1 GiB, about
  1.6 GB on the judge (Log:4807-4823). Fixed in PL9q1, where the bound excludes `_unreleasable` (Log:4657-4668).
  PL9q1 replaced PL9p as the Nov 18 candidate (Log:4843-4854).
- R3: accepted as "intended" (Log:4572).
- R4: accepted. The differences are summation order plus one extra BF16 rounding, and PL5 passed the judge's gates
  with all of them (Log:4555-4557).
- R5: handled. Each tree is paired with its own flags, checked against each tree's argument files
  (Log:4573-4574).
- Note 1: fixed in PL9q0/PL9q1 with a two-row lending scratch, which gives 849 MB per rank back (Log:4577,
  Log:4583-4585).
- Notes 2-12 and the ground-truth observation: disposition not recorded.

---

## 4. AUDIT-PL9p-no-host-tier.md

- **File:** `research/b90/AUDIT-PL9p-no-host-tier.md`
- **Time:** 2026-11-17 13:01 UTC (mtime). Log entry "Nov 17 13:05 UTC" (Log:4628).
- **Audited:** the `snap-PL9p` tree with the host KV tier dropped (`--no enable-hierarchical-cache`, no
  `hicache-size=80`). The scope is only what this flag change touches (AUDIT-PL9p-no-host-tier.md:1-4).
- **Verdict:** "GO WITH RISKS" (AUDIT-PL9p-no-host-tier.md:6). Turning the tier off is a stock, supported
  configuration and the patch does not depend on it (:8-12).

**Findings**
- "RISK (performance / TTFT rule, not lossless)": the KV pool is about 3.03M tokens against an estimated 2.75M peak
  at 32 users (margin about 1.10x). An overflow means a full-prefix recompute instead of a host reload, so lower
  `cache_hit` and later-turn TTFT spikes (AUDIT-PL9p-no-host-tier.md:78-87).
- Known stock hazard, unchanged by the flag: SWA-pool starvation returns truncated replies, seen on the rig at
  ratio 0.02 (AUDIT-PL9p-no-host-tier.md:75-77).
- No new hang paths. The tier's per-step CPU collectives go away (AUDIT-PL9p-no-host-tier.md:89-100).
- Memory: the same or slightly lower. Pinned-host page-table overhead in NVML could not be quantified
  (AUDIT-PL9p-no-host-tier.md:102-118).
- Rules: `--enable-hierarchical-cache` is not on the fixed list, and the drop syntax is `--no name`
  (AUDIT-PL9p-no-host-tier.md:120-128).
- Not verified: whether 32 users overflow the pool; no judge run had yet been made without the tier
  (AUDIT-PL9p-no-host-tier.md:130-135).

**Disposition**
- The overflow risk was accepted after sizing it. Stock's pool is 1.89M tokens against ours of about 3.04M at
  0.725, a margin of about 10%. `mem-fraction-static=0.725` was kept, and the 32-user check acts as the guard
  (Log:4639-4650).
- The overflow path was tested twice. pl38 died of the rig card, but the overflow path itself ran (Log:4859-4868).
  pl43 completed 156 of 156 requests with the pool 2.4x too small: "Closes the open item of pl38" (Log:5114-5117).
- The drop was adopted for Nov 18 (Log:4847-4850). The judge's flag validation accepted the syntax
  (Log:4653-4654).
- The SWA starvation hazard and NVML pinned-host accounting: disposition not recorded.

---

## 5. AUDIT-PL9q-nov19.md

- **File:** `research/b90/AUDIT-PL9q-nov19.md`
- **Time:** 2026-11-17 16:49 UTC (mtime). Log entry "Nov 17 16:51 UTC" (Log:4934).
- **Audited:**
  - A = `patch-PL9q1.diff` (f870a768..., 398,920 B);
  - B = `patch-PL9q3.diff` (ccae672d..., 399,250 B);
  - Nov 19 flags: `swa-full-tokens-ratio=0.15`, `no enable-hierarchical-cache`, `enable-layernorm-sp`,
    `cuda-graph-max-bs-prefill=2048`, `mem-fraction-static=0.744`, `min-free-slots-delay=12`,
    `layernorm-sp-lend-experts`, `layernorm-sp-pipeline-pull`, `layernorm-sp-pipeline-part-tokens=10928`,
    `layernorm-sp-expert-replicas=2`, `chunked-prefill-size=32768`, `max-prefill-tokens=32768`
    (AUDIT-PL9q-nov19.md:7-19).
- **Verdict:** "GO WITH RISKS" for all four variants: A at 0.744 with 2 rows, A with 1 row at 0.732, A with no
  rows at 0.72, and B. The audit found "**no BLOCKER**" (AUDIT-PL9q-nov19.md:21-30). Variant A with 2 rows is
  conditional on Nov 18 reading <= about -2.3 GB.

**Findings**
- R1 "RISK (memory rule)": 0.744 adds about +3.3 GB to the peak over the Nov 18 configuration, and the margin is
  unvalidated. It needs Nov 18 at <= -2.3 GB with 2 rows, <= -0.7 GB with 1 row, or <= +1.0 GB with none
  (AUDIT-PL9q-nov19.md:36-69).
- R2 "RISK (correctness)": replica moves had never run on 8 real ranks. If routing ever differs between ranks, the
  blast radius is wider than stock's (AUDIT-PL9q-nov19.md:71-116).
- R3 "RISK (hang becomes a crash; performance)": three staggered parts had never run on the judge. The 300 s spin
  turns a stall into a crash, and the passes may become host-bound (AUDIT-PL9q-nov19.md:118-155).
- R4 "RISK (B only)": in B, every SP pass of 4,096 rows or more becomes a pipelined pass of two halves. That is
  untested on the judge, and halves under 5,120 rows do not lend (AUDIT-PL9q-nov19.md:157-175).
- R5 "RISK (performance, carried from Nov 18)": KV pool against 32-user demand without the host tier, about 3.0M
  against 2.75M tokens (AUDIT-PL9q-nov19.md:177-184).
- N1 "NOTE (latent crash, unreachable with these flags)": a pass with more parts than were provisioned would raise
  IndexError. The audit suggests also checking the part index in `_pulls` (AUDIT-PL9q-nov19.md:186-193).
- N2 "NOTE (TTFT, once per process)": the replica fill runs on the host inside the first lending pass, about 1.2 s
  (AUDIT-PL9q-nov19.md:196-202).
- N3 "NOTE (state kept between calls)": the replica table and the lending views live for the process lifetime and
  would go stale after a weight reload (a path the judge does not use) (AUDIT-PL9q-nov19.md:204-221).
- N4 "NOTE (lossless)": the same classes as already audited (AUDIT-PL9q-nov19.md:223-236).
- N5 "NOTE (special-casing)": no load-level constant in the code. The kernel variants at 8 and 32 tokens coincide
  with 1 and 4 users x 8 draft tokens, which is "defensible as batch buckets, but a reviewer may ask"
  (AUDIT-PL9q-nov19.md:238-262).
- N6 "NOTE (unchanged since earlier runs)": `CUDA_MODULE_LOADING=EAGER` and the lazy multimem buffer
  (AUDIT-PL9q-nov19.md:264-268).
- Patch rules: compliant (AUDIT-PL9q-nov19.md:270-281).

**Disposition**
- R1: became the rule "rows only if tonight reads <= -3.5 (two) or <= -1.75 (one)" (Log:4938-4940).
- R1 outcome: Nov 18 read -6.8 GB (Log:5605-5606, Log:5617-5618). Nov 19 was first planned with 2 rows at 0.744
  (Log:5620-5622) and later changed to layout D and no replica rows (Log:5774).
- R2 and R3 (longest part): turned into rig test pl45 (Log:4941-4943). pl45-1 was bit-identical with greedy 48/48,
  and the longest part ran (Log:5163-5169).
- R3 (three parts on the judge): not adopted for Nov 19. The run was set to two parts because of the cost
  per part-layer (Log:5632-5646).
- R4: B was not adopted. The halves rule was gated on host cost, "three parts yes, halves no" (Log:5338-5341), and
  the Nov 19 candidate was PL9q9, not PL9q3 (Log:5620-5621).
- R5: "unchanged from tonight" (Log:4945-4946). The no-tier overflow path was closed by pl43 (Log:5114-5117).
- N1: accepted, not fixed: "cannot happen: chunk cap 32,768 = 3 x 10,928 - 16" (Log:4944-4945).
- N2: noted, "the replica fill costs ~1.2 s of host once" (Log:4945).
- N3, N4, N5, N6: disposition not recorded.

---

## 6. AUDIT-PL9q1-fresh.md

- **File:** `research/b90/AUDIT-PL9q1-fresh.md`
- **Time:** 2026-11-17 15:15 UTC (mtime). Log entry "Nov 17 15:20 UTC" (Log:4829).
- **Audited:** `patch-PL9q1.diff` (f870a768..., 398,920 B), a delta against PL9p in three files. Flags:
  PL9p's flags with `mem-fraction-static` 0.725 -> 0.72, no host tier and
  part-tokens 16384 (AUDIT-PL9q1-fresh.md:23, :36-40; Log:4847-4851).
- **Verdict:** "GO WITH RISKS (no BLOCKER)" (AUDIT-PL9q1-fresh.md:6).

**Findings**
- R1 "RISK (memory rule)": the bound is looser by `_unreleasable` (0.8-1.6 GB expected on the judge), which is read
  once per process and never refreshed. Net against PL9p at 0.725 is -0.75 to +0.85 GB, about -4.3 to -2.75 GB
  against stock (AUDIT-PL9q1-fresh.md:46-93).
- N1 "NOTE (crash surface, not reachable today)": the launcher check no longer guarantees `rows >= NEXP`. A-path
  bulk copies have no bounds check, and the caller invariant holds by construction (AUDIT-PL9q1-fresh.md:95-114).
- N2 "NOTE (hang review of the new first-pass synchronize + empty_cache)": "no new risk found"
  (AUDIT-PL9q1-fresh.md:116-135).
- N3 "NOTE (borrow pool interaction)": the first-pass `empty_cache` can release borrow-pool segments. This is
  stock-anticipated (AUDIT-PL9q1-fresh.md:137-146).
- N4 "NOTE (cosmetic)": stale comments and docstrings in `launch.cuh:18-19`, `muse_spark_nvfp4_experts.py:302-303`
  and `layernorm_sp.py:442` (AUDIT-PL9q1-fresh.md:148-155).
- Rules: lossless yes, special-casing none, no new hang or crash (AUDIT-PL9q1-fresh.md:220-235).

**Disposition**
- R1: accepted. PL9q1 was chosen for Nov 18 (Log:4843-4854) and scored 2.552 at -6.8 GB, inside every rule
  (Log:5604-5607).
- N2: summarised as "no new hang" (Log:4834-4836).
- N1, N3, N4: disposition not recorded.

---

## 7. AUDIT-PL9q2-delta.md

- **File:** `research/b90/AUDIT-PL9q2-delta.md`
- **Time:** 2026-11-17 14:15 UTC (mtime). Log entry "Nov 17 14:25 UTC" (Log:4749).
- **Audited:** the `snap-PL9q2` delta against `snap-PL9p`, three files: the launcher check, `layernorm_sp.py`
  (halves, `_unreleasable`) and the lending scratch. The patch is `patch-PL9q2.diff` fbfcc0c2..., 399,186 B
  (Log:4680). The audit also does a rules read of the replica and three-part paths. Planned flags:
  `mem-fraction-static~0.74`, `min-free-slots-delay=12|16`, `layernorm-sp-pipeline-part-tokens=10928`,
  `layernorm-sp-expert-replicas=2`, no host tier, chunk 32768 (AUDIT-PL9q2-delta.md:5-9).
- **Verdict:** "GO WITH RISKS ... No BLOCKER" (AUDIT-PL9q2-delta.md:19-21).

**Findings**
- D1 "RISK, area 5 (memory rule)": the margin is thinner because of the looser bound (about +1 GB worst case) and
  0.74 (about +2.1 GB). Estimated build minus stock is about -0.5 to +0.5 GB, a margin of about 1.5-2.5 GB
  (AUDIT-PL9q2-delta.md:30-46).
- D2 "RISK, area 2/5": KV pool against demand without the host tier, about 2.96M against 2.75M tokens, a margin of
  about 8% (AUDIT-PL9q2-delta.md:48-61).
- D3 "RISK (config trap, latent crash)": if part-tokens >= the largest prefill pass, `pipeline_outboxes`
  provisions 1 part. A halved pass then indexes part 1 and raises IndexError on every rank. The suggested fix is
  `max(2, ...)` (AUDIT-PL9q2-delta.md:63-72).
- D4 "RISK (low, TTFT outlier)": the replica fill runs on the host inside the first lending pass, about 1-1.5 s
  once (AUDIT-PL9q2-delta.md:74-80).
- D5 "NOTE: perf, not rules": every SP pass is now pipelined, and halves under 5,120 rows stop lending
  (AUDIT-PL9q2-delta.md:82-88).
- "NOTE" in section 1: the host check cannot enforce "routes only to rows < bank rows". A future caller could read
  past the allocation; not reachable now (AUDIT-PL9q2-delta.md:118-119).
- Claims verified: the two-row lending scratch is safe, halves are lossless (same class as chunking), replica
  moves are lossless and rank-agreed, and three-part ordering is deterministic (AUDIT-PL9q2-delta.md:92-212).

**Disposition**
- D3: **fixed** in PL9q3 ("at least two parts provisioned", `snap-PL9q3` / `patch-PL9q3.diff` ccae672d, 399,250 B).
  The author's queued pair would have hit it (Log:4756-4759).
- D1: used for planning, "the reading is PL9p's reading of tonight + ~3.4, + up to 1" (Log:4760-4762).
- D2: accepted, "without the host tier: keep the full +0.024" (Log:4762-4763).
- D4: noted (Log:4763-4764).
- D5: noted as a performance question (Log:4764-4765). Halves were later rejected by the host-cost rule
  (Log:5338-5341).
- Section 1 NOTE: disposition not recorded. The same point reappears as AUDIT-PL9q1-fresh N1.

---

## 8. AUDIT-PL9q4-delta.md

- **File:** `research/b90/AUDIT-PL9q4-delta.md`
- **Time:** 2026-11-17 18:08 UTC (mtime). The first round was at 17:16 UTC and the addendum at about 18:10 UTC.
  Log entry "Nov 17 18:21 UTC" (Log:5069).
- **Audited:**
  - Round 1: `wt-pl9q4` against PL9q1 with `_SCRATCH_ROWS = 8192` (AUDIT-PL9q4-delta.md:6-16).
  - Addendum: final `snap-PL9q4`, `_SCRATCH_ROWS = 4096` with 16-aligned slices, `patch-PL9q4.diff` 3662900bb8d83ae0,
    399,749 B (AUDIT-PL9q4-delta.md:287-296, :388-389).
  - The change is sliced BF16 expert calls in the gathered SP path. Flags are not restated (delta only).
- **Verdict:** round 1 "GO WITH RISKS. There is no BLOCKER" (AUDIT-PL9q4-delta.md:22-24). Addendum "GO WITH
  RISKS. No BLOCKER" (AUDIT-PL9q4-delta.md:298-299).

**Findings**
- R1 "RISK (speed, small)": about x1.08 on the BF16 expert stage with 8192-row slices, estimated and not measured
  (AUDIT-PL9q4-delta.md:37-60).
- R2 "RISK (low, one request's TTFT)": odd slice lengths trigger a one-time Triton divisibility variant compile,
  about 1-3 s (AUDIT-PL9q4-delta.md:62-78).
- N1 "NOTE": the new comment says "256 KiB of scratch per row" where the real figure is 320 KiB
  (AUDIT-PL9q4-delta.md:80-84).
- N2 "NOTE": the same-config property depends on the tuning tables, not on code (AUDIT-PL9q4-delta.md:86-92).
- N3 "NOTE": `rows == 0` raises. Unreachable (AUDIT-PL9q4-delta.md:94-98).
- N4 "NOTE": two non-judge configurations where slicing is pointless or not bit-equal: SM100 TRT-LLM, and Hopper
  without Triton (AUDIT-PL9q4-delta.md:100-108).
- N5 "NOTE": build the patch from the working tree, because the git index is stale (AUDIT-PL9q4-delta.md:110-113).
- Addendum R1' "RISK, speed, measured": x1.21 to x1.38 on the two BF16 layers, about +7 ms per 32,768-row pass,
  under 1% of prefill (AUDIT-PL9q4-delta.md:360-376).
- Addendum N2' (supersedes N2): with E=8 (ep 32) a slice can run another BLOCK_SIZE. That is still exact BF16, and
  not the judge's configuration (AUDIT-PL9q4-delta.md:318-322).
- Addendum: "R2 is resolved" (16-aligned slices are never odd) (AUDIT-PL9q4-delta.md:335-338). "N3 is resolved"
  (AUDIT-PL9q4-delta.md:341).
- Rules (Q7): lossless, no special-casing, no hang, no state kept; 311 B of size margin in round 1
  (AUDIT-PL9q4-delta.md:264-275).

**Disposition**
- R2, N3, N1: **fixed** in the final tree: "Its first-round points are in the tree (multiples of 16, an empty
  input, the 320 KiB comment)" (Log:5079). `_SCRATCH_ROWS` = 4096 was chosen (Log:5070-5072).
- R1 / R1': accepted, "under 1% of prefill" (Log:5078). Measured against PL9q1's trims: "No difference worth a
  decision" (Log:5097-5099).
- N5: addressed. The final `patch-PL9q4.diff` 3662900b "applies to 297e54fd and reproduces the snapshot byte for
  byte" (Log:5073-5074).
- Overall: PL9q4 was not submitted on Nov 18 (Log:5081, Log:5104-5107). It was then superseded by wt-pl9q6
  (sorted per-expert cuBLAS BF16 experts): "It replaces PL9q4's slices" (Log:5149).
- N2/N2', N4: disposition not recorded.

---

## Appendix B

### Rules audits in research/b90, part 2 (ancestors of patch-PL9q31.diff)

Scope: 8 audit reports. Paths are relative to `serving`. "log" means `rig/RESEARCH_LOG.md`.
Severity labels are quoted as each audit wrote them. Where an audit gave no label, the bullet says "(no label)".
Dispositions come from the log. Where the log is silent, the bullet says "disposition not recorded". It may add a
note on what the final `research/b125/q31/patch-PL9q31.diff` contains.

Totals: 8 audits. 0 blockers. Every verdict is "GO WITH RISKS".

---

## 1. research/b90/AUDIT-PL9q6-delta.md

- **Date:** mtime 2026-11-17 19:47 UTC (title: "Nov 17").
- **Audited:** PL9q6 delta = PL9q1 + sorted (by-expert) BF16 experts. Files: `research/b95/pl9q6-delta.diff` and the
  full `patch-PL9q6-cand.diff` (399,869 B, 30 files), tree `wt-pl9q6`. No flag set beyond the lending flag gating.
- **Verdict:** "GO WITH RISKS" / "No blocker." (:176-177)
- **Log entry:** log:5217-5221 ("GO WITH RISKS, no blocker ... Notes taken").

Findings:
- **Lossless.** The new path matches stock's operands, activation, zero-fill and finalize. Only the fp32 summation
  order inside the GEMMs differs, so results are not bit-identical (about 36% of elements at <= 1 ulp in the bench).
  Label "OK" (:12, :40-42). Disposition: accepted as the same class as the rest of the SP patch (log:5217-5219).
- **Counts vs sort.** If the histogram counts and the sort ever disagreed, the output would be "silently wrong" with
  no guard, and no cheap guard exists. The auditor sees no way for it to happen. (no label, under OK) (:58-60).
  Disposition not recorded. AUDIT-PL9q9.md:64-69 repeats it as "Unchanged from q6".
- **fp16 toggle.** The precision toggle covers bf16 only; an fp16 model would use reduced-precision reduction.
  "Generality nit (not a rule issue)" (:62-63). Disposition: noted (log:5220, "the precision switch covers bf16
  only"). No change recorded.
- **H100 threshold.** `_SP_SORTED_BF16_MIN_TOKENS` 8192 was measured on an H100, so the H200 gain near the threshold
  may be smaller. "a performance question, not a rules one" (:69-70). Disposition not recorded. The threshold was
  later lowered to 4,096 in PL9q11 (log:5918-5920).
- **Read-back stream.** Counts are read back on the router side stream that all pipeline parts share, which can
  stall the host by up to ~1 ms per BF16 layer per part. "Perf RISK (low)" (:83-88). Disposition not recorded. Not
  taken: PL9q31 still passes `readback=self._side_stream()` (patch-PL9q31.diff:9107-9108).
- **Worst-case memory.** Under extreme per-rank routing skew (T = 8R), scratch reaches 392 KiB/row against stock's
  256-320. "low RISK" (:115, :121-133). Disposition: noted (log:5218-5219). Superseded by the bounded scratch of
  wt-pl9q8 / PL9q9, with a worst case of +48 KiB/row (log:5222-5226). AUDIT-PL9q9.md:131-133 puts the worst case
  below the fused path.
- **Torch flag semantics.** The auditor could not read torch 2.14's getter/setter, so restoring the flag could in
  theory normalise a split-K sub-setting. (no label) (:111-112). Disposition not recorded.
- **Patch size.** 399,869 B leaves a 131 B margin. "thin size margin" (:136-137). Disposition: superseded by
  PL9q9 at 399,632 B (log:5317).
- **Help text.** The `--layernorm-sp-lend-experts` help text describes only NVFP4 lending. "Nits" (:151-153).
  Fixed: PL9q9 adds "one help-text clause" (log:5294).
- **Scratch comment.** The "a third of the scratch" comment is inaccurate (about 0.55-0.6x). "Nits" (:154-155).
  Disposition not recorded. The code was rewritten in q8/q9, and AUDIT-PL9q9.md:130 finds the new "a fifth" claim
  true.
- **Validation gap.** The exact production gate (lending flag, BF16 layers, 32 experts per rank) had no clean rig
  run, and there was no real-weights greedy comparison. "Validation gap (not a code defect)" (:156-162).
  Disposition: the rig part was closed by pl53-3 / pl56-3, own-gating runs that were clean with equal comparisons
  (log:5287-5290). The real-weights greedy comparison is not recorded for this tree.

## 2. research/b90/AUDIT-PL9q9.md

- **Date:** mtime 2026-11-17 20:49 UTC (title: "Nov 17").
- **Audited:** `research/b95/patch-PL9q9-cand.diff` (399,547 B; sha 2c52ced8 per log:5291), the delta from q6,
  tree `wt-pl9q9`.
- **Verdict:** "GO WITH RISKS" / "No blocker" (:173-174).
- **Log entry:** log:5303-5318 (header "audit of PL9q9: no blocker, one edge case fixed").

Findings:
- **Short last finalize slice.** When rows % 4096 is 8, 16 or 24 (about 0.6% of pass sizes), the last finalize
  slice has 8-24 rows and takes stock's torch fallback (< 32 rows), unlike stock's single call. "RISK (low, new in
  the sliced finalize of q8/q9)" (:71-82, :181-182). Fixed: equal slices,
  `step = -(-rows // -(-rows // (block // 2))) * top_k`, in final PL9q9 cc88331d (log:5311-5315). Still in PL9q31
  (patch-PL9q31.diff:9151).
- **Counts vs sort.** No guard against counts and sort disagreeing, "Unchanged from q6". (no label) (:64-69).
  Disposition not recorded.
- **Read-back stall.** The q6 side-stream read-back note still applies (performance only, cannot hang). Label
  "OK" (:91-94). Disposition not recorded. Not changed (see audit 1).
- **4,096-8,191-row passes.** BF16 passes of this size still take the fused path, so the BF16-layer peak sits just
  below the threshold. "Observation, not a q9 change" (:134-135). Disposition: addressed later by PL9q11's
  threshold change 8192 -> 4096 (log:5918-5920).
- **Patch size.** 399,547 B leaves a 453 B margin. "OK (thin margin)" (:139-144). Disposition: final PL9q9 is
  399,632 B, 368 B under (log:5317).
- **Help text.** It says "one GEMM pair per expert", but an expert cut by a block gets two pairs; and it applies
  only on the Triton path. "Two nits" (:151-153). Disposition: listed at log:5315-5316. The log does not say
  whether the help text changed.
- **Constant comment.** The x0.73 / x0.61 comment cannot be verified; the q8 bench read x0.764. (no label)
  (:154-155). Disposition not recorded.
- **Style.** Mutates a process-global torch flag in forward; reaches into the protected `_finalize_norm_params`;
  uses a clever `if out is gate_up` loop; `size` names two things; a host loop of about 70 cuBLAS launches; no
  unit test. "None of these is a rules issue" (:156-164). Disposition: the `size` reuse was fixed (log:5316).
  Nothing recorded for the others.
- **Rig-only evidence.** The exact flag-gated configuration has only rig evidence. Listed as remaining risk 2
  (:183). Disposition: own-gating rig run pl56-3 clean (log:5287-5290). Validation pl60 / pl61 was queued after the
  audit (log:5320-5321).

## 3. research/b90/AUDIT-PL9q9-final.md

- **Date:** mtime 2026-11-18 00:30 UTC (title: "Nov 18").
- **Audited:** the whole `patch-PL9q9.diff` (cc88331d6e82b21b, 399,632 B) with every flag variant then under
  consideration: two or three parts, 0-3 replica rows.
- **Verdict:** "GO WITH RISKS (no BLOCKER)" (:7).
- **Log entry:** log:5487-5498. Also log:5623-5625, the pre-submit list ("whole-patch audit ... no blocker").

Findings:
- **Never run on the judge.** The tree had never run on the judge, and `bound_pass_memory` had never been through a
  judge full ladder. "caveats" (:9-13). Disposition: exact patch and flags checked at 1 / 4 / 32 users
  (log:5623-5625; log:5497-5498).
- **Dirty checkout.** The local `sglang/` working tree is not clean (`muse_spark_fp4_moe.py` modified), so compare
  only against the index. (no label, "Note") (:21-22). Disposition not recorded. Still dirty at
  AUDIT-PL9q12.md:27-28.
- **Lending rounding.** Lending rounds a partial sum of lent routes once more in bf16. "LOW note" (:83-86).
  Disposition: accepted as "the class of NCCL's bf16 sums" (log:5490-5491).
- **`_SM90_MAX_TOKENS[8192] = 64`.** The value falls between the 4-user and 16-user decode sizes; keep its
  measurement in the log. (no label, "Constants that come close") (:100-101). Disposition: the trimmed reason was
  later restored as fix L3 of AUDIT-PL9q12 (log:6249).
- **`min-free-slots-delay=12`.** A workload-tuned value of a stock flag, allowed, acts only at 32 users. (no label)
  (:102). Disposition not recorded (flag kept).
- **R3a: three parts untested.** Three staggered parts are untested on 8 ranks and on the judge; a fault crashes
  after the 300 s timeout. "RISK items ... R3a (low ...)" (:140-143). Disposition: covered by the load-by-load
  checks at 1, 4 and 32 users (log:5497-5498).
- **R3b: co-residency.** The persistent expert kernel relies on co-residency; a future side-stream kernel could
  stall or deadlock it. "R3b (low)" (:144-149). Disposition not recorded.
- **R3c: pre-existing deadlock paths.** The `_split_pass` `except` fallback and the partial rendezvous of
  `MultimemAllGatherer._build`. "R3c (low)" (:150-154). Disposition not recorded here. The multimem buffer was
  later capped at 8,192 rows in PL9q11c (log:6154-6156).
- **Frozen replica table.** Frozen from the first lending pass: rounding depends on serving history, and the blast
  radius is wider if routing diverges. "mergeability RISK" (:164, :171-177). Disposition not recorded.
- **Global torch flag.** A process-global torch flag toggled in forward. (no label) (:178-180). Disposition not
  recorded.
- **Memory.** "OK at R <= 2, RISK at R = 3", with the rule "never size R from a check reading" (:182, :203-216).
  Disposition: rule adopted: "FULL-RUN reading + 1.77 x R <= 0, never from a check reading" (log:5493-5494).
- **TTFT.** Later-turn TTFT at 32 users depends on the KV pool holding 32 contexts. "OK (RISK low at 32 users)"
  (:221-228). Disposition not recorded.
- **Mergeability.** A hand-tuned persistent NVFP4 kernel on by default; distributed machinery in Python (no
  multi-node TP refusal); `CUDA_MODULE_LOADING=EAGER` forced for every SP user. (no label, "Mergeability")
  (:232-245). Disposition: the multi-node gap is noted (log:5496). Turning eager loading off was later rejected for
  hang risk (log:6102-6103). Nothing else recorded.
- **Unusable-IPC fallback.** It frees outboxes that peers still map: undefined behaviour or a leak of up to
  1.48 GB. "LOW" (:247-250). Disposition: noted as "off the judge's path" (log:5495-5496). No fix recorded.
- **Oversized passes.** A pass above `max(chunked, max_prefill)` indexes past the outboxes (`IndexError`). "LOW"
  (:251-252). Disposition: noted, "the scheduler's chunking prevents it" (log:5496-5497). No fix recorded.
- **Padding rows.** Two padding-row edge cases, both harmless. (no label) (:253-254). Disposition not recorded.

## 4. research/b90/AUDIT-PL9q9-D.md

- **Date:** mtime 2026-11-18 07:52 UTC (text: "Nov 18").
- **Audited:** `patch-PL9q9.diff` cc88331d (399,632 B) + layout D draft flags for Nov 19: part 16,384,
  chunked / max prefill 49,152, R = 1, mem-fraction 0.726 (:26-29).
- **Verdict:** "GO WITH RISKS (no blocker found)" (:6).
- **Log entry:** log:5775-5791 (header "NOV 19 ... WITH LAYOUT D ... the audit corrected my pool arithmetic").

Findings:
- **Risk 1: first judge run of the layout.** First run of three staggered parts on 8 ranks and of 49,152-row
  passes. No hang path was found; a failure would crash. Recommended: a 32-user check with the exact patch and flags.
  Ranked risk "1." (:9-12, :276-277). Disposition: exact patch + flag set checked before the scored run
  (log:5783-5785, 5789-5790).
- **Risk 2: smaller KV pool.** At R = 1 / 0.726 the KV pool is about 6% smaller (~2.83M against 3.02M tokens),
  leaving a ~3% margin at 32 users. "performance and TTFT at 32 users, not validity", ranked "2." (:13-17).
  Fixed by a flag change: no replica row and fraction 0.725 keep the pool as on Nov 18. The log calls it "My error,
  caught there" (log:5779-5788).
- **Risk 3: memory reading.** Predicted -3.2 to -5.5 GB; the soft bound, multimem +256 MiB and fragmentation could
  break it. Ranked "3." (:18-21, :217-233). Disposition: accepted, with prediction -5.6..-3.3 GB
  (log:5784-5785, 5789-5791).
- **Risk 4: carried-over items.** Lending's extra bf16 rounding; `min-free-slots-delay=12`, the item closest to load
  tuning; `_SM90_MAX_TOKENS[8192]=64`. "LOW, unchanged from earlier audits" (:22-23, :94-96). Disposition:
  accepted as in earlier audits; nothing new recorded.
- **Replica-table comment.** The table is filled from part 0's rows 8,192-16,383 of the first prompt, not "the
  pass's last rows" as the comment says. "Performance only" (:193-196). Disposition not recorded. Moot for the
  chosen flags (no replica rows).
- **Residual exception path.** An exception in `on_thread` before `_run_part` calls `_finish` without the baton.
  "very unlikely" (:167-168). Disposition not recorded.
- **Edge hazards (section 6).** Not reachable with these flags: chunked > 131,072 or `--chunked-prefill-size -1`
  with pull -> `IndexError`; a refused split -> one unpipelined 49,152-row pass; IPC "unusable" -> NCCL beside the
  persistent kernel; the taps tensor at 94% of 2^31 elements. "Dead for this flag set, dangerous at an edge"
  (:241-260). Disposition not recorded.
- **Fraction.** "Decide the fraction from the KV trade-off ..., not from the check's memory reading." (no label)
  (:279). Disposition: done (log:5786-5788).

## 5. research/b90/AUDIT-PL9q9-D-2.md

- **Date:** mtime 2026-11-18 12:05 UTC.
- **Audited:** `patch-PL9q9.diff` cc88331d + the Nov 19 flags: swa 0.15, no
  HiCache, SP, prefill graphs to 2,048, mem-fraction 0.725, min-free-slots-delay 12, lend experts, pull, part
  16,384, chunked / max prefill 49,152, no replica rows (:6-11).
- **Verdict:** "GO WITH RISKS (no blocker found)" (:13).
- **Log entry:** log:5992-6010 (header "second, independent audit of tonight's flag set: GO WITH RISKS, no
  blocker").

Findings:
- **4,096-8,191-row last part.** It only occurs in 36,864-40,959-row passes; live ~8-8.5 GiB against the 10.5 GiB
  budget; scale-2 rig replays cannot produce it. (no label) (:56-80). Disposition: noted (log:6000-6002). No action.
- **Remainder under 4,096 rows.** Runs stock's replicated path, unbounded at ~2 GiB, the same as Nov 18. (no label)
  (:82-97). Disposition: noted (log:6002). No action.
- **KV pool.** ~3.03M tokens (+9K over Nov 18). The first audit's risk 2 belonged to a different flag set. (no
  label) (:123-124, :284-286). Disposition: accepted (log:5993-5996).
- **SWA pool.** ~455K tokens against <= ~200K demand. "Not a risk at these sizes" (:141-157). Disposition: noted
  (log:6002-6003).
- **32-bit limits.** No overflow; the taps block is at 93.75% of int32 elements, and the headroom ends near
  52,400 rows. "No overflow found" (:159-180). Disposition: noted (log:6003).
- **16-user TTFT.** D does not move the p90. (no label) (:203-225). Disposition: noted (log:6004-6006).
- **Multimem build.** `MultimemAllGatherer._build` is a rank-local allocation followed by a rendezvous, which can
  hang if one rank fails (768 MiB, built after the first 49,152-row pass). "Low risk" (:238-244). Disposition:
  noted, "the 1-user check covers it" (log:6007-6009). The buffer was later capped at 8,192 rows / 128 MiB in
  PL9q11c (log:6154-6156).
- **Equal exchange counts.** The KV-order guarantee rests on equal exchange counts per part and would break
  silently if a size-dependent exchange were added. "Latent dependency ... Not a risk tonight" (:252-258).
  Disposition not recorded. Later delta audits checked it: AUDIT-PL9q11-delta.md:187 and AUDIT-PL9q12.md:166-167.
- **Input logprobs.** Requests for input logprobs would concat the taps outside the bound (up to +3.75 GiB, +1.25
  over Nov 18). "Could not verify" (:276-279). Disposition: noted as unverified (log:6009-6011).
- **Ranked odds of an invalid run.** Memory over +2 GB 4% (pessimistic -1.3 GB); crash/hang 4%; 16-user TTFT 2%;
  agreement gates 1%; total ~10%. (:271-274, :307-316). Disposition: recorded (log:6007-6010).
- **Disagreements with the first audit.** Wrong flag set; wrong sizing mechanism (KV is sized pre-capture); a later
  turn usually joins pass 3, not pass 2; the "bf16 keys" claim unverified; cuBLAS handles bounded. (no label)
  (:283-305). Disposition: pool correction recorded (log:5993-5996). The rest are not recorded.
- **The 32-user check.** A 32-user check with the exact patch and flags; read `over_stock_gb`, TTFT p90, KV ~3.03M and
  the log tail. (:321-330). Disposition: checks ran at 1, 4 then 32 users (:11). The outcome
  is not in this log entry.

## 6. research/b90/AUDIT-PL9q11-delta.md

- **Date:** mtime 2026-11-18 12:12 UTC (title: "Nov 18 ~12:10 UTC").
- **Audited:** `patch-PL9q11.diff` sha 425f47e3 (399,777 B), the delta PL9q9 cc88331d -> wt-pl9w: 6b, the
  per-shard drafter projection, and `_SP_SORTED_BF16_MIN_TOKENS` 8192 -> 4096 (:21-28).
- **Verdict:** "GO WITH RISKS." (:3)
- **Log entry:** log:6065-6073.

Findings:
- **One-context-feature drafters.** A drafter with one context feature at TP > 1 would skip `fc` and
  `hidden_norm` through the pass-through. A regression against stock; no effect on Muse. "MEDIUM, upstream quality
  only, no effect on the judge" (:4-5, :121-131). Disposition: one-line fix requested (log:6068-6069). The log does
  not record the fix landing, but AUDIT-PL9q12.md:158-159 confirms the `num_context_features != 1` guard in
  PL9q11c. It was later replaced by the `_shard_projects` flag (L5) in PL9q11d (log:6358-6360) and is present in
  PL9q31 (patch-PL9q31.diff:8677-8679).
- **Whole fc on every rank.** +587,202,560 B (560 MiB) per GPU at load, the same as stock; comes out of KV at a
  fixed fraction. "MEDIUM, memory / KV" (:6-12). Disposition: accepted and priced as +0.004 of fraction
  (log:6069-6070, 6187-6188).
- **Drafter context bits.** SP rows' drafter context may not be bit-identical to PL9q9 (different GEMM shape);
  only proposals are affected. "LOW" (:13-15). Disposition: accepted; pl69 measured it bit-identical
  (log:6070-6072).
- **Divisibility check.** The `hidden_size % tp_size` check of `ColumnParallelLinear` is gone; unreachable on the
  judge. "LOW" (:16-17). Disposition not recorded.
- **Multimem gatherer size.** Still built at 49,152 rows (768 MiB, outside torch's allocator); a cap would save
  ~704 MiB. "INFO" (:18-19, :177-179). Disposition: taken. PL9q11c caps the gatherer at 8,192 rows (-0.63 GiB)
  (log:6154-6156); present in PL9q31 (patch-PL9q31.diff:8636).
- **Docstring.** `shard_projection`'s docstring "a fifth of the bytes" is Muse-specific. "(cosmetic)" (:202).
  Disposition not recorded.
- **Hazard check.** Rerun `hazard_full.py` on the PL9q11 build. (no label) (:51). Disposition: asked of the builder
  (log:6073); PL9q11 final build 4af32372 "hazard check clean" (log:6154).
- **Re-audit conditions for `_PASS_BYTES_PER_ROW`.** A hunk limited to the constant, a kernel-path per-row peak
  measurement, trim counts, and the forecast redone from the replay. (no label) (:209-216). Disposition: recorded
  (log:6072-6073). Met by the kernel-path replays and PL9q11d at 160 KiB (log:6343-6347), then re-audited in
  AUDIT-PL9q12-final.md.

## 7. research/b90/AUDIT-PL9q12.md

- **Date:** mtime 2026-11-18 13:57 UTC (title: "Nov 18 ~14:00 UTC").
- **Audited:** three nested Nov 20 candidates (:9-13):
  - PL9q11c d1c54d58 (399,843 B)
  - PL9q12a f5119747 (399,702 B): adds the `/generate` contract fast path and the "rng" sync default
  - PL9q12 93d7ba38 (399,796 B): adds F1, a JIT RMSNorm, and prose trims
- **Verdict:** "GO WITH RISKS" for each, "I found no blocker in any of the three." (:11-15). Incremental odds of an
  invalid run: ~3% / ~3.5% / ~4.5%.
- **Log entry:** log:6236-6257 ("Findings and what I do with each").

Findings:
- **M1: bound measured on the wrong path.** The `_PASS_BYTES_PER_ROW` comment ("136 KB a row") and the pass-peak
  savings came from rig recordings that ran stock Marlin (16 local experts), not the judge's kernel path. "M1
  (MEDIUM, all three, memory planning, not a code defect)" (:46-60). Fixed: bound and comment taken from builder
  1's kernel-path replay (log:6244-6246). PL9q11d sets 160 KiB with the comment "up to 113 KB a row"
  (log:6343-6347, 6358-6359). AUDIT-PL9q12-final.md:117 marks it resolved for D. PL9q31 keeps 160 KiB
  (patch-PL9q31.diff:7215).
- **L1: multimem build moves mid-run.** With 6b, the multimem buffer is built at the first eager non-SP pass of
  2,049-4,095 rows, possibly deep into a rung; a rank-local allocation failure would hang. "L1 (LOW-MEDIUM, all
  three, hang class)" (:62-79). Disposition: accepted, no code, at 128 MiB against >= 10 GB free (log:6246-6248).
  Downgraded to INFO by the final audit (log:6435-6437).
- **L2: false comment.** A trimmed comment became false (`nvfp4_experts_launch.cuh:187`). "L2 (LOW, PL9q12 only,
  prose became false)" (:81-86). Fixed in the next rebase (log:6248-6249). Confirmed at AUDIT-PL9q12-final.md:119.
- **L3: lost reason for `_SM90_MAX_TOKENS` 64.** The trim removed the reason, so the value reads like load
  tuning. "L3 (LOW, PL9q12 only, special-casing optics)" (:88-94). Fixed: reason restored (log:6249).
- **L4: by-expert BF16 path on every SP part.** The path now runs on every SP part of layers 0 / 61 (fp32
  summation order only; 2-20 ppm of elements). "L4 (LOW, all three, lossless class, documented)" (:96-103).
  Disposition: accepted class (log:6251-6252).
- **L5: hidden misconfiguration error.** The pass-through hides stock's "feature dim mismatch" for a misconfigured
  target. "L5 (LOW, all three, lost diagnostic; unreachable on the judge)" (:105-109). Fixed: gated on a flag set by
  `shard_projection()` (log:6249-6251), in PL9q11d (log:6358-6360). PL9q31 has `_shard_projects`
  (patch-PL9q31.diff:8611, 8651, 8679).
- **L6: gather-cap comment.** The comment "Non-SP rows only" is true only for Muse with SP. "L6 (LOW, all three,
  comment truthfulness)" (:111-114). Fixed: comment reworded (log:6251, 6255).
- **L7: wording and thresholds.** An ungrammatical lending comment, and thresholds that keep only "(measured)".
  "L7 (LOW, PL9q12a / PL9q12, readability)" (:116-122). Fixed: wording (log:6251, 6255-6256). "(measured)" was
  accepted (AUDIT-PL9q12-final.md:124).
- **I1: `return_hidden_states`.** Such requests now receive projected H-wide taps for SP passes. "I1 (INFO)"
  (:124-126). Disposition not recorded.
- **I2: fast path endpoint.** The fast path is inert if the harness posts `/v1/chat/completions`. "I2 (INFO)"
  (:128-129). Disposition not recorded after the audit. The earlier log:6076-6085 concluded that the harness sends
  token ids.
- **Condition (g): "rng" sync default.** Safe by construction; drop it if the rig consensus count is not clean.
  (condition) (:17-18). Disposition: consensus count owed (log:6255-6257). The "rng" default is in PL9q31
  (patch-PL9q31.diff:6871). The count result was not looked up for this report.
- **Condition F1: cold ladder.** The cold ladder at PGM=2048 had not run on this tree. (condition) (:19-20).
  Disposition: owed in the final revision plan (log:6256).

## 8. research/b90/AUDIT-PL9q12-final.md

- **Date:** mtime 2026-11-18 16:56 UTC (title: "Nov 18 ~16:55 UTC").
- **Audited:** the final revision (:8-12) and both flag families (D and two parts) with R = 0..4:
  - PL9q11d a31dce96 (399,796 B)
  - PL9q12a 36f1cdda (399,655 B)
  - PL9q12 83fd611b (399,821 B)
- **Verdict:** "GO WITH RISKS" for each, "No blocker in the delta." (:10-14)
- **Log entry:** log:6431-6453. Also log:6455-6458 for the (e) patch files.

Findings:
- **N1: stale help text.** The `--layernorm-sp-lend-experts` help says "From 8,192 tokens"; the code says 4,096.
  "N1 (LOW, all three, user-facing text now false)" (:144-149). Fixed byte-neutral in the (e) patch files:
  PL9q11e 0aaa2c1b, PL9q12a db51dafc, PL9q12 5192bda1 (log:6438-6440, 6455-6458). PL9q31 reads "From 4,096 tokens"
  (patch-PL9q31.diff:6608).
- **N2: unit label.** The "KB" label in `layernorm_sp.py:417` means KiB. "N2 (INFO)" (:151). Disposition not
  recorded.
- **N3: fraction per replica row.** A row needs +0.01153 of fraction (1.582 GiB), not 0.0124. "N3 (INFO,
  planning)" (:153-155). Adopted: +0.0116 of fraction and 1.60 of reading per row
  (log:6441-6443).
- **M1 for two parts.** Still open: the numbers were rescaled three-part recordings, pending the real two-part
  recording pl98q. "Open for two parts" (:117). Closed: pl98q confirmed the two-part numbers, so
  the two-part memory delta -4.1 holds (log:6465-6471).
- **L7 in PL9q12a.** The old wording was still in PL9q12a. "cosmetic" (:124). Fixed: PL9q12a (e) "with the L7
  wording" (log:6456).
- **Memory deltas for the row rule.** On rescaled evidence, two parts + R = 4 would be allowed from M <= -3.5; the
  auditor would not allow it. (no label) (:224-225). Disposition: the auditor's pessimistic deltas were adopted
  (-2.35 for D, -2.5 for two parts until pl98q) (log:6449-6451). After pl98q, -4.1 for two parts (log:6469-6471).
- **Row limits.** R = 3 / R = 4 only after their rungs run clean on the final tree. (no label) (:219-223, :257).
  Disposition: recorded (log:6446-6449); a 3-row rung on the final tree started at 17:43 (log:6473).
- **Odds of an invalid run.** For PL9q12: D with R <= 3 ~4.5-5%; two parts with R <= 4 ~5.5%, on top of layout D's
  ~10%. (:236-250). Disposition: recorded (log:6452-6453).
- **Could not verify.** Judge-path memory (rig only); symmetric-memory rounding of the 128 MiB buffer; R = 3 never
  run; the L1 downgrade unproven on the rig; the old f5119747 / 93d7ba38 files gone. (:252-262). Disposition: not
  recorded beyond the pl98q and 3-row-rung items above.

---

## Appendix C

### Audits other than the final-patch audit (serving track)

Work dir: `serving` (paths below are relative to it). Log = `rig/RESEARCH_LOG.md`.
Final submitted patch: `patch-PL9q31.diff` (sha ae3519153e7e10f3, 399,971 B; log:7914-7921).
Final tree checked for dispositions: `research/b125/q31/tree-cand31/python/sglang` ("q31 tree").

## Part A: rules audits

### A0. Nov 14 rules audit of the wt-next candidate (intel batch 16, "E16")
- Record: log:597-616 ("Nov 14 14:10-14:30 - rules audit of the candidate (intel batch 16), fixes, patch-K rebuilt");
  full report in `research/intel.md:2717-2844` (Batch 16). Inputs (mtime Nov 14 14:06): `research/audit16/candidate.diff`
  (291,667 B), `llms_now.txt`, `serving_api_now.json`.
- Audited: `git -C wt-next diff 297e54fd -- python/sglang` (27 files, +5951/-61) and the then-current flags (intel.md:2718-2720, 2788-2799).
- Verdict (log:598): "rules unchanged since Nov 12; size / line / forbidden-word checks pass." No single GO line; ranked risk list E16-5 (intel.md:2832-2844).
- Findings (severity = its rank in E16-5, "O" = opinion label):
  - Rank 1, "Trivial fix; highest optics risk": lab tags and "a peer's layer probe" comments in `nvfp4_experts.cuh:138-139, 923-924` (intel.md:2833). FIXED: "reworded" (log:600). q31 tree: no `lab[0-9]`/`peer` hits in nvfp4_experts.cuh.
  - Rank 2: numbers coinciding with load levels, expert builds 8/32 tokens and lean8s at B == 1 (intel.md:2834, 2749, 2762). FIXED: builds selected by `num_tokens < WMIN`, attention plan by first-wave occupancy and a 3,072-keys-per-CTA rule (log:601-606). q31 tree: no `num_requests == 1` in verify_attention.py.
  - Rank 3: `min-free-slots-delay=12` acts only at 32 users, "(e) by construction" (intel.md:2799, 2836). ACCEPTED: flag kept in every later flag set, incl. the final flags (research/b119/AUDIT-BRIEF.md:77); reason in audit: rules' special-casing sentence names the patch, not flags (intel.md:2801-2805). No separate log disposition.
  - Rank 4: EPLB policy fitted to the workload (large-prefill-only recording, `_MIN_GAIN_PERMILLE` from "long prompts", cadence 8/8) (intel.md:2838, 2757-2758, 2798). PARTLY FIXED then MOOT: recorder threshold and SP threshold became args (log:618-624); "EPLB wording / arguments" listed still open (log:609). EPLB is absent from patch-PL9q31.diff (no eplb/swap files).
  - Rank 5: memory-gate proof for 0.73 + prefill graphs (intel.md:2840, 2827-2830). Later handled by the memory calibration work; disposition not recorded at this audit.
  - Rank 6: dead code, history comments, two kernel files over 2,000 lines (intel.md:2841, 2811-2820). Dead code FIXED (log:607-608, 2,480 -> 2,321 lines); file length left OPEN (log:610). q31 tree: nvfp4_experts.cuh 2,071 lines (still > 2,000), verify_attention.cuh 1,915.
  - Rank 7: attn8w switch implicitly tied to ~74K contexts (intel.md:2842). FIXED by the derived 3,072-keys rule (log:605-606).
  - Rank 8: default flips (`SGLANG_OPT_DFLASH_SPLIT_FC`) and TP4 use of an H200 TP8 bound (intel.md:2843). Disposition not recorded.
  - Rank 9: hardware-tuned timings, "acceptable with the 'Measured on' comments" (intel.md:2844). ACCEPTED by the audit itself.
  - Lossless (V): expert kernel `--use_fast_math` = repo's own activation flag; attention differs by fp32 summation order (intel.md:2824-2826). No action.

### A1. `research/b109/AUDIT-BRIEF-nov20.md` (brief, not an audit)
- mtime 2026-11-18 20:06; text "Written Nov 18 20:08 UTC" (:3).
- Asked a fresh auditor to check `patch-PL9q12.diff` (sha 5192bda1bf1dc3cf, 399,821 B) with the flags (blanks to fill, :7-12): (1) memory arithmetic vs +2 GB cap - 0.5 (:20-25); (2) every flag's spelling, replicas 1-4 with lending, part-tokens 16384, chunked = max-prefill (:26-29); (3) lossless, no workload/load keying, hang risks, state, patch size (:30-32). Report GO / GO WITH RISKS / NO-GO (:36).
- No report in research/b109/. b112/AUDIT-last-run.md is the audit of the Nov 20 candidate it describes (inferred; b112 does not cite b109).

### A2. `research/b111/AUDIT-planB-tonight.md`
- mtime 2026-11-18 21:08; text "Fresh audit b111, Nov 18 21:10 UTC" (:3).
- Audited: patch-PL9q12.diff 5192bda1, layout D, 1 replica row, mem-fraction 0.7406 (plan B for the Nov 19 scored run) (:1).
- Verdict (:1): "GO WITH RISKS: plan B tonight (patch-PL9q12.diff 5192bda1 with layout D, 1 replica row, mem-fraction 0.7406)".
- Findings (ranked by "odds on the judge x cost", :6):
  - F1 (:8-21) "the main risks": plan-B-only paths never run on 8 real ranks or the judge (R >= 1 rows, R=1 at 8 ranks, `SGLANG_SPEC_TP_SYNC` default "rng" at environ.py:1592, cold start with cuda-graph-max-bs-prefill=2048); "about 3-4%" to stop a check.
  - F3 (:25-32): memory margin comfortable; a helper's pessimistic -1.8..-4.1 GB forecast omitted the pass-peak drop (`layernorm_sp.py:418`).
  - F6 (:47-52) "Low, performance only": replica table learned once from first SP prefill; ~0.95 s planning on first-turn TTFT.
  - Rules section (:167-190) "VERIFIED": size 399,821 B, 120-char max line, 36 files, no workload literals, lossless (byte-copied replica rows; decode KL 0.008-0.017 vs 0.035), table kept for server life = "performance cache, not output state" (:182-183), pull exchanges time out at 300 s (`layernorm_sp_pipeline.py:152, 267`), residual hang path = 128 MiB gatherer allocation failure, "negligible" (:188-189).
- Disposition: log:6700-6709 records GO WITH RISKS, "no defect found"; plan B ran as the Nov 19 scored run (scored 2.7543 valid, per memory/log). F1 risks resolved by the run itself.

### A3. `research/b112/AUDIT-last-run.md`
- mtime 2026-11-19 03:37; text "Nov 19 ~03:20-04:05 UTC" (:3).
- Audited: PL9q12 5192bda1 + D + 4 replica rows at 0.7754 (:1, :142-158).
- Verdict (:1): "GO WITH RISKS".
- Findings:
  - F1 (:8-48): the judge treats a byte-for-byte resend of a scored run as "duplicate" and does not run it; confirmed by job 9c8a69be (`status: duplicate`) (log:6838-6846).
  - F2 (:50-80) "about 2% crash or hang; caught by the checks": 4 rows x 8 ranks fills the 33-int replica table, never executed anywhere. ACCEPTED at first (log:6931 "the candidate stays at four rows"), then MOOT: four rows dropped from the candidate because on the other node cluster four rows predict +0.8 GB, above the -1.5 cap (log:7123-7124). Final run uses 1 row.
  - F3 (:82-105) "full run over stock + 2 GB under 0.5%": memory comfortable; judge "GB" likely GiB. No action needed.
  - F5 (:141-150) "Rules (verified)": only mem-fraction and replica count change; replicas exact copies; nothing workload-keyed; patch form OK. No action.
- Disposition entry: log:6833-6846.

### A4. `research/b119/AUDIT-BRIEF.md` (brief, not an audit)
- mtime 2026-11-19 10:53 (addenda at 10:10, 10:36, 10:56 UTC: :95, :119, :131).
- Asked for an audit of candidate PL9q14 (`patch-PL9q14.diff` sha fc6dc650..., 394,900 B, :73-74) = PL9q12 with comment-only lines stripped + request-local lookup substitution of drafter proposals (:8-28), Nov 19 scored flags (:77). Checks A-G (:34-65): lossless (incl. sampling accept path, grammar, logprobs, drafter KV), no special-casing, hang/crash and lazy Triton compiles, state per request-pool row, memory, performance, patch form; verdict per letter + "submit as is / after fixing / do not submit" (:67-69). Addenda add PL9q15 fixes (OOV ids, plain-greedy veto), PL9q17 and final PL9q20 (:95-146).
- Answered by `research/b119/AUDIT-opus-1.md` (log:7132).

### A5. `research/b119/AUDIT-opus-1.md`
- mtime 2026-11-19 12:31. Audited PL9q14 (fc6dc650, :1) with addenda for PL9q15 (:66), PL9q16 (:112), PL9q17 (:163), PL9q18 (:189), PL9q20 (:242), PL9q21/22 (:295).
- Verdicts: A-G all PASS (:7, :12, :13, :22, :28, :29, :30); "Overall: submit as is." (:64); same for q15 (:110), q16 (:161), q17 (:187, later retracted), q18 (:240), q20 (:293); q21 "submit-ready", q22 "submit-ready on safety and form, but its lookup is dead on chat traffic" (:335-337).
- Findings (:50-56):
  - F1 (:52) "unlikely x ~1-3 s stall, no hang": eager fallback passes a bool `greedy_mask`, so the first eager all-greedy draft step JIT-compiles new variants mid-run; no trigger found on judge flags. NOT CHANGED: q31 eager path still builds a bool mask (`dflash_worker_v2.py:1627-1631`); restated unchanged at :108 and in b124 Q7 (b124:196-197). Accepted implicitly; no log disposition.
  - F2 (:53) "very unlikely x ~1 s": mid-run recompile of `store_lookup` on a misaligned pointer. Disposition not recorded.
  - F3 (:54) "judge: none; PR optics": ring on by default, 512 KiB per request slot, allocated before the `available_mem < 1.0` check. NOT CHANGED in q31 (allocation `dflash_worker_v2.py:807-809`, check :841-847). Disposition not recorded.
  - F4 (:55) "residual, not a bug": different proposals change MoE routing within the verify batch (batch-variance class). Accepted; later analysed by b121 (R2) and closed by the A/A/B test (log:7320).
  - F5 (:56) "disaggregation only, unreachable on the judge": stale proposals if decode-side seq_lens differs. Disposition not recorded.
  - Questions Q1-Q3 (:60-62): pool size 32; per-rank proposal identity at TP8 with real acceptance (answered by ladder: 4 ranks identical, log:7386, 7484); bs=1 lattice strides.
  - Addendum 2 (:116-122): its own earlier pass of stop handling as token-order was WRONG; Astra's stop-string claim confirmed -> fixed in PL9q16 (stop_strs / stop_regex_strs veto; log:7146).
  - Addendum 4 (:191-240): correction: PL9q17's server-level reasoning-parser gate would have disabled the lookup on the judge (parser defaults to `muse`); PL9q18 per-request veto kills chat gain. FIXED: PL9q20 = q16 + session veto only (log:7148-7150); q31 `_lookup_plain` condition is `stop_strs or stop_regex_strs or req.session is not None` (dflash_worker_v2.py:756).
  - Addendum 6 (:327-331) comment overstatements (a) "only the number of rejected draft rows changes", (b) W described as "the context length", (c) minor. FIXED: q31 comment rewritten (`kernels/ops/speculative/dflash.py:404-409`, neither phrase present).
- Disposition entries: log:7132, 7141-7163 (table of fixes q15-q20; Astra's HOLD on q20 overruled, reasons log:7158-7169).

### A6. `research/b121/AUDIT-proposal-independence.md`
- mtime 2026-11-19 13:32. Audited `research/b119/tree-cand` (PL9q20 lookup tree) at judge settings (:3-5): can an emitted token depend on proposals or block alignment.
- Verdict (:10): "No systematic dependence found." One hard assumption without a runtime guard: rank-identical proposals (U1, :18-20).
- Findings (table :27-64 rated INDEPENDENT except):
  - Item 3.3 (:44) "DEPENDS (rounding only, R2)": decode replica moves make the summing rank depend on routing of all rows of the call; new with PL9q12.
  - Item 4.7 (:53) "UNRESOLVED (U1)": with `rng` sync default, greedy target_predict and proposals are not broadcast; rank agreement rests on bitwise determinism (`spec_tp_sync.py:43-52`, `environ.py:1593`).
  - Item 5.6 (:59) "INDEPENDENT only if `SGLANG_SIMULATE_ACC_LEN` unset": rig `launch.sh` defaults it on; check rig comparisons.
  - Rounding channels R1-R4 (:68-82): attention partition by block start (e4m3 P rounding), replica moves, batch-shape kernels, router precision by token count; "can flip only a near-tie".
  - U1 (:86-94), U2 (:96-98, expert kernel inner accumulation not read).
- Disposition: log:7310-7312 (code reading by Astra R11 and this audit); rig anomaly CLOSED at log:7320 ("both discrepancies reproduce without the lookup"). U1 addressed by measurement, not code: 4 ranks identical at 245/245 steps (log:7484) and 741 steps (log:7386); no runtime guard added. b124 relies on U1 as premise (b124:131-132).

### A7. `research/b124/AUDIT-PL9q25.md`
- mtime 2026-11-19 17:04; text "Nov 19 ~16:50-17:20 UTC" (:1). Audited `patch-PL9q25.diff` (399,681 B, sha 18f14c6b9b8a5141, fork gate), tree `research/b119/tree-cand25` (:3-5).
- Verdict (:7): "SUBMITTABLE". "No FAIL. Two cosmetic CONCERNs about comments (Q6)."
- Findings (:12-20):
  - Q1-Q5, Q7 PASS (scope, semantics with 0 mismatches in 3000 interpreter trials, lossless, rank agreement, workload neutrality, crash/hang).
  - Q5 (:150-157) "PASS (with a counter-argument)": fork constants were picked on a grid fitted to this challenge's agentic recordings; general text 7/16 slower than no lookup. Accepted as performance tuning, not special-casing (:155-157).
  - Q6 (:19, :176-185) "CONCERN (cosmetic)": comment at line 546 literally wrong (logits vs probabilities around 0.95, "the reference" undefined); line 415 omits "probability". FIXED in q26 (log:7488 "Comment wording only -> fixed in q26").
  - Risk note R1 (:200-204) "not a rule finding": fork gate substitutes ~3x more often, scaling rounding-level exposure. Accepted.
  - Could not verify (:206-211): TP8 rank agreement of PL9q25 (later, 4 ranks only: L2r on tree-cand25 green, log:7498-7499; L1s/L1t all ranks identical, log:7484), H200 Triton specialization.
- Disposition entry: log:7486-7491. Final PL9q31 = fork gate + barrier + occurrence consensus (log:7914); its own fresh Opus audit is separate (log:7920-7921).

## Part B: non-rules audits

- **`research/b49/first_use_audit.md`** (Nov 15 12:04). Audited what runs for the first time inside the first large eager SP prefill (not at load / capture / warmup) for patch-R and patch-S2 (:1-4). Conclusion: S2 lending has "Nothing ... left to compile at runtime" (:67); the one fix worth making is a ~6-line `warm_up_collectives()` at load to create the TP group's NCCL comm before KV sizing, expected -0.3..-2 s first-rep TTFT (:71-98); plus a rig check recipe (:100-111).
- **`research/b53/rank_order_audit.md`** (Nov 15 15:26). Audited what the dummy model can and cannot detect (TP shards identical per rank from seed 1234; experts output ~0, blind to row- and rank-order errors, :5-30) and rank-order coverage of patch-R / S2 / U. Bottom line (:91-98): R's parts=4 layout has no rank-order dimension; the untested gap is the expert path and lending at 16,384 rows with real-like values (risk "E < 5%"); patch-U at 16K low-risk (:100-106); gives a ~15-20 min rig command (:108).
- **`research/b55/wall_audit.md`** (Nov 15 16:15). Audited the 32-user wall beyond layer GPU time on Nov 15 judge runs. Wall 145.6 s = first wave 63%, later prefill 12%, decode 21%, unexplained 4.0% (:14-23); "the first wave is GPU-bound" (:46). Bottom line (:154-156): only ~5-7% of the wall is non-GPU time; the one flag worth testing is dropping the host KV tier (+0.3..+0.8%).
- **`research/b59/x2_audit.md`** (Nov 15 17:58). Read-only audit of wt-j (route-row build X2, patch-V4 staged) for everything depending on rows per launch (MAXM / MAXPAIRS), shared and global scratch (:1-21, :39, :87, :128). Recommendation (:150-151): MAXM 20,480 if 629 MB of KV is acceptable (-10.7 / -7.7 / -9.6% slowest rank at 16K/12K/8K), else 16,384 with the launch-aware plan.
- **`research/b76/x13_validation_audit.md`** (Nov 16 14:05). Independent audit of the rig validation of X13 (677b80aa) using `research/b76/audit_run.py` (:3-11). Summary table (:51-63): identity tests, server logs (steps run), replica fills (one hash per layer on all ranks), o_proj/lending and replies "Proven"; cold-ladder artifacts, no-host-tier rungs and end-of-run memory "Not proven" (not run).
- **`research/b80/ce5_validation_audit.md`** (Nov 16 17:37). Audit of CE5 (983726a2) validation steps with `audit_run80.py` (:1-11). Key finding (:72-105): rank-asymmetric multimem fallback in stock `triton_symm_mem_ag.py` (`_build` catches OOM per rank, others block in rendezvous -> deadlock); explains the rig's step 3b hang; judge risk "low, not zero" (only if a rank is near-full). Also 5r: the 1,300-row difference is rounding-order, not a wrong copy (:144, :175-186).
- **`research/b68/hang.md`** (Nov 16 06:10). CPU audit of the hung Nov 16 scored run of patch-U (da9466028bf6407c) against snap-M1/N1 and V7/W4/W5/V6 (:1-3). Verdict (:11-16): "No concrete defect found" (no rank-dependent branch around a collective, no GPU spin-wait in lending kernels, expert kernel byte-identical to N1). Suspects ranked (:162-175): U-only 2-part band, mem-fraction 0.78, lending v2 in the 4,096-8,191 band; watchdog 300 s and stacks not returned by the judge (:27-28). Bottom line (:223-234): V7 sheds suspects 1/6/7; if V7 hangs, next split is lending off, then N + layout.
- **`research/b75/py_audit/`** (directory, Nov 16 10:13-10:23). Dead-code / unused-name audit of the Python added by snap-X13: `added/` (23 files of added lines, one per changed .py file), `find_unused.py` (lists names defined on added lines and counts word-boundary references in `snap-X13/python`, read-only), `find_unused.txt` (its output, per-name ref counts with file:line), `numbers.py` / `numbers.txt` (derivations of constants: TILE_PAD_ROWS 3024, scratch 1.056 GB, slot 28,311,552 B, lcm(1..8)=840, CA 16 MB row limits, etc.). No written conclusion file.
