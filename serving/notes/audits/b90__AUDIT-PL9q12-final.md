# Audit of the final revision: PL9q11d / PL9q12a / PL9q12 (Nov 20 scored run), Nov 18 ~16:55 UTC

Auditor: fresh read-only subagent. CPU only: no GPU, no `okc`, no edits outside `/tmp/audit-final/` and this file.
Line numbers refer to `snap-PL9q12/python/sglang/` (identical in the other two trees unless noted).

## Verdicts

| Candidate | sha256 / size | Verdict |
|---|---|---|
| PL9q11d | a31dce968a5ee789..., 399,796 B (204 B spare) | **GO WITH RISKS** |
| PL9q12a | 36f1cdda32579c49..., 399,655 B (345 B spare) | **GO WITH RISKS** |
| PL9q12 (intended) | 83fd611b4d2debdc..., 399,821 B (179 B spare) | **GO WITH RISKS** |

- No blocker in the delta. The risks are R (memory) and the two-part memory evidence, not the code.
- One new LOW finding, N1: a stale `--help` string in all three. It can be fixed in place without changing the size.

## A. Delta (computed independently)

**Method**
- I extracted a base with `git archive 297e54fd python/sglang`. Each final patch passes `git apply --check`, and the
  applied tree equals `snap-*/python/sglang` byte for byte.
- I rebuilt `t_PL9q11c` from `research/b98/patch-PL9q11c.diff` (d1c54d58): it equals `/tmp/audit-q12/t_PL9q11c`.
- The old f5119747 / 93d7ba38 files no longer exist. For those I used `/tmp/audit-q12/t_PL9q12{a,}`, built at 13:30,
  after the 13:20 rebase.

**PL9q11d vs PL9q11c, and PL9q12a vs the old PL9q12a.** The deltas are identical: 2 files, 6 changed hunks.
- `srt/layers/layernorm_sp.py:417-418`:
  - comment "136 KB a row" -> "up to 113 KB a row";
  - `_PASS_BYTES_PER_ROW` 192 -> 160 KiB.
- `srt/models/dflash.py`:
  - `:769` adds `self._shard_projects = False`;
  - `:794-795` rewords the gather-cap comment (L6);
  - `:864` replaces the 5-line condition `_fc_gatherer is not None and num_context_features != 1 and width == H` with
    `self._shard_projects and width == H`;
  - `:891` sets `self._shard_projects = True` in `shard_projection()` after the None guard.

**PL9q12 vs the old PL9q12.** The same two files with the same edits, plus 7 comment-only edits:
- `kernels/ops/communication/muse_spark_all_gather.py:35-36` (L3)
- `srt/layers/muse_spark/muse_spark_expert_lending.py:216-217` (L7)
- `kernels/jit/csrc/muse_spark/expert_lending.cuh:28`
- `nvfp4_experts.cuh:394`
- `nvfp4_experts_launch.cuh:187` (L2)
- `nvfp4_experts_routes.cuh:56`
- `verify_attention.cuh:897`

**Identity checks**
- Docstring-stripped AST: `muse_spark_all_gather.py` and `muse_spark_expert_lending.py` are equal.
- After comment stripping with `gcc -fpreprocessed`, all five `.cuh` files have identical token streams. Device code
  is unchanged, so the wgmma hazard results carry over.
- The only code tokens changed are the bound constant and the 4 L5 lines. **The delta is exactly as stated.**

### A1. L5: every path, after the fix

Callers:
- `shard_projection()` has one caller, `dflash_worker_v2.py:443-444`. It runs once at worker init, and only if the
  target has `set_dflash_tap_projection` (only Muse, `muse_spark.py:1828`; the Omni class inherits it).
- `project_target_hidden()` has one DFlash caller, `dflash_worker_v2.py:1932`, reached from the prefill (`:2411`)
  and verify (`:2989`) KV appends.
- DSpark has its own worker. It never calls `shard_projection()`, so its flag stays False and it takes stock's
  path.
- The tap projection is used only by `packed_taps` (`muse_spark.py:1652`), at the pipelined (`:1692`) and
  non-pipelined (`:1791`) SP exits.

| Configuration | `_shard_projects` | Path | `hidden_norm` applied |
|---|---|---|---|
| Muse, SP, TP8, K=5 | True from worker init | SP rows: `hidden_norm(fc(shard))` on the rank -> width H -> pass-through. Other rows (5H wide): column GEMM -> gather -> norm | once on each path |
| Muse at TP1 | False (no gatherer; SP refuses TP1) | stock `fc` -> norm | once |
| `num_context_features == 1` | False (`:889` returns before `:891`) | stock check (expected = H), gatherer path -> norm | once |
| Non-Muse target (no setter) | False (never called) | stock path; an H-wide mismatch raises as stock does | once |
| Graph capture vs eager | Set at init; host-side branch | SP passes are eager (min 4,096 > graph cap 2,048). Captured rows are raw 5H and never pass through | once |
| Request before any SP pass | True | raw 5H != H, so normal projection | once |
| Subclass overriding `project_target_hidden` | False (`:782-783` gives it no gatherer -> None) | its own | its own |

- **Wrong pass-through:** this needs `_shard_projects` True while a raw H-wide tensor arrives. That happens only if
  a Muse target emits exactly one tap while the drafter has K >= 2, for example a draft config whose
  `target_layer_ids` are all the same layer (`layers_to_capture` uses `in`). The config is pathological and not
  reachable on the judge (INFO).
- **Wrong error:** this needs the flag False while projected rows arrive. That is impossible: the only producer of
  projected rows is the lambda, and the flag is set before the lambda is returned. If the draft model object were
  replaced at runtime, the new instance would now raise, which is safer than PL9q11c.

### A2. Comments: each checked against its code

All are true.
- **Gather cap (`dflash.py:794-795`):** rows above `max_token_num` take `tensor_model_parallel_all_gather`
  (`triton_symm_mem_ag.py:501-521`).
- **L3:** restored, with the same content as PL9q9's.
- **L7:** now grammatical.
- **`expert_lending.cuh:28`:** unused slots are padded with `_NO_EXPERT = -2`, an id no route has (masked routes
  are -1).
- **`nvfp4_experts.cuh:394`:** `cap = tau - C` makes A + W cost about `tau` per CTA, and the code sets `rready`.
- **L2:** calls above 1,024 tokens take route-rows (`muse_spark_nvfp4_experts.py:110-118`).
- **`routes.cuh:56`:** `expert_first - before + call-wide token_rows` equals the first row in the launch plus the
  expert's routes in earlier tokens of that launch.
- **`verify_attention.cuh:897`:** the merge is over `p.K` clusters of the same (request, head group).

### A3. The bound

- **Soft only.** `layernorm_sp.py:431-455`: `bound_pass_memory` and `trim_cache` only call `synchronize` +
  `empty_cache`.
  - They are rank-local, and there is no exchange inside them.
  - The pull transport (`layernorm_sp_pipeline.py:239-284`) waits only on peers' host counts and on events already
    recorded.
  - So the bound has no OOM or numerics path, and the hang class is unchanged.
- **Trims at the judge's rows (replays):**
  - D: 0 trims per ladder at 160 KiB.
  - Two parts: 1-2 trims per ladder.
- **The comment's number is supported.** `replays-Dq.txt` qq11cD full three-part passes read 103-113 "KB" a row:
  1.33 GiB / 12,288 rows = 113.5 KiB. These are kernel-path recordings on `-e128h64bl` with 0 Marlin blocks
  (pl97r-3).
- Nit: the label is "KB" but the unit is KiB.

## B. Earlier findings

| ID | Status | Where |
|---|---|---|
| M1 | **Resolved** for D: kernel-path evidence, and the comment is true. Open for two parts: those numbers are three-part recordings rescaled to 32,768 rows; the real two-part recording pl98q has not run (`replays-2pq.txt` is absent) | `layernorm_sp.py:416-418` |
| L1 | **Downgraded to INFO** by analysis. The verify-path KV append is eager: no DFlash graph runner captures it (`dflash_worker_v2.py:1932, 2989`). The first eager gatherer call is therefore the first verify step, or the first non-SP prefill, of the first request. Every rank builds the 128 MiB buffer there with >20 GiB free. Not provable on the rig (the shim skips `_build`) | `dflash.py:796-797`, stock `triton_symm_mem_ag.py:523-554` |
| L2 | Resolved | `nvfp4_experts_launch.cuh:187` |
| L3 | Resolved | `muse_spark_all_gather.py:35-36` |
| L4 | Accepted as is (fp32 summation order in BF16 layers 0 / 61, documented). See N1 for its stale help text | `muse_spark.py:136-137, 1113-1121` |
| L5 | Resolved; INFO residual in A1 | `dflash.py:769, 864, 891` |
| L6 | Resolved | `dflash.py:794-795` |
| L7 | Resolved in PL9q12. **Still in PL9q12a** (`muse_spark_expert_lending.py:227-228`, the old wording, cosmetic). "(measured)" without numbers accepted | - |

## C. Mechanical (script in `/tmp/audit-final/`)

| | PL9q11d | PL9q12a | PL9q12 |
|---|---|---|---|
| sha256 / size as stated | yes | yes | yes |
| Applied tree == snapshot (`python/sglang`) | yes | yes | yes |
| <= 400,000 B | yes | yes | yes |
| `git apply --check` on 297e54fd | clean | clean | clean |
| Files (`.py` / `.cuh`) | 31 (25 / 6) | 32 (26 / 6) | 36 (29 / 7) |
| Outside `python/sglang/`, or under `model_loader/` | 0 / 0 | 0 / 0 | 0 / 0 |
| Rename / mode / delete / binary lines | 0 | 0 | 0 |
| New files, all 100644 | 12 | 12 | 14 |
| Longest added line | 120 | 120 | 120 |
| Non-ASCII / trailing whitespace | 0 / 0 | 0 / 0 | 0 / 0 |
| Touched `.py` files that parse | all | all | all |

## Findings, ranked (new in this revision)

**N1 (LOW, all three, user-facing text now false).**
- Where: `srt/arg_groups/fields/parallel.py:280`, the `--layernorm-sp-lend-experts` help, says "From 8,192 tokens,
  BF16 expert layers run as GEMMs per expert". The code has said 4,096 since PL9q11
  (`_SP_SORTED_BF16_MIN_TOKENS = 4096`, `muse_spark.py:137`). The earlier audit missed it.
- Failure: a reviewer flags the mismatch. It is not a rule violation and not a runtime issue.
- Fix: replace "8,192" with "4,096". Same size. Then redo identity, sha and size.

**N2 (INFO).** The "KB" label in `layernorm_sp.py:417` means KiB.

**N3 (INFO, planning).** +0.0124 of fraction per row is +1.7025 GiB, but a row is 1.582 GiB. So the pool grows by
0.12 GiB a row, and the reading pays it. An exact 0.01153 a row (= 1.582 / 137.30) keeps the pool constant and saves
0.12 GiB of reading per row (0.48 at R = 4). This is optional.

## D. Flag families

**(1) Parsing and validation** (`arg_groups/layernorm_sp_hook.py`):
- **Replicas:** must be 1-4 and need `--layernorm-sp-lend-experts` (`:23-29`). Pull is not required. R = 0 is
  "off", and the check is skipped.
- **Lending:** needs SP, the `MuseSparkForConditionalGeneration` architecture, the Marlin runner, and 32 local
  experts x EP (256 = 32 x 8). EPLB, deterministic mode, CPU offload and the memory saver are refused (`:81-119`).
- **Part tokens:** must be > 0 and a multiple of tp_size (16,384 % 8 = 0), on Muse with Marlin, without unified
  memory or DP attention (`:49-65`).
- **Pull:** needs part tokens and a chunk size > 0 (`:66-80`).
- **Parts:** `_MAX_PARTS = 8`, so D gives 3 x 16,384 and two parts gives 2 x 16,384. Outboxes hold
  parts x 2 x 20,480 rows (part + `_MIN_PART_TOKENS` 4,096).
- **Stock flags:** `enable-layernorm-sp`, `min-free-slots-delay`, `swa-full-tokens-ratio` and
  `cuda-graph-max-bs-prefill`. The other four are ours. `layernorm-sp-expert-replicas` has never run on the judge.
- **At R = 4:**
  - Kernel `RMAX = 4` (`nvfp4_experts.cuh:161`) and `MAX_REPLICA_ROWS = 4`.
  - `REPLICA_TABLE_INTS = 33` = 1 + 8 ranks x 4 rows. A full plan of 32 picks fills it exactly
    (`muse_spark_expert_replicas.py:174-176`, launch check `:215`).
  - Bank rows 36 <= `NEXP + RMAX` (`launch.cuh:46`). The entry encoding (row < 2^8) fits.
- **Memory per row:** 60 x 28,311,552 B = 1.582 GiB. The planning host cost grows with R (32 picks per layer, once),
  with no wait between ranks inside it.

**(2) When rows are allocated.** At load, in `_process_weights_for_experts_kernel` (`muse_spark_nvfp4_moe.py:150-170`;
`pack_*` with `spare_rows`). That is before `_profile_available_bytes` sizes the pool after the target and drafter
loads (`kv_cache_configurator.py:2990-3038`).
- So the authors' claim holds: the pool stays constant and the reading rises **+1.70 GiB per row** (see N3).
- Nothing per row is allocated after the pool: the replica fill copies into rows that already exist.

**(3) Largest fractions (0.7736 / 0.7786).**
- The only sizing failure is `rest_memory <= 0` (`kv_cache_configurator.py:3044`), and a higher fraction only
  enlarges `rest_memory`.
- Pool = 137.30 f - weight - 2.05 - 0.10:
  - D: 23.77 + 0.12 R GiB, i.e. 3.03M (R=0) to 3.09M (R=4) tokens of 8,421 B;
  - two parts: 3.02M to 3.08M.
  - Both are above the ~2.75M that 32 users need, with a margin of >= 10%.
- Post-pool headroom at 0.7786 is 30.4 GiB.
- No SGLang check reads the fraction in a way that could fail.

**(4) Predicted reading** (GB = GiB, against stock; M = tonight's full-run reading of PL9q9 + D, R = 0, 0.725).

Reading = M + delta + 1.70 R:
- **D:** delta = -3.08 (range -3.46..-2.35) = pass peak -3.0 + gather cap -0.625 + whole fc +0.55.
  - The pass-peak term is code-derived (taps 3.75 -> 0.75 GiB at the pass-end peak), and the replay gives
    -3.00..-3.26.
  - The pessimistic end allows +0.5 for the transfer to the judge, and 128 MiB of symmetric-memory rounding on the
    cap.
- **Two parts:** delta = -5.32 (range -5.55..-3.2) = fraction -0.69 + q9's two-part peak -0.8 (-0.91..-0.3) + patch
  peak -4.0 (-4.0..-2.5; only the taps' -2.0 is code-derived) + cap -0.375 + fc +0.55.
- The authors' -2.6 / (-0.7 - 4.1) equal my nominals plus their 0.5 safety, so the arithmetic checks.
- My two-part band is wider because no real two-part recording exists.

| R | D @ M=-3.3 | D @ -4.5 | D @ -5.6 | 2p @ -3.3 | 2p @ -4.5 | 2p @ -5.6 |
|---|---|---|---|---|---|---|
| 0 | -6.4 (-5.7) | -7.6 (-6.9) | -8.7 (-8.0) | -8.6 (-6.5) | -9.8 (-7.7) | -10.9 (-8.8) |
| 1 | -4.7 (-4.0) | -5.9 (-5.2) | -7.0 (-6.3) | -6.9 (-4.8) | -8.1 (-6.0) | -9.2 (-7.1) |
| 2 | -3.0 (-2.3) | -4.2 (-3.5) | -5.3 (-4.6) | -5.2 (-3.1) | -6.4 (-4.3) | -7.5 (-5.4) |
| 3 | -1.3 (-0.6) | -2.5 (-1.8) | -3.6 (-2.9) | -3.5 (-1.4) | -4.7 (-2.6) | -5.8 (-3.7) |
| 4 | +0.4 (+1.2) | -0.8 (-0.1) | -1.9 (-1.2) | -1.8 (+0.3) | -3.0 (-0.9) | -4.1 (-2.0) |

- Cells are nominal (pessimistic). Add about +-0.35 for judge-node variance: prefill graphs read 3.22 vs 2.52 GiB
  on different nodes.

**Largest R** (pessimistic prediction <= -1.5, checks reading <= -1.0):
- **D:** R = 2. R = 3 only if M <= -4.25. R = 4 only if M <= -5.95 **and** an R = 4 rung has run clean on the final
  tree.
- **Two parts:** R = 3 if M <= -3.4. R = 4 only if M <= -5.1 and the R = 4 rung on the final tree ran clean. If
  pl98q (the real two-part recording) confirms a patch saving of >= -3.5, R = 4 is fine from M <= -4.1.
- **Two parts + R = 4 from M <= -3.5** is allowed by the memory arithmetic at a -1.0 check margin. I would not do
  that on rescaled evidence.
- **The +2 GB rule itself** stays protected: full runs have read near the worst check (Nov 18: -6.8 full vs -6.6
  at 4 users), and a jump of > 3 GB would need an unbounded cache, which the bound prevents.

## E. Special-casing / readability elsewhere

- Grepping the added lines for judge, okc, concurrency, user counts and layout numbers finds only
  `_WARM_UP_SHARD_ELEMENTS` ("16,384-row chunk on 8 ranks. Arbitrary."). That is PL9q9 code, already audited.
- The new "three-part pass" comment describes a measurement, not a branch.
- Nothing new beyond N1.

## Odds of an invalid run: `patch-PL9q12.diff`, R by the rule above

Incremental over PL9q9 with the same layout, given exact-patch checks at 1 / 4 / 32 users that read <= -1.0 GB:

| Category | D, R <= 3 | Two parts, R <= 4 |
|---|---|---|
| Lossless / agreement (L4; F1 untested on H200) | 1.0% | 1.0% |
| Special-casing / readability (N1, L7 "(measured)") | 0.3% | 0.3% |
| Hang / crash (new code; bound trims rare at the judge's rows; R = 3 never ran, R = 4 only on PL9q9) | 2.0% (+0.5% if R >= 3) | 2.5% |
| State | 0.2% | 0.2% |
| Memory (+2 GB in the full run despite checks that read <= -1.0 GB) | 1.0% | 1.5% |
| **Total** | **~4.5-5%** | **~5.5%** |

These come on top of layout D's own baseline risk (~10% in `AUDIT-PL9q9-D-2.md`), which tonight's run largely
measures.

## Could not verify

- **Judge-path memory.** Everything is rig-based (quarter scale x4). The two-part figures are rescaled three-part
  recordings, and pl98q has not run.
- **Symmetric-memory rounding** of the 128 MiB buffer, and node-to-node graph variance.
- **R = 3** has never run on any tree, and R = 4 has not run on the final tree (pl65 / pl79 ran it on PL9q9).
- **The L1 downgrade** rests on code reading: no graph runner captures the DFlash KV append. The rig never builds
  multimem, so there is no log to confirm it.
- **The old f5119747 / 93d7ba38 patch files are gone.** For those two revisions I relied on the earlier auditor's
  13:30 trees. 11c I rebuilt myself.
- **No GPU, nothing compiled, no server run.**
