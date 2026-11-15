# Review of patch-M as one pull request (Batch 34)

**Reviewed:**
- `serving/patch-M.diff`: sha256 96756318fc0bda5f, 31 files, +6,424 / -75, against 297e54fd.
- wt-b equals snap-M1 on all 31 files (V).

**Scope:**
- The whole Python side was read line by line.
- The kernel headers were read only for constants, dead code, comments and surfaces. Their internals were reviewed in
  Batches 21, 23, 25 and 28 (`research/intel.md` E21, E23, E25, E28): ordering, D2, the route-row layout and the split.
- Every fix is a diff under `diffs/`, independent and against wt-b, in the order a reviewer would care.
- V = verified here (read, compiled, applied); E = judgement.

## The five findings a maintainer would raise first

1. **The patch adds no tests and fails an existing CI test.**
   - **The CI failure.** `test/registered/unit/server_args/test_server_args_docs_coverage.py`
     (`test_no_new_undocumented_flags`, CPU suite) requires a row in `server_arguments.mdx` for every live flag.
     `--layernorm-sp-min-tokens` and `--expert-distribution-recorder-min-tokens` have no row and are not on
     `server_arguments_undocumented.txt`.
     - V: the test's own regexes were run on the page; the test itself was not run, because no host env has torch.
     - Diff 07 adds both rows.
   - **The missing tests.** What would need them: two new kernels (an NVFP4 expert kernel in four builds, and a
     verify-attention kernel), a new EPLB algorithm, a new SP mode, a weight packer, and three generic runtime
     changes.
   - The repo's kernel rules require numerical tests under `test/registered/kernels/ops/<group>/` and unit tests under
     `test/registered/unit/<subsystem>/` (`.claude/skills/kernel-organization`).
   - This is the merge blocker. The rig already has most of the content (list below).
2. **Three generic runtime changes ride along.** None is Muse-specific; each changes behaviour for every model.
   - `freeze_gc` now pauses the collector during every CUDA-graph capture.
   - `FullCudaGraphBackend` keeps each capture's dummy inputs alive.
   - HiCache's `staged_write_back.cuh` coalesces runs of contiguous pages into one copy.
   - Each needs its own PR and a regression test.
3. **Dead code in the expert kernel, including a comment that describes a design the kernel no longer has.**
   - The "Unit pools: ... 3/4 local, 1/4 global" block sits over `lpool_lp` / `lpool_lg`, which nothing calls.
   - Also dead:
     - five never-read tuning macros: `CA16`, `SS_NS`, `DF_MAXE`, `STAG_A_NS`, `STAG_W_NS`;
     - five unused PTX helpers and `smem_dyn`;
     - `C_DQS`;
     - `stage_mma`'s `PROBE` template and five unused parameters;
     - a formatter-mangled layout comment;
     - two always-off runtime modes (round-robin `rr`, the A16 cost path);
     - four unused `Sched` fields.
   - Diffs 01 and 02 remove what keeps the SASS identical (V, all four builds). The rest is described in B1.
4. **The user-facing text contradicts the new code.**
   - This patch makes layernorm SP run on H200 with NVFP4 Marlin experts, but several texts still say otherwise:
     - the Muse Spark cookbook disables "Prefill Sequence Parallel" on H200 ("needs SM100 collective GEMM kernels");
     - the cookbook header says H200 "has no SP/MegaMoE";
     - the Muse Spark Open page says "These prefill options are unavailable on H200";
     - the `--enable-layernorm-sp` row in `server_arguments.mdx` still requires
       `--moe-runner-backend flashinfer_trtllm`.
   - The flag's own help text leads with "with FlashInfer A2A or MegaMoE", while the new Marlin path requires
     `--moe-a2a-backend none`.
   - With MegaMoE and `--moe-runner-backend marlin`, the new error message says "requires flashinfer_trtllm or marlin".
   - `.claude/rules/cookbook-first.md` asks for the page update in the same PR. Fixed by diffs 03 (help and message) and
     07 (docs).
5. **Leftovers from experiments the candidate does not use, and constants tuned on one shape without saying so.**
   - **The `--init-expert-location` loading path for Muse** (static placement, dropped on Nov 14). No candidate flag
     uses it.
   - **Prefill SP inside breakable prefill CUDA graphs** (`eager_on_graph` wrappers, a capture stub, the
     `eager_collectives` switch, the FULL-backend rejection). Check 1 showed it works on 8 GPUs but is no faster than
     eager SP, and it costs +7.5 GB of prefill-graph memory (10.46 vs 2.91 GB, judge `derived`). The candidate's
     `--cuda-graph-max-bs-prefill 2048` stays below SP's 4,096-row threshold, so no SP forward is ever captured.
   - **The SM90 gather table** is measured at TP8 and also applied to TP4.
   - **The verify-attention plans** are tuned on H100.
   - **Several kernel constants** carry no stated origin (table below).

## (a) Special-cased shapes and tuned constants
**Fixed shapes.** Every fast path is gated, falls back to the stock path, and says so in code:
- expert kernel: Hopper, BF16, 32 local experts (one EP8 rank), width 4096, top-8, NVFP4 group 16, the
  weight-first post-norm with eps 1e-8;
- verify attention: Hopper, 8-token target-verify blocks, page size 1, FA3, fp8 KV, head 64, 8 query heads per KV head,
  even KV heads, RoPE exactly on sliding layers, lean8s only for window 2048;
- SM90 gather: widths 4096 / 8192, world 4 / 8;
- Marlin SP: TP4 / TP8 on NVLink.

These are fine as model fast paths. Two notes:
- EP4 / TP4 runs the Marlin chain (the kernel is EP8-only). The op docstring could say so in one clause.
- The cookbook should not imply the kernel covers TP4.

**Tuned constants and their stated origin** (V by reading):

| Constant | Where | Origin stated? | Note |
|---|---|---|---|
| `_SM90_MAX_TOKENS = {4096: 512, 8192: 64}` | `muse_spark_all_gather.py` | measured on H200 TP8 | applied to TP4 too, unmeasured: diff 03 says so |
| `_SLIDING_CLUSTER_SIZES = (12, 6, 3)` | `muse_spark_verify_attention.py` | "Measured on H100" | the judge runs H200 (same 132 SMs; occupancy-driven) |
| `_WIDE_MIN_KEYS_PER_CTA = 3072` | same | H100, crossover 2,200-3,300 | |
| `_LEAN_WINDOW = 2048` | same | model fact | |
| `_SP_GATHERED_EXPERTS_MIN_TOKENS = 4096` | `muse_spark.py` | custom-AR cap + "arbitrary, not swept" | |
| `DEFAULT_MIN_RECORDED_TOKENS = 4096`, `_MIN_GAIN_PERMILLE = 20`, `_MAX_SWAPS_PER_LAYER = 16`, `_PASS_BLOCK = 16` | `swap.py` | yes (arbitrary / measured on long-prompt recordings / workspace bound) | Batch 33: interval 8 churns; this is a flag question, not a constant |
| `recommended_max_tokens(..., floor=512)` | `dflash.py` | no | |
| `DEPTHF 2, DQ_GRAB 1, DQ_PER_CTA 6, DQ1_PER_CTA 1, STAG2 300` | `nvfp4_experts.cuh:23-28` | one line: "Measured on H200; re-tune when the pipeline changes" | no load levels named |
| `WC16..WC64` | `nvfp4_experts.cuh` | H200 unit-time medians at 16 / 32 requests | |
| `WC80..WC128` | same | H100 stage cycles; 80 and 112 "picked by hand" | mixed devices, stated |
| `LT_MAXR 3`, `NPART_N 4`, `NSLOT_N 4`, `CA 8` | same | no | NSLOT / NPART are bounded by static_asserts |
| `CLR_DELAY_NS 8000` | same | rationale only ("off the startup burst") | the timeline showed this timer holding short launches open |
| pool fraction `nAll / 4`, poll back-offs 32-512 ns | same | no | |
| `dqgrab = 2` | `nvfp4_experts_launch.cuh` | "as the 8-slot builds above one token" | |
| `PD8 = 5`, `NVT = 4` | `verify_attention.cuh:46-47` | no | gather prefetch distance / V^T ring |

For each "no", the comment rules ask for one of "measured on X", "bounded by Y" or "arbitrary". Only the author knows
which, so the text is left to you. Suggested form: `// Arbitrary; not swept.` or `// Measured on H200 at 32
requests.`

## (b) Leftovers
1. **Expert kernel dead code** (diff 01, SASS-identical, V):
   - macros `CA16`, `SS_NS`, `DF_MAXE`, `STAG_A_NS`, `STAG_W_NS`;
   - `lpool_lp` / `lpool_lg` and their unit-pool comment;
   - `mbar_try`, `prefetch_l1`, `cp_async_arrive`, `fence_proxy_async`, `smem_dyn`;
   - `C_DQS` and its comment;
   - `stage_mma`'s `PROBE` and `pb0` / `pp0` / `pb1` / `pp1` / `pok`;
   - the mangled ctrl-layout comment (`//  // ctrl: ...`), rewritten;
   - the loader's comment, which sat over `smem_dyn`, moved to `loader`.
2. **Expert kernel dead modes** (B1: behaviour-preserving, but the SASS changes, so it needs the dump tests):
   - round-robin `rr`: `Params::rr` is always 0, set in `shared_params`;
   - the A16 cost path: `n16 = 0`, so `acost` / `aunit` ignore their second argument and `S.n16` is always 0;
   - `Sched::fastc`, `fa`, `lp`, `lg`, which are never read.
3. **History in comments** (diff 02, SASS-identical, V):
   - `build_pairs7`'s "(it was on the consumers' start-up path ...)";
   - `load_b`'s two comments: one says the count is polled, the next says it is not.
4. **Static placement for Muse** (`_static_expert_placement`, `_copy_expert_stack`'s placement read, `_LAYER_INDEX`,
   `expert_placement`, the NVFP4-only error). No candidate uses `--init-expert-location`. Keep it only if the EPLB PR
   should support it, with a test.
   - Keep regardless: the "one copy of every expert" check (`--ep-num-redundant-experts`), which protects online EPLB.
5. **SP inside prefill graphs** (`eager_on_graph`, `_zero_output`, `_eager_*` wrappers, `eager_collectives`, the
   FULL-backend `ValueError`). See finding 5.
   - If the final flags keep prefill graphs below `--layernorm-sp-min-tokens`, a hook check enforcing that relation can
     replace all of it. That is a behaviour change (B4).
6. **The env switches** `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL`, `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION` and
   `SGLANG_OPT_DFLASH_SPLIT_FC` (all default True) are legitimate `OPT_` kill switches (env-var-conventions Rule 4/6).
   Keep them. Their comments should name the fallback (diff 03).

## (c) Naming and structure
1. **Scratch vs workspace:**
   - `MuseSparkNvfp4ExpertsScratch` / `muse_spark_nvfp4_experts_scratch()` against `VerifyAttentionWorkspace` /
     `verify_attention_workspace()`. The repo says "workspace" (`reserve_projection_workspace`,
     `finalize_ar_workspace`).
   - The verify names also lack the `muse_spark_` prefix their op and module carry (`VerifyAttentionPlan`,
     `verify_attention_plan`).
   - Rename on the next touch: `muse_spark_nvfp4_experts_workspace`, `muse_spark_verify_attention_{plan,workspace}`.
   - Not written as a diff because rig scripts import the current names (`muse_spark_nvfp4_experts_scratch` in
     `rig/tests/*`, `research/b29`).
2. **Env names:** `..._NVFP4_EXPERTS_KERNEL` has the `_KERNEL` suffix and `..._VERIFY_ATTENTION` does not. Pick one;
   both names are new in this PR, so no alias is needed.
3. **Kernel source layout:**
   - The expert kernel is split into `nvfp4_experts{,_ptx,_launch,_routes}.cuh` (Batch 25).
   - `verify_attention.cuh` is one 2,035-line header. The same mechanical split (PTX helpers / kernels / launch) would
     make the two read alike. It should be done SASS-identical, like Batch 25.
4. **`muse_spark.py` is 1,959 lines**, at the ~2k file guideline. Two moves would keep the model file to model wiring:
   - the verify-attention gating (`_verify_attention_inputs`, ~85 lines) to a helper beside the op;
   - the EPLB wiring helpers (`_static_expert_placement`, `_logical_to_physical_experts`) to
     `srt/layers/muse_spark/`.
5. **DFlash split-fc gating** uses method identity (`type(self).project_target_hidden is
   DFlashDraftModel.project_target_hidden`) to exclude the subclasses that override the projection (Laguna, MiniMax
   backbone). An explicit class attribute reads better. But it needs every overriding subclass to opt out (B5).

## (d) Rule violations
1. **Keyword arguments** (`general-code-style`): the new internal helpers are called positionally. Diff 04 (V: applies,
   byte-compiles):
   - `_max_active_clusters`, `_sliding_plan`, `_full_plan`, `_qk_norm_lanes`, `verify_attention_plan`;
   - `_verify_attention_inputs`, `_forward_experts_kernel`, `_forward_sp_experts_gathered`;
   - `projection_max_tokens`, `_pack_matrix`, `runs_sp(..., num_tokens=)`.
   - Left alone: FFI `.forward(...)` calls, and `_place_code_bits`, a bit-position table where keywords would hide the
     pattern.
   - `cache_once` keys on positional and keyword arguments alike, and every call site is converted.
2. **Mutable module state** (`general-code-style`: prefer immutable; `no-dataclasses`: containers are `msgspec.Struct`).
   `layernorm_sp._SPModelConfig` is a plain class whose instance `configure_sp` mutates in place. Diff 05 makes it a
   frozen `msgspec.Struct` and rebinds the module global (V: byte-compiles; readers look the global up at call time).
3. **Private import across modules:** `muse_spark_verify_attention.py` imports `_triton_config` from
   `muse_spark_qk_norm_rope_store`. Diff 06 makes it public as `qk_norm_triton_config` (V: no other users in tree or
   tests).
4. **Comment style** (`comment-style`):
   - the mangled and stale kernel comments (diffs 01 and 02);
   - a four-line provenance comment condensed to two (diff 03).
   - Checked, no violations: no new `TODO` without owner, no `FIXME` / `HACK` / `XXX`, no non-ASCII in any new file
     (V, scan).
5. Checked, no violations: no new dataclasses; no new defensive `getattr` (the `getattr` lines inside touched hunks are
   pre-existing).

## (e) Public surfaces
| Surface | State |
|---|---|
| `--layernorm-sp-min-tokens` | help says rows, default, and the Muse+Marlin default: good. No docs row, which fails CI: **diff 07** |
| `--expert-distribution-recorder-min-tokens` | help good. No docs row, which fails CI: **diff 07** |
| `--enable-layernorm-sp` (changed) | help leads with "with FlashInfer A2A or MegaMoE", but Marlin needs `--moe-a2a-backend none`: **diff 03**. Docs row still requires flashinfer_trtllm: **diff 07** |
| `--moe-runner-backend` error in `validate_layernorm_sp` | with MegaMoE + marlin it says "requires flashinfer_trtllm or marlin": **diff 03** |
| `--enable-cudagraph-gc` (changed) | help good; docs row still has the old text: **diff 07** |
| `--eplb-algorithm` | stock help "Chosen EPLB algorithm" lists no choices, now that `swap` exists with constraints: **diff 03** |
| the three `SGLANG_OPT_*` env vars | say what, not the fallback: **diff 03** |
| `moe.muse_spark_nvfp4_experts`, `attention.muse_spark_verify_attention` registry entries | capability with reason: good |
| op docstrings (`muse_spark_nvfp4_experts`, `pack_muse_spark_nvfp4_experts`, `muse_spark_verify_attention`, `verify_attention_plan`) | shapes, dtypes, fallbacks: good |
| docs: `muse-spark.jsx`, `MuseSparkOpen.mdx`, `server_arguments.mdx` | **stale** (finding 4): **diff 07** |
| env vars in `docs/docs/references/environment_variables.mdx` | not needed: that page lists 2 of the 98 `SGLANG_OPT_*` variables and has no coverage test |

**How diff 07 handles the cookbook** (V by reading the engine and the cell):
- The prefill-SP option's `disable` becomes `{ hw: ["h200"], quant: ["bf16"] }`.
  - `_playground.jsx`'s `matchConstraint` ANDs across keys and ORs within a key. The selection it evaluates carries
    `hw` and `quant`.
  - So the option is now disabled only on H200 BF16, which runs at TP16 and would need MegaMoE.
- The H200 NVFP4 cell (TP8/EP8, `modelopt_fp4`, `--moe-runner-backend marlin`) plus `--enable-layernorm-sp` passes
  `validate_layernorm_sp`. The A2A default is `none` and no hook changes it for Muse; the CUDA default prefill graph
  backend is breakable.
- The JSX was not rendered.

## Fixes (`diffs/`, each independent, against wt-b), in order of reviewer care
The numbers are the order the diffs were written; the rows are ordered by how much a reviewer would care.
Every diff applies to wt-b on its own (`patch --dry-run`).

**Scope.** The challenge patch may only touch source and JSON under `python/sglang/` (not `srt/model_loader/`).
- Diffs 01-06 are in scope. They are combined, with their verification, as `research/b35/in_scope.diff`.
- Diffs 07 (`docs/`) and 08 (`test/`) are **for the real pull request only** and cannot go in the challenge patch.
  - Without 07, the challenge patch keeps the docs-coverage CI failure (finding 1) and the stale H200 docs
    (finding 4).
  - That matters only for an upstream PR; the judge does not run the repo's CI.

| # | File | Kind | Proof |
|---|---|---|---|
| 07 | `07_docs_sp_eplb.diff` (3 docs files: two rows added, three rows and the H200 SP option corrected) | docs only; fixes the coverage test; **real PR only** (outside `python/sglang/`) | applies; the test's row and flag regexes pass on the edited page (V); test not run (no torch on the host) |
| 01 | `01_kernel_dead_code.diff` (2 headers, -78 / +10) | no behaviour change | SASS identical in route_rows, full, rows8, rows32 (V, `check_sass.log`); attention build untouched; clang-format clean |
| 03 | `03_help_texts_and_comments.diff` (6 files: `--eplb-algorithm` and `--enable-layernorm-sp` help, one error message, env and constant comments) | no behaviour change (help / message / comments) | applies, byte-compiles, ruff-format clean (V) |
| 08 | `08_registry_inventory_tests.diff` (1 test file) | tests only: adds the two ops to the existing GPU-free inventory and SM-boundary cases; **real PR only** (outside `python/sglang/`) | applies, ruff-format clean. What the cases assert was checked statically (V): JIT only, target defined at top level in its group's module, SM 9.0 only, and no eager import added to the registry modules. Test not run (no torch) |
| 02 | `02_kernel_comments.diff` (comment-only) | no behaviour change | SASS identical, all four (V) |
| 04 | `04_keyword_arguments.diff` (7 files) | no behaviour change | applies, byte-compiles, ruff-format clean (V) |
| 06 | `06_public_triton_config.diff` (2 files, one outside the patch) | no behaviour change | applies, byte-compiles, ruff-format clean, no other users (V) |
| 05 | `05_sp_config_struct.diff` (1 file) | no behaviour change | applies, byte-compiles, ruff-format clean (V) |

**Python checks** (all V): ruff 0.15.1, the version pinned in `.pre-commit-config.yaml`, with `format --check` and the
repo's lint selection `F401,F821,F823,UP037`. The edited files pass both. The base files were already format-clean, so
the diffs carry only the edits. Generators: `make_d01.py`, `make_d02.py`, `make_py_diffs.py` (03-06), `make_d07.py`, `make_d08.py`.

**Behaviour changes: needs tests** (described, not written):
- **B1:** remove `rr`, the A16 cost path and the unused `Sched` fields.
  - SASS changes: smem layout and dead branches.
  - Accept on bit-identical dumps from `rig/tests/experts_rows_cases.py`, `research/b29/experts_d2_cases.py`, and the
    decode / rows8 / rows32 cases.
- **B2:** split out the three generic runtime changes, each with a regression test:
  - capture with a Triton kernel finalized by GC;
  - a captured kernel reading a dummy-batch tensor after capture;
  - staged write-back with contiguous and fragmented page runs.
- **B3:** drop or test `--init-expert-location` for Muse. A test would load a permuted placement and compare outputs
  to the trivial one.
- **B4:** drop SP-in-prefill-graphs and add the hook check, or keep it with a test: SP prefill with graphs on vs off,
  identical outputs.
- **B5:** DFlash split-fc opt-in attribute. The test would cover split vs replicated projection numerics, and weight
  loading.

**Tests the PR needs** (sources in hand):
1. `test/registered/kernels/ops/moe/test_muse_spark_nvfp4_experts.py`: pack, then each build against the Marlin chain
   (fp32-order tolerance) and across builds (bit-identical). Cases from `rig/tests/experts_rows_cases.py`,
   `experts_sanitize_cases.py` and `research/b29/experts_d2_cases.py`: zero-route tokens, one expert taking every route,
   launch boundaries, poisoned tiles.
2. `test/registered/kernels/ops/attention/test_muse_spark_verify_attention.py`: query and new KV rows bit-identical to
   the QK-norm / RoPE / FP8-store chain; output against FA3 within summation order; sliding (lean8s and attn8) and full
   (attn8 and attn8w) plans.
3. `test/registered/unit/eplb/test_swap.py` from `rig/tests/test_eplb_swap.py`:
   - the same swap on every rank;
   - never a swap inside the busiest rank;
   - the gain threshold;
   - `None` means the trivial placement;
   - redundant experts rejected.
4. `test/registered/unit/eplb/`: `recorder_min_tokens` / `should_advance_eplb_counter` count only prefill passes at or
   above the threshold.
5. Config-validation unit tests for the layernorm-SP hook: Marlin requires `--moe-a2a-backend none`; FULL prefill
   backend rejected; DP attention rejected with swap.

## (3) What a maintainer would ask to split out, in merge order
1. **Generic runtime fixes**, each alone, any order, first: (a) pause GC during CUDA-graph capture; (b) keep capture
   inputs alive in the full graph backend; (c) HiCache staged write-back by page runs.
2. **Muse Spark NVFP4 expert kernel for Hopper:**
   - the csrc headers, the op, registry, packing, the gating in `MuseSpark1xFp4Experts`, the env switch, tests;
   - the MoE forward reorder (router first, pre-norm before the join) can ride here.
   - If the reviewer asks, split it in two: token builds first (calls up to 1,024 tokens), the route-row build second.
3. **Muse Spark verify-attention kernel for Hopper:** csrc, op, registry, the attention wiring, env switch, tests.
   Independent of 2.
4. **SM90 GEMM + all-gather projections:** `projection_max_tokens`, `_PROJECTION_SPLIT_CAPABILITIES`, workspace
   reservation, a microbenchmark. Independent.
5. **Layernorm SP with rank-local Marlin experts:** `layernorm_sp.py`, the hook, `--layernorm-sp-min-tokens`, the
   gathered-experts forward, the cookbook update.
6. **DFlash split draft fc:** `dflash.py`, env switch, a test. Independent.
7. **EPLB for Muse Spark:**
   - the swap algorithm, recorder min tokens, changed-layer updates, `logical_to_single_physical_map`;
   - the Muse routing table, `expert_weights` / `routed_experts_weights_of_layer`, the omni hook;
   - `--init-expert-location` if kept.
   - Depends on 2: it moves the packed expert tensors.
