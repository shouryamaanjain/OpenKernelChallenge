# Batch 57 job 1: size diet for patch-W (399,155 B, sha dd2e6f1f30e9ac98; tree snap-W1)

**Method** (`diet/measure.py`, log `diet/measure.log`; CPU), as in Batch 35:
- Every item edits copies of snap-W1's files.
- Edited Python is formatted with the pinned ruff 0.15.1 (repo defaults) and byte-compiled.
- Each file's section of the patch is regenerated against 297e54fd with `git diff -U3`. All 15 regenerated sections
  were first checked equal to patch-W's, byte for byte.
- Each item is written as `diet/<item>.diff` against snap-W1 and checked to apply (`git apply` on a copy) and to
  reproduce the edited files.
- The combinations are checked by applying the diffs in order to one copy: no conflicts, every stacked file ruff-clean
  and byte-compiled. They are measured by regenerating the whole patch.

**Formatting slack (d): none** (V). All 32 Python files of the patch are ruff-format clean, and all 8 .cuh are
clang-format 20.1.7 clean (the pre-commit pins).

## Items
| Item | Bytes saved | Files | Runs under tonight's flag sets? | Judge behaviour |
|---|---|---|---|---|
| **a** Muse static placement (`--init-expert-location`), with the mandatory identity check | **1,799** | muse_spark.py | no flag set passes `--init-expert-location`; `_check_expert_location` runs at init and returns (metadata trivial) | unchanged by construction; a permuted placement now raises instead of loading |
| **b** everything only the online rebalancer needs on Muse (supersedes a; **only with lending**) | **27,170** | muse_spark.py, muse_spark_omni.py, muse_spark_fp4_moe.py (`expert_weights`), swap.py (deleted), eplb_algorithms/__init__.py, eplb_manager.py, expert_distribution.py, expert_location.py, parallel_hook.py, exec_.py, field_order.py | see note b | identical by construction for every lending flag set (lending refuses `--enable-eplb`); see note b |
| **c** help text of the four SP flags (`--enable-layernorm-sp`, `--layernorm-sp-min-tokens`, `--layernorm-sp-replicate-o-proj`, `--layernorm-sp-lend-experts`) | **674** | fields/parallel.py | help only | unchanged |
| **c2** the three env kill switches the judge cannot set (`SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL`, `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION`, `SGLANG_OPT_DFLASH_SPLIT_FC`, all default True) | **2,250** | environ.py (section gone), muse_spark_fp4_moe.py, muse_spark.py, dflash.py | their True branch runs today; the False branch is unreachable on the judge (launch flags cannot set env). The rig uses shims, not these envs (V: grep) | unchanged by construction. Cost: users lose a one-env kill switch, which a maintainer may want back in a real PR |
| **c3** EPLB help text (`--eplb-algorithm`, `--expert-distribution-recorder-min-tokens`); only without b | **322** | fields/exec_.py | help only | unchanged |
| **c4** GC wording back to base: `--enable-cudagraph-gc` help and `freeze_gc` docstring (the code change stays; its comment carries the fact) | **883** | fields/exec_.py, base_cuda_graph_runner.py | help / docstring only | unchanged |
| **e** the HiCache run-copy backport (`staged_write_back.cuh`); **only together with `--no enable-hierarchical-cache`** | **2,081** | staged_write_back.cuh (section gone) | **live** with the tier on: it is the fix for the per-token copy stall. Dead only with the tier off (Batch 56) | unchanged only if the tier is off |

## Combinations (exact, regenerated whole)
| Set | Saved | patch-W after | Headroom under 400,000 B |
|---|---|---|---|
| **Unconditional: a + c + c2 + c3 + c4** | **5,928 B** | 393,227 | **6,773 B** (target 6 KB met) |
| **Lending adopted: b + c + c2 + c4** | **31,214 B** | 367,941 | **32,059 B** |
| Lending adopted and the host tier dropped: b + c + c2 + c4 + e | 33,295 B | 365,860 | 34,140 B |

**Without c2** (to keep the kill switches): unconditional 3,678 B saved (headroom 4.5 KB); with lending 28,964 B.

## Note b: what the rebalancer diet removes and why it is safe for W
**The pieces:**
- **Algorithm and its plumbing:** the movement-aware `swap` algorithm (+ enum, dispatch, DP-attention check); the
  layer-subset chunking in `eplb_manager`; the large-prefill-only recorder (`expert_distribution.py`,
  `--expert-distribution-recorder-min-tokens`); `logical_to_single_physical_map` and the placement in force passed to
  the algorithm (`expert_location.py`).
- **In Muse:**
  - `get_model_config_for_expert_location` (text and omni), `routed_experts_weights_of_layer`,
    `MuseSpark1xFp4Experts.expert_weights`;
  - the routing table (`_logical_to_physical_experts`, `set_local_expert_mapping`, the capturer's
    physical-to-logical map);
  - `_record_expert_load` and its two call sites;
  - the static placement.
- After b, Muse is back to base for EPLB:
  - no expert-location metadata is built for it;
  - `--init-expert-location` is ignored, as in base;
  - `--enable-eplb` is rejected with lending (unchanged hook), and without lending it behaves as base Muse did.

**What a lending flag set executes today in these pieces** (V, by reading):
- At startup the trivial `ExpertLocationMetadata` is built (Muse has `get_model_config_for_expert_location`), and
  `_static_expert_placement` / `_logical_to_physical_experts` return None.
- Per MoE forward:
  - `_record_expert_load` calls the no-op recorder (no `--expert-distribution-recorder-mode`);
  - the routing op gets `set_local_expert_mapping(None)`;
  - the capturer branch tests `is not None`.
- So b removes code that W's flag sets run only as no-ops or as trivial startup metadata. Nothing in the W tree reads
  the metadata for Muse besides the removed lines (V: grep for `get_global_expert_location_metadata`).
- **Outputs must stay bit-identical.**

**Apply b only to a lending tree.** Without lending, the tree is R + the rebalancer, which needs all
of it. Then use the unconditional set.

## What to re-validate on the rig, per item (existing scripts)
- **a:**
  - `tests/validate_tree.sh NAME`: tree pair, smoke, the EPLB equivalence step (run_eplb.sh, rebalancer still
    present), soak, memcheck;
  - plus one launch with a permuted `--init-expert-location` file: it must fail at startup with "Muse Spark does not
    support --init-expert-location."
- **b:**
  - `tests/run_sp_tree_pair.sh 4 -e128-real snap-W1 snap-W1+diet` with both flags (`REUSE_A` allowed): hidden_diff
    must be 0.00e+00 on every dump;
  - `tests/run_tree_pair.sh 1 -rank32 snap-W1 snap-W1+diet`: greedy tokens identical;
  - `tests/real16k_check.sh`, `tests/lending_real_pair.sh` / `lending_scales_check.sh`, `tests/oproj_real_check.sh`;
  - the 4-rank soak (`run_verify_attn.sh` with both flags).
  - Skip validate_tree's EPLB step: EPLB is no longer supported on Muse.
  - Startup log: `max_total_num_tokens` equal to W1's.
- **c, c3, c4:** byte-compiled here; `python -m sglang.launch_server --help` renders. No run needed.
- **c2:** covered by b's bit-identical pair, or by a TP1 tree pair if applied without b.
- **e:** only with the tier off; `research/b56/hicache_ab.sh <tree> "off"` on the dieted tree.
- **Device code:** untouched by a, b, c, c2-c4. e reverts a .cuh that the tier-off server never loads.

## Dead code checked and kept (c, "later work made dead")
- **SP inside prefill graphs** (`eager_on_graph` stubs). Tonight's flag sets keep SP out of graphs
  (`--cuda-graph-max-bs-prefill 2048` < 4,096). But the wrappers are on the call path of every eager SP collective
  (pass-through outside capture), and removal needs a new startup check (Batch 35 B). It touches live code, so it is
  not taken.
- **The pipelined o_proj reduce-scatter** under `--layernorm-sp-replicate-o-proj`. Dead for W's both-flags set, but it
  is W's own fallback without the flag, and R / S2's path. Kept.
- **Duplicated helpers:** none found. `projection_max_tokens` replaced the inline bounds, and `qk_norm_triton_config`
  is a rename the verify op needs.
- **Comments:** the added comment / docstring lines (about 67 KB in all, 18 KB in `nvfp4_experts.cuh`) were read.
  - The multi-line blocks state constraints, layouts and measured choices the comment rule says to keep.
  - None is a plain restatement worth deleting.
  - Trimming them is possible but would cost reviewability; not proposed.
