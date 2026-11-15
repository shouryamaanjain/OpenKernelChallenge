# Batch 60 job 2: what route rows v2 adds, and diet item b

**Who measured:** a helper agent (Opus 5.5), with `research/b60/diet/measure.py`. I spot-checked `git apply --check` of
both item-b diffs myself.

**Method:**
- Patches are regenerated as `rig/build_patch.sh` writes them: a scratch index from base 297e54fd, then
  `git diff --cached 297e54fd -- python/sglang`.
- This reproduces patch-W2.diff (396,132 B) and patch-V4.diff (394,139 B) byte for byte.
- Every diff passes:
  - `git apply --check` / `git apply` on a scratch copy, and `git apply --cached --check` on the tree's index;
  - `py_compile`;
  - ruff 0.15.1 format, and ruff check with the pre-commit selection (no new default-rule findings);
  - isort 7.0.0 with the tree's `.isort.cfg`.

## 1. What route rows v2 adds (V)

**wt-j's full patch (V4 + the change, as of 18:08) is 399,882 B: +5,743 B over V4, 118 B under the limit.**

| File | Added |
|---|---|
| `nvfp4_experts.cuh` | +1,761 B |
| `nvfp4_experts_launch.cuh` | +63 B |
| `nvfp4_experts_routes.cuh` | +3,481 B |
| `muse_spark_nvfp4_experts.py` | +438 B |

The four files are already ruff / isort / clang-format clean, so `build_patch.sh` does not change the size.

**The stacked candidate (W2 + route rows v2): 401,875 B, i.e. 1,875 B over.** The four kernel files are byte-identical
between wt-i and V4, so the change applies to wt-i (`routes_v2.frozen.diff`, 42,794 B).

## 2. Item b: remove the Muse rebalancer wiring (only valid when lending replaces the rebalancer)

| Tree | Diff | Patch before -> after | Saved |
|---|---|---|---|
| wt-i (W2) | `diet/b_rebalancer_wt-i.diff` | 396,132 -> 370,846 | 25,286 B |
| wt-j (V4 + routes v2) | `diet/b_rebalancer_wt-j.diff` | 399,882 -> 372,711 | 27,171 B |
| wt-i + routes v2 | `diet/wt-i+routes_v2+b.diff` | 401,875 -> 376,589 | 25,286 B |

**Why W2 saves 1,884 B less:** W2 already contains items a, c3 and c4. In `muse_spark.py` b now removes
`_check_expert_location` (W2's replacement for the static placement), and `exec_.py` goes back to base.

**What goes with it:**
- **Flags:** `--expert-distribution-recorder-min-tokens` goes (`exec_.py:948/950`, `field_order.py:326`).
  `test/registered/unit/server_args/test_server_args.py:168-171` checks the field order; both entries go, so it stays
  consistent (checked statically).
- **`--eplb-algorithm` help** goes back to base.
- **Validation:**
  - the swap-with-DP-attention check (`parallel_hook.py:793-803`) goes;
  - lending's hook that rejects `--enable-eplb` stays.
- **Tree tests:** none exercise swap or EPLB on Muse.

**After b, the rebalancer flags behave like this:**
- `--expert-distribution-recorder-min-tokens`: argparse rejects it (the launch exits).
- `--enable-eplb`, `--expert-balancedness-report-mode` or `--expert-distribution-recorder-mode` on Muse without
  lending: an AssertionError at startup ("ExpertLocationMetadata is required").
- With lending plus `--enable-eplb`: lending's clear ValueError.
- `--eplb-algorithm swap` alone: a silent no-op.
- `--init-expert-location` / `--ep-num-redundant-experts`: silently ignored (W2 raises today).

**Never ship b to a run that passes the EPLB flag array.**
- The array: `--enable-eplb --eplb-algorithm=swap ... --expert-balancedness-report-mode=server_log`.

**Rig references that break or go stale on a b tree:**
- `tests/run_eplb.sh` (called by `tests/validate_tree.sh:12,20`), `tests/run_eplb_soak.sh` and
  `tests/soak_eplb_stop_rule.sh`: fail at startup.
- `tests/test_eplb_swap.py` and `tests/bench_eplb_swap.py`: ImportError (swap.py is deleted).
- `tests/run_place_pair.sh`: the placement is ignored, so the pair is two identical runs.
- `shim/sitecustomize.py:539,547` (`RIG_EPLB_MIN_GAIN_PERMILLE`, `RIG_DUMP_PLACEMENT`): never fire.
- `analysis/apply_placement.py` and `analysis/place_fit.py`: produce files b ignores.

## 3. Other cuts, re-measured on wt-j (in order of safety)

| Item | Saved on wt-j | Note |
|---|---|---|
| c (help text) | 507 B | V4 no longer has the replicated-o_proj flag whose help c shortened |
| c4 (GC wording) | 883 B | |
| c3 (EPLB help) | 322 B | |
| a (static placement) | 1,800 B | a permuted placement then raises an error |
| c2 (env kill switches) | 2,250 B | default path unchanged |
| b (rebalancer) | 27,171 B | lending only |
| e (HiCache run-copy) | 2,081 B | **do not apply:** only valid with the host tier off, and the scored flags set `hicache-size=80` |

**Combinations:**

| Stack | Patch | Headroom |
|---|---|---|
| wt-j + b + c + c4 | 371,084 B | |
| wt-j + b + c + c2 + c4 | 368,834 B | |
| wt-j without b: a + c + c3 + c4 | 396,370 B | 3.6 KB (keeps the env switches) |
| wt-j without b: a + c + c2 + c3 + c4 | 394,120 B | 5.9 KB |
| **stacked (W2 + routes v2) + b** | **376,589 B** | 23.4 KB (`diet/wt-i+routes_v2+b.diff`) |
| stacked + b + c2 | 374,339 B | 25.7 KB |
| stacked without b: + c2 (all that remains of a / c / c2 / c3 / c4 on W2) | 399,625 B | **375 B only** |

**If lending is not adopted, the stacked candidate needs the change itself trimmed** to keep at least 3 KB of
headroom. Candidates:
- condense the new comments in `nvfp4_experts_routes.cuh` (the file adds 3.5 KB, much of it prose);
- shorten the new Python comment on `_MAX_ROWS_PER_LAUNCH`.

A 1-2 KB comment trim plus c2 reaches about 2.5 KB of headroom. Not attempted here; the comment rules forbid deleting
one-liners in comment-only diffs, so it needs a careful pass.
