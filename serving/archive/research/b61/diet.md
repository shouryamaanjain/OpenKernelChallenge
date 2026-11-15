# Batch 61 job 3: the size table for route rows v2 as of 20:10 UTC

**Who and how:** a helper agent (Opus 5.5), with the Batch 60 method. Patches are regenerated as `rig/build_patch.sh`
writes them; this reproduces patch-V4 (394,139 B) and patch-W2 (396,132 B) byte for byte.

**Every diff passes:**
- `git apply --check` / `git apply` on a scratch copy, and `--cached --check` on the index;
- `py_compile`;
- ruff 0.15.1 format, and ruff check (pre-commit selection, no new default-rule findings);
- isort 7.0.0;
- clang-format 20.1.7 on changed `.cuh` files.

**The freeze:** wt-j's uncommitted change at 20:10:26 UTC, 48,698 B, sha256 be37f495... (stable from 20:08:51 to 20:11:10).
- `nvfp4_experts_routes.cuh` was last modified at 20:02:57.
- The four files are already format-clean, so `build_patch.sh` would not change the size.

**wt-j's full patch: 401,950 B, i.e. 1,950 B over, not the logged 400,510 B.** The difference (1,440 B) matches a
measurement taken before the 20:03 rewrite of the routes file.

The change adds +7,811 B over V4:

| File | Added |
|---|---|
| `nvfp4_experts_routes.cuh` | +5,566 B |
| `nvfp4_experts.cuh` | +1,719 B |
| `muse_spark_nvfp4_experts.py` | +607 B |
| `nvfp4_experts_launch.cuh` | -81 B |

## Table (limit 400,000 B)

| Combination | Patch | Margin | Diff in `research/b61/diet/` |
|---|---|---|---|
| wt-j alone | 401,950 | **over by 1,950** | `wt-j.uncommitted.frozen.diff` |
| wt-j + a + c + c3 + c4 | 398,438 | 1,562 | `wt-j-full+a-c-c3-c4.diff` |
| wt-j + a + c + c2 + c3 + c4 | 396,188 | **3,812** | `wt-j-full+a-c-c2-c3-c4.diff` |
| wt-j + b | 374,779 | 25,221 | `b_rebalancer_wt-j.diff` |
| wt-j + b + c + c4 | 373,152 | 26,848 | `wt-j-full+b-c-c4.diff` |
| wt-j + b + c + c2 + c4 | 370,902 | 29,098 | `wt-j-full+b-c-c2-c4.diff` |
| W2 + change | 403,943 | **over by 3,943** | `wt-i+routes.diff` |
| W2 + change + b | 378,657 | **21,343** | `wt-i+routes+b.diff` |
| W2 + change + c2 (all that is left without b) | 401,693 | **over by 1,693** | `wt-i+routes+c2.diff` |
| W2 + change + b + c2 | 376,407 | 23,593 | `wt-i+routes+b-c2.diff` |

**Single items on wt-j:** a 1,800, c 507, c2 2,250, c3 322, c4 883, b 27,171. Item b saves 25,286 on W2.

**W2 + change is 5,505 B larger than wt-j's** because of the replicated o_proj that W2 carries:

| File | Extra bytes |
|---|---|
| `layernorm_sp.py` | +2,265 |
| `muse_spark.py` | +1,963 |
| `layernorm_sp_hook.py` | +975 |
| `fields/parallel.py` | +264 |
| `field_order.py` | +38 |

## What fits
- **With lending (item b): every stack fits with 21-29 KB to spare.**
  - Use `wt-i+routes+b.diff` for W2 + route rows v2 + b.
  - b still must never meet the EPLB flag array (Batch 60).
- **Without lending:**
  - wt-j fits only with a + c + c2 + c3 + c4 (3.8 KB to spare). Keeping the env kill switches (no c2) leaves 1.6 KB.
  - **W2 + the change does not fit at all.** The change itself must lose about 4-6 KB. The routes file alone adds
    5.6 KB, much of it explanatory prose that a careful comment pass can condense: multi-line blocks only, per the tree's
    comment rules.
- **Stale:** Batch 60's `routes_v2.frozen.diff` and `wt-i+routes_v2*.diff` carry the old layout. Use the new
  `wt-i+routes*.diff`. Batch 60's wt-j item diffs and both `b_rebalancer_*.diff` are unchanged and still apply.
