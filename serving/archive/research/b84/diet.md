# b84: comment diet of patch-PL6b-untrimmed

Diff `git diff --cached 297e54fd -- python/sglang` in `/home/ubuntu/okc-work/serving/wt-diet` (everything staged):

| | bytes |
|---|---|
| before (patch-PL6b-untrimmed applied) | 402,043 |
| after | **387,648** |
| saved | **14,395** (floor 14,000 met; 1,605 short of the 16,000 target, see "Gap") |

Result diff: `research/b84/patch-diet.diff`.

## Proof that no code changed

- Every edited `.cuh`: `rig/tools/code_equal.py orig new` prints `same code` (lines below).
- Every edited `.py`: `research/b84/tools/py_equal.py` (ast.dump with module / class / function docstrings removed;
  comments never reach the AST) prints `same code`, and `python3 -m py_compile` passes.
- Only the 10 allowed files changed: the staged tree was compared with a clean `git apply --cached` of the untrimmed
  patch onto 297e54f in a temporary index; `git diff --stat` lists exactly these 10 files. Nothing else is staged
  (no `__pycache__`).
- `research/b84/tools/lint.py`: ASCII only, no trailing whitespace, no line over 400; every new `.cuh` line fits the
  JIT `.clang-format` ColumnLimit of 120.
- The applier (`tools/apply_spec.py`) only replaces line ranges of the originals. It refuses a range holding a code
  line unless the entry is marked `@@!` (used only for Python docstrings, which py_equal then vouches for). It also
  refuses to drop a tooling directive (`clang-format off/on`, `NOLINT`, `noqa`). The `clang-format off` line at
  nvfp4_experts_ptx.cuh:165 is kept.

## Per file

Originals: `research/b84/orig/muse_spark/*.cuh` and `research/b84/orig/py/*.py`.

| file | file bytes before -> after | diff bytes before -> after | checker |
|---|---|---|---|
| muse_spark/nvfp4_experts.cuh | 97,937 -> 91,278 | 100,482 -> 93,753 (-6,729) | `same code: .../nvfp4_experts.cuh (97937 B) vs .../nvfp4_experts.cuh (91278 B)` |
| muse_spark/verify_attention.cuh | 82,119 -> 79,081 | 84,399 -> 81,326 (-3,073) | `same code: ... (82119 B) vs ... (79081 B)` |
| muse_spark/expert_lending.cuh | 15,359 -> 13,570 | 15,990 -> 14,165 (-1,825) | `same code: ... (15359 B) vs ... (13570 B)` |
| muse_spark/nvfp4_experts_launch.cuh | 12,900 -> 11,844 | 13,463 -> 12,389 (-1,074) | `same code: ... (12900 B) vs ... (11844 B)` |
| muse_spark/nvfp4_experts_ptx.cuh | 18,074 -> 17,683 | 18,712 -> 18,316 (-396) | `same code: ... (18074 B) vs ... (17683 B)` |
| muse_spark/nvfp4_experts_routes.cuh | 10,785 -> 10,676 | 11,326 -> 11,216 (-110) | `same code: ... (10785 B) vs ... (10676 B)` |
| ops/moe/muse_spark_nvfp4_experts.py | 15,049 -> 14,529 | 15,678 -> 15,148 (-530) | `same code` (ast), py_compile ok |
| ops/attention/muse_spark_verify_attention.py | 9,230 -> 8,959 | 9,786 -> 9,511 (-275) | `same code` (ast), py_compile ok |
| srt/layers/muse_spark/muse_spark_expert_lending.py | 14,300 -> 13,927 | 14,943 -> 14,562 (-381) | `same code` (ast), py_compile ok |
| ops/moe/muse_spark_expert_lending.py | 3,826 -> 3,825 | 4,207 -> 4,205 (-2) | `same code` (ast), py_compile ok |

Full checker output: `research/b84/reports/final_run.log`. Per-edit table (original range, bytes before / after,
first original line): `research/b84/reports/<file>.tsv`.

## Policy followed

`.claude/rules/comment-style.md`: a comment-only diff condenses or removes multi-line prose blocks, and does not touch
one-line comments. All 101 edits are multi-line blocks or docstrings, with one exception: the four one-line section
banners of verify_attention.cuh (L103, L338, L617, L964). There the 64-dash run became `// ----`, the file's own
sub-banner style, and the labels were kept. Condensing kept the one fact that cannot be recovered from the code.
Where the C++ and the Python op documented the same contract twice, the C++ copy now points to the Python docstring,
which stays complete.

## 15 largest removals / condensations (original file:line, what it said)

1. verify_attention.cuh:1863-1880 (1537 -> 542 B): the `\param` list of `muse_spark_verify_attention_forward`, with
   the shape / dtype of all 18 arguments. Kept: brief, cos/sin half layout, page_table read bound, workspaces zero at
   first use, kernel ids, num_clusters, norm_lanes. Shapes now point to the Python op docstring (and TensorMatcher
   checks them).
2. expert_lending.cuh:158-172 (1054 -> 230): the `\param` list of `muse_spark_borrowed_rows_pack_kernel`, including
   the output layouts of rows / packed_ids / packed_weights. Kept the one-writer-per-slot invariant; the layouts are
   in Python `pack_borrowed_rows`.
3. verify_attention.cuh:1-14 (1297 -> 565): the file header's step-by-step FA3 exactness chain (S, running max,
   offset 8, row sum, e4m3 P, split partials, O*rcp(l) to bf16, norm-gate), the kernel roster, and the grid
   (C, K*Hkv/2*B) with producer / consumer warpgroups.
4. nvfp4_experts_launch.cuh:195-205 (790 -> 237): the `\param` list of `muse_spark_nvfp4_experts_forward`, including
   `replica_table [33] ... names rows of the banks past the first 32`.
5. nvfp4_experts_launch.cuh:114-124 (802 -> 332): the same for `muse_spark_nvfp4_experts_route_rows_forward`.
6. nvfp4_experts.cuh:79-82 (457 -> 106): the W stage layout of wide units (65-128 tokens, half the m-tiles), and why
   route-row builds use 16-m-tile units instead (half the token-tile reads, same wgmma).
7. nvfp4_experts.cuh:1801-1804 (463 -> 121): combine(): token-to-CTA and feature-to-warp mapping, why its loops stay
   rolled, and what route-row launches prefetch (the next token's z, weights and row list).
8. nvfp4_experts.cuh:307-310 (451 -> 114): replica_moves: the table encoding (kept), the move rule and the "every
   rank reads the same table, so all agree" invariant (now: "the Python op documents the move rule"), and "run by all
   lanes".
9. nvfp4_experts.cuh:152-155 (438 -> 119): measured stage cycles behind WC80..WC128 (wide: 920 at 96 and 1088 at 128
   tokens; route rows: 1634 / 1875 / 2098), with 80 / 112 picked by hand.
10. nvfp4_experts.cuh:1281-1284 (411 -> 115): how the W epilogues stay rolled (two quads per iteration, register
    shift), and that W13 builds a whole W2 token-tile stage in shared memory and copies it out with 16-B stores.
11. nvfp4_experts.cuh:421-423 (346 -> 118): cta_range: the snake formula i = rG + (r even ? b : G-1-b), and the
    per-CTA W cost from a difference array.
12. nvfp4_experts.cuh:53-55 (333 -> 120): a route-row launch's rows hold exactly tokens
    [launch_tokens[l], launch_tokens[l+1]), in token order within an expert (still stated in nvfp4_experts_routes.cuh).
13. nvfp4_experts.cuh:358-360 (328 -> 117): W13 staging: a 16-m-tile unit stages a whole W2 stage and a wide unit
    half of one; the tile extends past the partial sums (32 KB against 16 KB at 128 tokens).
14. expert_lending.cuh:122-130 (438 -> 228): the `\param` list of the count kernel.
15. nvfp4_experts.cuh:1752-1754 (326 -> 120): stage_token's out-parameters (row = row_entry, -1 past the local
    routes; topw = this lane's routing weight; token builds: the token's first row).

To restore any of these, delete its entry from `research/b84/spec/<file>.spec` and run `research/b84/tools/run.sh`.
run.sh regenerates the 10 files from `orig/` plus the specs, re-runs every checker, restages, and prints the size.

## Unsure, left alone

- About 17 KB of one-line and trailing comments in nvfp4_experts.cuh and verify_attention.cuh: Sched / Params / Desc
  field docs, encodings (Desc.kind, +64 W-expert marks, NEXP + 1 + k slots), ordering constraints and measured
  constants. The rule forbids touching them in a comment-only diff, and most of them are the only statement of their
  fact.
- nvfp4_experts_routes.cuh's kernel-step comments: they are the only record that token_launch / token_rows hold
  intermediate values between the five layout kernels.
- nvfp4_experts_ptx.cuh:22-23 (why relaxed mbarrier arrives are safe), :125-126 (the measured .ca benefit), the
  wgmma / bdesc / scale2 layout notes.
- expert_lending.cuh:25-27 (kMaxLent / kMaxBorrowed origin and the Python mirror) and the `Loans` brief.
- Python op docstrings (`muse_spark_nvfp4_experts`, `pack_muse_spark_nvfp4_experts`, `_pack_matrix`,
  `pack_borrowed_rows`, `mask_lent_routes`, `route_histogram`, `muse_spark_verify_attention`, the plan functions):
  kept whole, because the C++ docs now point to them as the single home of the shape contracts.
- Restored on review because the first cut lost a fact: "interleaved" RoPE (verify stock_qk), 16,384 = the largest
  default `--chunked-prefill-size`, LAUNCH_FILL_ROWS's meaning, and "nothing is fitted and no placement changes"
  (lending module docstring).

## Gap to 16,000

The remaining multi-line comments (about 8 KB) are cross-kernel contracts. The other 1.6 KB could only come from
one-line comments. Trimming only their restating parentheticals (for example "(no unrolled loops, two divisions)",
"(this code runs cold from DRAM the first time)", the duplicate staging-tile note in run_wide) yields an estimated
0.5-0.7 KB. Reaching 16 KB would mean deleting field docs or constraints. Say if you want that one-liner pass anyway.
