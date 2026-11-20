# Delta audit: PL9q4 vs PL9q1 (sliced BF16 expert calls in the gathered SP path), final version (17:16 UTC)

I read the code statically and ran CPU-only arithmetic. I did not use the GPU, start servers or run `okc`. Paths are
relative to `wt-pl9q4/python/sglang/`.

**Version audited:** the working tree at 17:16 UTC, with the constant at its submitted value `_SCRATCH_ROWS = 8192`. The
tree holds 4096, the rig value; nothing else changes.

**What changed:** `diff -ru snap-PL9q1/python wt-pl9q4/python` shows one file, `srt/models/muse_spark.py`, plus
`__pycache__`, which is gitignored (`.gitignore:2`):
- `:136-138` adds `_SCRATCH_ROWS` and its comment;
- `:1162-1176`, in `_forward_sp_experts_gathered`, branch `routes.counts is None`:
  - for `MuseSpark1xBf16Experts` only, `step = -(-rows // -(-rows // _SCRATCH_ROWS))`: the fewest even slices of at most
    `_SCRATCH_ROWS` rows;
  - every other experts class gets `step = rows`, one call;
  - `torch.cat` runs only when there are 2 or more slices.

**Stock code:** the stock Triton MoE files are byte-identical to 297e54fd. `git diff --cached --stat 297e54fd` shows
nothing for `triton_utils/`, `fused_moe_triton_kernels.py`, `muse_spark_post_expert_finalize_triton.py` or
`muse_spark_bf16_moe.py`. The sliced calls therefore run stock's own code.

## VERDICT: GO WITH RISKS

There is no BLOCKER.
- **Bit-identical:** every row's output equals the single call's, by the code reading in Q1. The coordinator's bench
  agrees (`bit-identical True` at 3 row counts and 2 routings).
- **Configuration:** with 8192, every slice uses the same tuned configuration as the unsliced call for every shape and
  device table in the tree, and for the default config.
- **Scope:** NVFP4 and INT4 experts are never sliced.
- **Safety:** no collective is added, no state is kept between calls, and nothing hangs.
- **Risks left:** a small time cost (R1) and a possible one-time Triton compile for odd slice lengths (R2).

---

## Findings

### R1. RISK (speed, small): about x1.08 on the BF16 expert stage for 16,384-row parts
- **Not measured:** the bench never ran 2 x 8,192. Composing its uniform-routing rows gives an estimate.
  - One call of 16,384 rows: 6.50 ms (16,221 local routes).
  - Two calls of 8,192 rows: 2 x 3.52 ms = 7.04 ms (8,184 local routes each).
  - Ratio: **x1.08**, about +0.5 ms per BF16 layer per part.
- **Per pass:** layers 0 and 61 in 2 parts of a 32,768-row pass give about +2 ms, roughly 0.2% of prefill time.
- **Other measured ratios:** 2 x 5,464 is x1.10 / x1.13, and 2 x 4,096 is x1.21 / x1.25.
- **Where the time goes:** each extra slice adds three costs.
  - It streams the active local experts' weights again: up to 32 x (64 + 32) MiB = 3 GiB, about 0.65 ms of HBM at
    H200 bandwidth, partly hidden under compute.
  - It pads every active expert's rows to whole 64-row blocks again: about 32 wasted rows per expert, about 1,000 rows
    per slice.
  - It adds a grid tail.
- **Other costs, all minor:**
  - `torch.cat`: one copy of rows x 8 KiB, 128 MiB at 16,384 rows, about 0.05 ms. Its transient memory is +8 KiB per row
    while the slice outputs and the concatenation both live.
  - Host: per slice, `torch.where`, an lru-cached config lookup, `moe_align`, 2 Triton launches, the activation and the
    finalize, about 0.1-0.3 ms. That is far below the GPU time.
  - Energy: about 3 GiB more HBM reads per extra slice. That is negligible next to the expert GEMMs under the power cap.
  - No extra copies: `.contiguous()` on hidden-state row slices is a no-op. The score and id copies total the same bytes
    as PL9q1's single call.
- **Skewed routing:** the bench's skewed set had *fewer* local routes (13,242 at 16,384 rows), so it does not stand for
  the slowest rank. The slowest rank's ratio is unmeasured. If it matters, run `bf16_slice_bench.py --slice 8192` with
  the judge-like skew.

### R2. RISK (low, one request's TTFT): odd slice lengths need a Triton kernel variant that SP passes did not use before
- **Why a variant appears:** `fused_moe_kernel` (`kernels/ops/moe/fused_moe_triton_kernels.py:321-341`) has no
  `do_not_specialize`, so Triton specializes its int arguments on divisibility by 16.
  - `num_valid_tokens = rows x 8` (`:1073`).
  - `EM = rows x 8 + 2080` for BLOCK_SIZE_M 64 (`moe_align_block_size.py`).
  - Both are divisible by 16 if and only if the slice's row count is even.
- **How often:** PL9q1's gathered rows are always multiples of 8. With 8192, 341 of the 3,072 multiples of 8 in
  8,200..32,768 produce an odd slice.
  - 16,400 rows gives 5,467 + 5,467 + 5,466.
  - 20,480 rows gives 6,827 + 6,827 + 6,826, a possible unpipelined pass size on the judge.
  - 16,384-row parts (2 x 8,192) are even.
- **Cost:** the first odd slice in a process JIT-compiles the up and down kernels once, about 1-3 s of one request.
- **Why it may already be paid:** stock compiles the same variant for any eager replicated prefill of odd length in
  1,537..4,095 rows (same config, same constexprs). Those are likely to have happened earlier.
- **Arithmetic:** the hints change vectorization and masking only, not the K-accumulation order, so bits are unaffected.
- **Optional fix:** round `step` up to a multiple of 8 with `ceil_align`, which is already imported (`:116`). The last
  slice can then be at most 7 x (n-1) rows shorter; every other property below still holds. The size margin is 311 B.

### N1. NOTE: the new comment states the wrong scratch figure
- `:136` says "256 KiB of scratch per row". The stock code holds **320 KiB per row** (Q6). The bench agrees: 5.13 GiB at
  16,384 rows, 2.56 GiB at 8,192.
- "Twice the largest row count their Triton configurations are tuned for" matches 8192 (2 x 4096). It contradicts the
  in-tree rig value of 4096, so make sure the submitted file says 8192.

### N2. NOTE: the same-config property depends on the tables, not on code
- It holds because every table for these shapes tops out at key 4096, below the smallest slice (4,100 for multiples of
  8). See Q1.
- 61 of the 390 tables in the tree have keys above 4096, but none for N=4096 bf16. A future table for these shapes with
  keys of 5,120..8,192 or more could give slices a different BLOCK_SIZE than the whole call. The result would still be
  exact BF16, with chunk-size dependence of the same class as stock's chunked prefill, but not bit-equal to the
  unsliced call.

### N3. NOTE: `rows == 0` raises
- With 0 rows, the BF16 rule hits `ZeroDivisionError` at `-(-0 // 0)`, and other classes hit
  `range(0, 0, 0) -> ValueError`.
- It is unreachable. SP needs `num_tokens >= min_tokens` (`layernorm_sp.py:128`, default 4,096 at `muse_spark.py:1448-1454`).
  Shards are padded equal (`layernorm_sp.py:166-171`), and `_forward_experts` returns for 0 rows first (`muse_spark.py:940`).

### N4. NOTE: two non-judge configurations where slicing is pointless or not bit-equal
- **SM100 with a Marlin backend and layernorm SP:** the gathered path turns on (`muse_spark.py:1445-1460`), and BF16
  experts run TRT-LLM (`muse_spark_bf16_moe.py:57-72, 189-210`).
  - Slices pass `tune_max_num_tokens=next_power_of_2(num_tokens)` (`:470`), so their tactics may differ from the whole
    call's.
  - There is no Triton scratch to save there.
- **Hopper without Triton `fused_experts`:** the eager `F.linear` loop (`:409-427`) depends on M through cuBLAS
  heuristics.
- In both cases the arithmetic is exact BF16 and does not crash. Neither is reachable on the judge (H200).

### N5. NOTE: build the patch from the working tree
- The index is stale. `git diff --cached` gives 399,612 B, the 17:09 version, while the working tree gives 399,689 B.
- `rig/build_patch.fixed.sh:17-18` runs `git add -A` first, so it picks up the final file. A bare
  `git diff --cached` would not.

---

## Answers

### Q1 / (a). Bit-identity and configuration: same key, same configuration, same per-row arithmetic

**Key selection**
- `try_get_optimal_moe_config` uses `M = hidden_states.shape[0]` (`fused_moe.py:464, 474-483`). It picks
  `configs[min(keys, |k - M|)]` for up (`fused_moe_triton_config.py:300`) and for down (`:317-319`).
- Sizes involved:
  - A sliced call has more than 8,192 rows.
  - Its slices have 4,096..8,192 rows over all integers, and 4,100..8,192 for multiples of 8, which SP rows always are.
  - Every slice has more than 3,584 rows, past the 3,072 / 4,096 midpoint.
- Wherever the largest key is 4096, both the slices and the whole call select key 4096.

**E values.** BF16 Muse experts require expert TP 1 (`muse_spark.py:638-643`), so N = 4096 always and E = 256 / ep.

| ep | E | Table | Result |
|---|---|---|---|
| 8 (judge) | 32 | `triton_3_7_1/E=32,N=4096,device_name=NVIDIA_H200.json` and `_down` | keys 1..4096; 2048 and 4096 identical: BM64 BN128 BK64 GM8, 4 warps, 3 stages; no `USE_TMA` |
| 16 | 16 | `E=16` H200 up and down | same shape: max key 4096, one config for keys >= 1,537 |
| 32 | 8 | `triton_3_1_0` H100 / H200 / A100 | 2048, 3072 and 4096 differ, but the max key is 4096, so slices and whole calls both take the 4096 entry |
| 1, 2, 4 | 256, 128, 64 | none | default config (`get_default_config`, `:246-260`): depends on M only through `M <= E` (at most 256), so every slice and whole call gets BM64 BN64 BK32 GM8 |

- **Judge lookup:** the judge has triton 3.8.0, with no `E=32` file, so the lookup falls back to 3.7.1 (`:114-140`). The
  judge log `rig/logs/judge-724b81b5.startup.log` confirms this for up and `_down`.
- **Missing down table:** the up configs are reused (`:142-161`).
- **Never differs:** BLOCK_SIZE_M, BLOCK_SIZE_N and BLOCK_SIZE_K are never different between a slice and the whole call,
  for any table or fallback in the tree.

**TMA and padding.** Neither JSON carries `USE_TMA`, so both `up_moe_use_tma` and `down_moe_use_tma` are False
(`fused_moe.py:491-499`). That gives `padded_tokens = 0` and `c_sorted = False` (`:605-610`).

**Per-row arithmetic**
- No split-K: each output element accumulates over K in BK steps (`fused_moe_kernel` `:424-519`).
- `moe_align_block_size` only groups rows into blocks. A row's result does not depend on its tile, its neighbours or M.
- Inactive (-1) blocks write zeros (`:455-478`), and the activation skips their rows (`fused_moe.py:144-147, 809-812`).
- PDL `GDC_EARLY = A.shape[0] <= 512` is False for both GEMMs at all these sizes (`fused_moe_triton_kernels.py:1051-1055`).

**`no_combine`**
- GEMM2 writes `[M, 8, 4096]` straight to the output with `MUL_ROUTED_WEIGHT=False` (`fused_moe.py:612-618, 883-886, 932-933`).
- No combine runs (`:989-990`), so the `num_tokens <= 32` reduce thresholds (`:159-160`) are never reached.
  `fuse_sum_all_reduce` is off (`:634-641`).

**`fused_post_expert_norm_weighted_sum`**
- `_MIN_TOKENS_FOR_FUSED = 32` (`muse_spark_post_expert_finalize_triton.py:7, :87`). No slice is near 32, and calls of
  8,192 rows or fewer are single calls as before.
- The kernel is one program per token with a fixed top-k order (`:27-64`). It takes no M-dependent int arguments and has
  no new variants.
- Zero slots give exact zeros, no NaN.

**Other inputs**
- **Dtypes:** the scores go through `.to(float32).contiguous()`, which keeps the same values (`muse_spark_bf16_moe.py:529`).
- **Input slices:** a row slice of the contiguous gathered input is contiguous. Its offset is a multiple of 8 KiB, so
  pointer-alignment specializations are unchanged.
- **Buffers:** there is no in-place reuse across calls. Every slice allocates fresh outputs (`fused_moe.py:614, 665, 713,
  874`; finalize `:84`), and the list keeps them live until the concatenation.
- **Global state:** none per call. grep finds no recorder, capturer or EPLB hook on this path. `_config` is the tuning
  override.
- **Experts capturer:** it runs once per layer before SP (`muse_spark.py:1034-1042`).

**Remaining difference:** the only one is the Triton divisibility variant for odd slices (R2). It is arithmetic-neutral.

### Q2 / (b). Slices for every row count from 1 to 40,000: all covered
I checked this exhaustively in Python.
- **Coverage:** every row is covered once. Slices are contiguous, in order and non-empty, and `torch.cat` restores row
  order.
- **Slice count:** always `ceil(rows / 8192)`.
- **Small calls:** 8,192 rows or fewer is exactly one call (`slices[0]`, no concatenation).
- **Slice sizes:** at most 8,192. The minimum in a sliced call is 4,096, at rows = 8,193; for multiples of 8 it is 4,100,
  at 8,200.
- **Examples:**

  | Rows | Slices |
  |---|---|
  | 10,928 | 2 x 5,464 |
  | 15,024 | 2 x 7,512 |
  | 16,384 | 2 x 8,192 |
  | 16,392 | 3 x 5,464 |
  | 20,480 | 6,827 + 6,827 + 6,826 |
  | 24,584 | 4 x 6,146 |
  | 32,768 | 4 x 8,192 |

- **Rows are multiples of tp:** gathers are of equal shards (`layernorm_sp.py:499-503`). Padding rows sit at the end, in
  the last slice, and are computed and dropped as in PL9q1 (`:154-171`).
- **Equal leading lengths:** `routes` comes from `_gather_sp_routes` of the same shard as `expert_input`
  (`muse_spark.py:978-988, 1093-1100, 1121-1140, 1159`). Both have shard x tp rows.
- **Always this branch:** BF16 never lends, since that needs `nvfp4_checkpoint` and `use_experts_kernel` (`:1461-1465`),
  so BF16 layers always take this branch in SP.

### Q3. CUDA graphs: no change
- SP never runs under capture with these flags. `runs_sp` needs at least 4,096 rows, and prefill graphs are at most
  2,048 (`muse_spark.py:1520-1523`).
- Even with a lower `--layernorm-sp-min-tokens`, 8,192 rows or fewer is one call over `[0:rows]` views with no new op.
  The captured sequence would be identical.
- `rows` is a static Python int.

### Q4. Other paths: NVFP4 and INT4 are never sliced
- **Class check:** `MuseSpark1xFp4Experts(nn.Module)` (`muse_spark_fp4_moe.py:95`) and
  `MuseSpark1xInt4Experts(FusedMoE)` (`muse_spark_int4_moe.py:13`) are not subclasses of `MuseSpark1xBf16Experts`
  (`muse_spark_bf16_moe.py:91`).
  - The import is at module level (`muse_spark.py:81`).
  - The function has one caller (`:1098`), and `MuseSpark1xMoE` has no subclasses.
- **NVFP4 unchanged:** NVFP4 layers that do not lend get one call with identical views (same pointer, strides and
  offset).
- **BF16 via TRT-LLM on Hopper: never.**
  - `_trtllm_bf16_moe_supported` needs capability major 10 (`muse_spark_bf16_moe.py:61`).
  - `prepare_trtllm_weights` runs at load for every BF16 MoE layer (`muse_spark.py:2084-2090`) and sets `use_triton`
    (`muse_spark_bf16_moe.py:189-195`).
- **Unchanged paths:**
  - decode, verify and non-SP prefill (`muse_spark.py:1047-1069`), since SP is EXTEND only (`layernorm_sp.py:126`);
  - DP attention (`:822-827, 913-931`);
  - lending;
  - megamoe.
- **Slices with no local routes:** all ids are -1, so the "+1 bucket" handles them. GEMM1 and GEMM2 write zeros, the
  activation skips every row, and the finalize gives zeros, which are the same rows the whole call produces.
- **`rows == 0`:** see N3.

### Q5 / (c). Time
See R1. The cost I can identify is:
- weight re-streaming and per-expert block padding per extra slice;
- the concatenation copy and host launches, both negligible;
- a possible one-time JIT compile (R2).

I see no other cost.

### Q6. Memory: 320 KiB per row, not 256
In `_fused_moe_kernel_sequence` with no_combine, N = 8192, H = 4096, top-k 8, bf16:

| Buffer | Location | Per row |
|---|---|---|
| Output | `fused_moe.py:614` | 64 KiB |
| `intermediate_cache1` | `:665` | 128 KiB |
| `intermediate_cache2` | `:713` | 64 KiB |
| `intermediate_cache3` (allocated but unused) | `:874` | 64 KiB |

- **Peak:** `intermediate_cache1` is kept alive by its alias `gemm1_out` (`:665`), so `del intermediate_cache1` at `:872`
  frees nothing. All four buffers are live at the peak: **320 KiB per row**.
- **Bench:** 5.13 GiB at 16,384 rows, 2.56 GiB at 8,192.

**With 8192:**

| Call | Peak |
|---|---|
| Largest call (8,192 rows: unsliced, or a slice) | 2.5 GiB, plus about 0.2 GiB of outputs and concatenation |
| 16,384-row part | 5.0 GiB down to 2.5 GiB |
| 20,480-row unpipelined pass | 6.25 GiB down to 2.08 GiB |
| 32,768-row unpipelined pass | 10 GiB down to 2.5 GiB |

### Q7. Rules
- **Lossless:** the same per-row arithmetic, with no work skipped.
- **`_SCRATCH_ROWS = 8192`:**
  - It is a scratch-capacity bound chosen as 2 x the tables' top key. That is not workload- or load-level-shaped.
  - It applies to any model with these experts on this path.
  - Chunking fused MoE by tokens has precedent upstream (vLLM's fused-MoE `CHUNK_SIZE`).
- **No hang:** no collective is added, and the slice count is the same on every rank.
- **No state kept between calls.**
- **Patch:** **399,689 B** (`git diff 297e54fd -- python/sglang`, working tree; 4096 and 8192 are the same length).
  - That is at most 400,000 B, with **311 B to spare**.
  - The longest added line is **120** characters.
  - No untracked files; `__pycache__` is ignored.

## Not verifiable by reading
- **2 x 8,192 timing:** measured neither on the H100 nor on an H200, and not with judge-like skew.
- **Bit-identity for odd or uneven slices:** I verified it by reasoning only; the bench used even, equal slices. A bench
  run of `--slice 8192 --rows 16400,20480` would close it.
- **Judge peak memory:** whether its reading moves by about 2.5 GiB depends on whether layer 0 / 61 scratch sets the
  reserved peak under PL9q1's pass bound.
- **Compile timing:** whether the odd-length Triton variant is already compiled when the first odd slice comes (R2).

---

## Addendum, Nov 17 ~18:10 UTC: final tree `snap-PL9q4`, rule with `_SCRATCH_ROWS = 4096` and 16-aligned slices

**Scope.** I re-checked only what changed. `diff -ru snap-PL9q1/python snap-PL9q4/python` shows one file,
`srt/models/muse_spark.py`, plus `__pycache__`:
- `:136-138` sets `_SCRATCH_ROWS = 4096`, and its comment now says 320 KiB.
- `:1162-1178` slices only for `MuseSpark1xBf16Experts`:
  - by default `cuts = [0, rows]`;
  - when `rows > 4096`, `step = ceil_align(ceil(rows / ceil(rows / 4096)), 16)` and `cuts = [*range(0, rows, step), rows]`;
  - a single slice is returned without `torch.cat`.
- `ceil_align(x, y) = ceil_div(x, y) * y` (`srt/utils/common.py:4420`).

### VERDICT (final version): GO WITH RISKS. No BLOCKER.
The one risk left is the measured speed cost (R1'). R2 (odd slices) and N3 (`rows == 0`) are resolved.

### (a) Tuned Triton key for slices of 2,033..4,096 rows: same configuration as the whole call on the judge
I checked every M in 2,033..4,096 against `min(keys, |k - M|)` (`fused_moe_triton_config.py:300, 317-319`). The whole
call has M > 4,096 and always selects key 4096.

**E=32, H200** (`triton_3_7_1`, which the judge's triton 3.8.0 falls back to): slices select key 2048 for M <= 3,072
(the tie goes to 2048, which comes first in file order) and key 4096 above.
- The 2048 and 4096 entries are **identical** in both `E=32,N=4096,device_name=NVIDIA_H200.json` and `..._down.json`:
  `{BLOCK_SIZE_M 64, BLOCK_SIZE_N 128, BLOCK_SIZE_K 64, GROUP_SIZE_M 8, num_warps 4, num_stages 3}`, compared as JSON
  dicts. Neither has `USE_TMA`.
- Key 1024 needs M <= 1,536, so it is **never** selected: the smallest slice is 2,033, or 2,040 for multiples of 8.

**Other E values**

| E | ep | Table | Result |
|---|---|---|---|
| 16 | 16 | H200 up and down | same: 2048 = 4096 |
| 64, 128, 256 | 4, 2, 1 | none | default config, whose only M switch is `M <= E`: the same for all slices |
| 8 | 32 | `triton_3_1_0` H100 / H200 | 2048, 3072 and 4096 **differ**: a slice can run another BLOCK_SIZE than the whole call |
| 8 | 32 | `triton_3_1_0` A100 | same |

- The E=8 difference is still exact BF16, and the same class as stock's own chunk-size dependence. It is not lossy, and
  not the judge (ep 8, E=32). That makes it NOTE N2', which supersedes N2.

### (b) Size thresholds between 2,033 and 4,096 rows: none that a slice crosses
| Threshold | Where | Why no slice crosses it |
|---|---|---|
| Finalize `_MIN_TOKENS_FOR_FUSED = 32` | `muse_spark_post_expert_finalize_triton.py:7, 87` | slices are at least 2,033 rows |
| PDL `GDC_EARLY = A.shape[0] <= 512` | `fused_moe_triton_kernels.py:1051-1055` | GEMM1 has at least 2,033 rows, GEMM2 at least 16,264 |
| `moe_sum_reduce` / torch.compile reduce at `num_tokens <= 32` | `fused_moe.py:159-160, 989` | not on this path (`no_combine`) |
| `moe_align_block_size` small paths: `numel < E+1`, and `numel <= SMALL_NUMEL_LIMIT` with `E+1 > 64` | `moe_align_block_size.py` | numel is at least 16,264 and E+1 = 33. They would only reorder rows anyway |
| Activation (`kernels/ops/activation/activation.py:94-185, 228-247`) | | has no size branch; it is elementwise |
| `fused_experts` | | no token chunking (no `CHUNK_SIZE`) |
| Triton divisibility specialization (old R2) | | every slice is even, see below |

On the divisibility specialization: `step` is a multiple of 16, and the last slice is `rows - k * step`, which is even
whenever rows is (rows = shard x tp). So `num_valid_tokens = slice x 8` and `EM = slice x 8 + 2080` are divisible by
16, the same specialization as PL9q1's SP calls. **R2 is resolved**: there are 0 odd slices among multiples of 8 up to
40,000.

### (c) Coverage for every row count from 0 to 40,000 (exhaustive, Python)
- `rows == 0` gives one call on empty views, as in PL9q1. **N3 is resolved.**
- 1..4,096 rows give one call, with no `torch.cat`.
- Above 4,096:
  - slices are contiguous, in order, non-empty and cover each row once;
  - the slice count is exactly `ceil(rows / 4096)`;
  - every non-last slice is a multiple of 16, and the largest slice is 4,096;
  - the smallest slice is 2,033 (at 4,097 rows), or 2,040 for multiples of 8 (4,104 = 2,064 + 2,040).
- Examples:

  | Rows | Slices |
  |---|---|
  | 10,928 | 3,648 / 3,648 / 3,632 |
  | 15,024 | 3 x 3,760 + 3,744 |
  | 16,384 | 4 x 4,096 |
  | 32,768 | 8 x 4,096 |
  | 32,776 | 8 x 3,648 + 3,592 |

- **CUDA graphs:** with at most 4,096 rows there is a single call, and the capture is unchanged.

### R1' (RISK, speed, measured): x1.21 to x1.38 on the two BF16 layers
From `rig/logs/bf16-slice-4096f.out` (H100, H200 table forced, uniform routing):

| Rows | Slices | One call | Sliced | Ratio |
|---|---|---|---|---|
| 16,384 | 4 x 4,096 | 6.53 ms | 8.32 ms | x1.28 |
| 15,016 | 4 x 3,760 | | | x1.28 |
| 10,928 | 3 x 3,648 | | | x1.28 |
| 8,192 | 2 x 4,096 | | | x1.21 |
| 6,000 | 2 x 3,008 | | | x1.38 |

- That is about +1.8 ms per BF16 layer per 16,384-row part, or **about +7 ms per 32,768-row pass** (2 parts x 2 layers).
  It is under 1% of prefill.
- The coordinator traded this for the pass-bound memory headroom it measured.
- The cause is as in R1: each slice streams the weights again and pads blocks again.
- Peak memory: 5.13 GiB down to 1.47 GiB at 16,384 rows.
- Unmeasured: H200 timings and judge-like skew.

### Evidence checked
- **Bench:** `bf16-slice-4096f.out` reports `bit-identical True` for 4 x 4,096, 4 x 3,760, 3 x 3,648, 2 x 4,096 and
  2 x 3,008. Those sizes cover both the key-2048 and the key-4096 slices.
- **In-server checks:** I counted **48 of 48** `BF16 slice check ... equal True`:
  - 18 in `rig/logs/varied-snap-PL9q4-sub/server.log`;
  - 30 in `rig/logs/varied-snap-PL9q4h-tq4h/server.log`;
  - rows 4,620..12,288, including uneven last slices.
- The check is a rig shim and is not in the submitted tree.

### (d) Patch facts: all confirmed
- `/tmp/patch-PL9q4.diff` is **399,749 B** (at most 400,000; 251 B to spare). Its sha256 starts with
  **3662900bb8d83ae0**.
- I applied it in memory to `git show 297e54fd:<path>` for all **31 files**. Every hunk's context matched at its stated
  line, which is stricter than `git apply`. The result equals `snap-PL9q4` **byte for byte** for all 31.
- No other file under `snap-PL9q4/python/sglang` differs from 297e54fd. The 6 gguf symlinks have the same targets, and
  no base file is missing.
- The patch has no renames, binary changes or `model_loader` paths. Every path is under `python/sglang/`, every added
  line is ASCII, and the longest added line is 120 characters.
- The scratch script for this check lives outside the project, at `/tmp/audit-pl9q4-scripts/verify_patch.py`.
