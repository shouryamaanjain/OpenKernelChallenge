# Wave-aware sub-block sizes for the pipelined qkv GEMM (Batch 43, job 2)

**Answer: the wave model does not reproduce your eight rows, so I stop short of model-based sizing.** Part 1 is the
evidence. Part 2 is simple pipeline arithmetic on your measured factors, with no wave model involved. Part 3 lists the
settings to time.

**Files:** `wave_model.py`, `wave_model.log`.

## 1. The model test (M: tiles and grids read from `rig/prof/pf1.sqlite`)
**What the GEMM kernels look like:**

| GEMM | Rows | Kernel |
|---|---|---|
| qkv | 16,384 | `nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN` |
| qkv | 8,738 | `..._256x128_64x4_1x2_h_bz_coopA_TNT` |
| o_proj | 16,384 and 8,738 | 192x192 |

- All are persistent: grid (2, 66) = 132 CTAs of 384 threads, 213 KB shared memory.
- They use **168 registers, i.e. 64,512 of an SM's 65,536**. An SM holding one 640-thread block therefore cannot host a
  GEMM CTA at all.
- **2,048 / 4,096-row kernel choices are unknown** (no capture at those sizes); both tiles were tried.

**Two textbook persistent schedules, against your table** (best tile per row; max error over the four held counts):

| Row | Dynamic `ceil(tiles / (132 - k))` | Static shares, late CTAs after a share | Measured |
|---|---|---|---|
| qkv 16,384 | 1.12 / 1.12 / 1.25 / 1.38 (err 0.17) | 1.75-2.00 (err 0.63) | 1.21 / 1.29 / 1.29 / 1.37 |
| qkv 8,192 | 1.25 / 1.25 / 1.25 / 1.50 (err 0.20) | 1.60 (err 0.17, 256x128) | 1.45 / 1.44 / 1.43 / 1.61 |
| qkv 4,096 | 1.50 (err 0.36) | 2.00 (err 0.16) | 1.85 |
| qkv 2,048 | 2.00 (err 0.15) | 2.00 (err 0.15) | 1.85 |
| o_proj 16,384 / 8,192 / 4,096 / 2,048 | err 0.09 / 0.25 / 0.30 / 0.57 | err 0.80 / 0.63 / 0.39 / 0.08 | |

- Dynamic fits large GEMMs; static fits the 1-2-tiles-per-CTA ones. Neither fits all rows, and **neither reproduces
  the near-independence from the number of held blocks**.
- So something beyond wave quantization is at work: the persistent grid's blocked CTAs launching late, 2-SM cluster
  pairing, or the stand-in's own traffic. These kernels' scheduler is not documented.
- **(a) "Which row counts leave whole waves" therefore has no trustworthy answer from a model.** It needs the sweep in
  part 3.

## 2. What your measured factors say, without a wave model (E: interpolated between your four sizes)
**Assumptions:**
- sub-gathers run back to back on the side stream, at `t = 0.0217 + 0.002536 ms/MiB` (Batch 38; 16 KiB per row);
- sub-GEMM p starts after gather p and GEMM p-1;
- while any gather runs, a sub-GEMM progresses at 1 / s(rows) (your 16-block column), otherwise at full speed.

| qkv side, 16,384 rows | Time per layer |
|---|---|
| unsplit (gather + GEMM) | 1.459 ms |
| 4 equal (your P = 4) | 1.294 ms (your 1.28 estimate) |
| 2 equal | 1.258 ms |
| best uneven, e.g. `[2048, 5120, 9216]` or `[1024, 2048, 5120, 8192]` | about 1.20 ms |

**(b) An uneven split** (small first block, large last GEMM after the transfers) beats four equal parts by about
0.09 ms per layer, or two equal parts by about 0.05 ms. That is about 3.5-5.5 ms per 16K chunk, **+0.35..+0.55%
score** (Batch 37 conversion).

**Caveats:**
- This rests on interpolated slowdowns for unmeasured sizes (1K, 3K, 5K, 9K rows).
- It needs the block-cyclic layout generalised to unequal sub-blocks: today `_sp_parts` splits every shard into equal
  parts. That is a layout change, not a tuning knob.
- The o_proj side would want the mirror image: large first, small last, so the final reduce-scatter is short.

## 3. (c) What to time with `gemm_under_hold.py` (16 held blocks)
1. **A row sweep of the qkv GEMM** at 16 held blocks: 1,024..16,384 rows in steps of 512, alone and held. Repeat at
   rows = 192 x 12 x {1..8} (whole 192x192 tile counts per CTA). It also shows which cuBLAS kernel each size gets
   (`nsys` once). This answers (a) directly and replaces the model.
2. **Back-to-back sequences, measured end to end:** four 4,096s; two 8,192s; `[2048, 5120, 9216]`. Run each as a
   sequence on the main stream, with a hold covering the first N-1 GEMMs only (the hold's length set to the
   gathers' summed time from Batch 38). If the uneven case is not at least 0.05 ms under two equal parts, drop the
   idea: the layout change is not worth less.
3. **The same sequence with the hold blocks replaced by one real 64 MiB NCCL all-gather per part** (4-rank rig,
   functional speed only). This checks whether the stand-in over- or under-states NCCL's interference: your note
   allows for the judge's NCCL disturbing less.
