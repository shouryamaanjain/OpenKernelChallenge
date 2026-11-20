# muse_bf16_proj

## 1. The problem

Five dense projections of one Muse Spark decoder layer (TP8 shard), timed one at a time on an H200 against SGLang's
kernels: `qkv_gate` (BF16 [2304, 8192]), `o` (BF16 [8192, 1024]), `pooler` (BF16 [4096, 8192]), `unpooler`
(BF16 [8192, 4096]) and `router` (FP32 [256, 8192]), each at the token counts of six loads: decode with 1 / 16 / 32
sequences (m = 1 / 16 / 32) and 8-token verify with 1 / 16 / 32 sequences (m = 8 / 128 / 256). Every timed call is a
CUDA-graph replay with a cold L2. A load's time is the weighted sum of its shapes' times, and the score is the geometric mean over the six loads of
SGLang's load time over ours. Weights may be repacked and
compressed losslessly in `prepare()` but must keep their precision. At m <= 32 the problem is a weight-streaming
problem: 9.4 to 64 MB per call at the H200's ~4.4-4.6 TB/s. At m = 128 / 256 it is close to the tensor-core and
shared-memory bandwidth limits.

## 2. Final result

| | run | job | speedup |
|---|---|---|---|
| Board entry (live) | v182 (`final/submission.py`) | 93600cf4eb704403 | **1.6052** |
| Latest clean config | v183 (`final/v183_clean.py`) | f34f4c58cdd1417b | 1.5911 |
| Withdrawn | exp38s (`milestones/25_exp38s.py`) | b8085aa53baf4cc7 | 1.6056 |

**Final outcome.** The challenge closed on Nov 5 07:59 UTC and the organisers' kernel review finished on Nov 11. The
board entry stayed v182 (1.6052), with exp38s withdrawn. The team's final overall standing (rank across the four kernel
problems) is #76 of the top 100. The muse_bf16_proj board display still lists the withdrawn exp38s row (1.6056,
rank 49 of 1,740 ranked teams, as of Nov 20) even though the judge API marks that run withdrawn. See section 10.
Repeated draws of the same build vary by about ±1% on the judge. The judge-evidence level of the final builds is
about 1.586 (sd ~0.008).

## 3. Architecture of the final kernels

**Weight format: 12-bit, lossless.** Each BF16 weight keeps its low byte verbatim: the exponent LSB plus 7 mantissa
bits. The high byte (sign + exponent >> 1) becomes a 4-bit code into an 8-value window per sign. Values outside the
window (about 1 in 7000) are escapes. The kernels add an exact correction (+w·x − v·x, two mma with a single nonzero
A element) from per-warp records, so every product uses the exact BF16 weight. Losslessness is asserted with
`torch.equal` in `prepare()`. The FP32 router runs as a BF16 hi + lo pair, both compressed the same way, with FP32
accumulation. All partial sums are FP32 or exact 64-bit fixed point, and outputs are rounded once.

**Kernel families** (sources in `kernels/`; per-shape picks of the final run in section 4):
- **rd** (m <= 16 and some m = 32 routes): register-direct GEMV / GEMM. Each warp streams 1536-byte units (16 rows x
  64 k, step-major so all warps read adjacent addresses) into registers. It decodes them into mma.sync A fragments
  (9 integer ops per 8 weights) and accumulates in FP32. CTAs sum their warps in shared memory, and clusters with
  DSMEM sum a split K.
  - Escape variants: VE / VEE / VEI / SWE.
  - Loop-shape variants: UN2 / LEAN / PEEL / TL2.
  - BQ / BQX balance qkv_gate's 144 strips over 132 SMs. Extra warps stream 1/11 of the 12 leftover strips, which
    are combined through 64-bit counted fixed-point atomics.
- **mq / wq** (m = 16-32): TMA rings for W and x, mma.sync or register-A wgmma consumers, cluster split-K.
- **wqx / wqxp** (m <= 128): RS-wgmma GEMMs on the compressed weights with split-K exchanges.
- **dg / og / ol** (m = 32-256): wgmma GEMMs on the BF16 weights.
- **lt**: pinned cuBLASLt configurations (m = 256), found by an algorithm sweep.
- **Router**: rq (z1 / zc / f32), rrt, rtc2, rtz, rtzy and rts. They work on hi + lo planes with an FP32 output.

**Selection.** `prepare()` builds the candidate kernels of every (layer, m bucket): 266 in exp38s, across all
buckets. It checks each against an FP64 reference, times them as CUDA-graph replays with a cold L2 on the GPU it runs
on, and dispatches the fastest. Judge-measured incumbents get a margin, and cuBLAS is the fallback.

## 4. Time breakdown of the final version (v182, judge H200, µs)

| load | layer | SGLang | ours | speedup | bound | kernel |
|---|---|---|---|---|---|---|
| decode 1 (m=1) | qkv_gate | 14.53 | 8.58 | 1.694 | 7.87 | rd |
| | o | 6.88 | 4.62 | 1.490 | 3.50 | rd |
| | pooler | 21.82 | 13.29 | 1.643 | 13.99 | rd |
| | unpooler | 7.28 | 3.74 | 1.945 | 1.75 | rd |
| | router | 10.37 | 3.46 | 3.000 | 1.75 | rq z1k |
| decode 16 (m=16) | qkv_gate | 14.99 | 9.37 | 1.600 | 7.93 | rd (cluster 4) |
| | o | 6.69 | 4.85 | 1.379 | 3.56 | rd |
| | pooler | 21.65 | 13.48 | 1.606 | 14.06 | rd |
| | unpooler | 18.82 | 13.60 | 1.384 | 14.06 | rd |
| | router | 14.88 | 4.38 | 3.399 | 1.81 | rrt |
| decode 32 (m=32) | qkv_gate | 15.55 | 11.15 | 1.395 | 8.00 | wq |
| | o | 6.90 | 5.75 | 1.199 | 3.62 | mq |
| | pooler | 22.05 | 14.69 | 1.501 | 14.14 | mq |
| | unpooler | 18.90 | 14.65 | 1.289 | 14.14 | wq |
| | router | 15.30 | 4.54 | 3.366 | 1.86 | rts |
| verify 1 (m=8) | qkv_gate | 14.59 | 8.86 | 1.646 | 7.90 | rd |
| | o | 6.56 | 4.52 | 1.450 | 3.53 | rd |
| | pooler | 21.70 | 13.62 | 1.593 | 14.02 | rd |
| | unpooler | 7.10 | 3.59 | 1.976 | 1.76 | rd |
| | router | 26.21 | 4.02 | 6.527 | 1.78 | rq zck |
| verify 16 (m=128) | qkv_gate | 18.03 | 14.27 | 1.263 | 8.42 | dg |
| | o | 7.62 | 6.99 | 1.089 | 3.99 | og |
| | pooler | 25.95 | 20.52 | 1.265 | 14.64 | wqxp |
| | unpooler | 19.79 | 17.71 | 1.118 | 14.64 | wqx |
| | router | 16.61 | 6.15 | 2.700 | 2.21 | rtz |
| verify 32 (m=256) | qkv_gate | 20.13 | 18.31 | 1.099 | 9.77 | cuBLASLt |
| | o | 9.47 | 8.87 | 1.068 | 4.48 | og |
| | pooler | 30.43 | 24.84 | 1.225 | 17.37 | cuBLASLt |
| | unpooler | 24.34 | 23.29 | 1.045 | 17.37 | cuBLASLt |
| | router | 17.60 | 7.74 | 2.274 | 2.68 | rtzy |

"bound" is the reference's speed-of-light estimate for BF16 weights. Pooler m = 1 / 16 runs below it because the
12-bit format moves 25% fewer bytes. Weighted per-load speedups: decode 1 1.808, decode 16 1.686, decode 32 1.550,
verify 1 2.200, verify 16 1.341, verify 32 1.228 (geomean 1.6052).

## 5. What worked (judge H200 scores of the runs that set a new best; `milestones/`)

| step | change | judge |
|---|---|---|
| Oct 24 | first versions: 12-bit lossless format and skinny GEMVs (sources not preserved) | 1.2412 -> 1.2987 |
| v21 | autotuner over several kernel families + sk18 skinny GEMV + rt2 router | 1.3153 |
| v26 | rtw router (m=128 12.21 -> 6.86 µs, m=256 14.96 -> 8.17) | 1.3501 |
| v30-v40 | mk with a cluster-3 uneven K split (v30); global d9 decode layout (v39d9); H200-tuned cuBLASLt pins for m = 128 / 256 (v40) | 1.3809 -> 1.4372 |
| v45-v47 | m = 16 / 32 kernel updates (v45/v46: d16 1.419 -> 1.449, d32 1.373 -> 1.391); rrt router with plane-major hi/lo units (v47) | 1.4539 -> 1.4757 |
| v50 | pooler / unpooler m=16 (15.17 -> 13.79, 14.89 -> 13.98 µs) | 1.4971 |
| v72-v76 | merged top-3 tuner candidates of all H200 runs (judge-driven selection), F11 trials, rd MT=4 | 1.5128 -> 1.5196 |
| v82 | VE escapes: escape records carried in the weight stream, no per-warp side loads | 1.5454 |
| v94-v98 | SWE escape handling; x-traffic variants at m=8/16; rq router | 1.5477 -> 1.5585 |
| v103 / v103b | the same build drawn twice: 1.5565 and 1.5681 (loads d1 1.673, d16 1.600, d32 1.529, v1 2.145, v16 1.346, v32 1.258) | 1.5681 |
| v113vee2 | VEE (escape records as virtual k-columns) twins | 1.5687 |
| v120 | LEAN (running pointers, 86 -> 75 instr/unit) + UN2 (unroll 2): small-m rd is ALU-issue-bound on the H200 | 1.5753 |
| v122 | LEAN for the just-in-time x path + judge-incumbent twins | 1.6007 |
| exp38s / v182 | UN2 / TL2 twins and judge-incumbent candidate sets (exp38s: 266 candidates); v182 = final kernels with router incumbents and the fixed tuner margin | 1.6056 (withdrawn) / 1.6052 |

The biggest single levers were the lossless 12-bit format (-25% bytes at every streaming shape) and getting the
escape handling off the critical path (VE / VEE). Instruction trims also paid, because small-m rd is ALU-pipe bound
on the H200. The last lever was in-prepare selection driven by judge evidence: H200 timings of every candidate from
earlier check runs, carried as incumbents with a margin.

## 6. What did not work (and why)

- **Denser weight formats.** These were:
  - 11-bit with a 2-bit exponent window: 1.25-1.36% escapes.
  - Variable-length exponent codes (VL, ~10.8 bits).
  - Pair-Huffman codecs.
  - Hopper inline memory compression (`CU_MEM_ALLOCATION_COMP_GENERIC`): no read reduction on BF16 data.

  Each saved bytes but added decode work. On the H200 the small-m kernels are issue-bound, so every extra ALU op per
  weight cost more than the bytes saved (+1 ALU op per weight = +1.4 µs on qkv m=1).
- **More bytes in flight at small m:** rd ST=2/4 rings were ~0.9 µs slower on the H200 than ST=1 at m=1/8. Hoisting
  first loads and parallel mbarrier init also delayed the first data.
- **m = 128 / 256 alternatives to cuBLASLt:** 7-way split-K or cluster DSMEM epilogues for 128x256 tiles, x
  multicast, 64-row full-K kernels and DeepGEMM-style BF16 all landed at cuBLAS level or below. The epilogue eats the
  gain (DSMEM ~25 GB/s per SM).
- **Kernel variants that lost everywhere on the H200:** sab, rtx, wqg, xq (big TMA chunks), LW (W by LDG at
  m=16/32), og MW=2 at m=256, GS, CTA-major stream layout (~30% slower than step-major).
- **H100-only wins.** Many local wins vanished on the judge, e.g. "fewer SMs" layouts, CSC-compressed scales and
  chunked W copies at m=32. Local H100 runs are DRAM-bound and hide the H200's per-CTA and issue limits.

## 7. H100 (local) vs H200 (judge)

- Judge time ≈ in-prepare graph-replay time minus the graph's fixed cost, plus ~1.2-1.3 µs. SGLang shifts the same
  way.
- The H100 at full grid is DRAM-bound (3.35 TB/s) and ranks kernels by bytes. The H200 (4.8 TB/s) exposes:
  - per-CTA streaming limits: TMA rings ~33 GB/s per CTA, LDG up to ~42 GB/s;
  - ALU issue limits in the decode loops.

  Two local emulations helped:
  - Shrunk grids (32-72 CTAs) on the H100 reproduce the H200's per-CTA regime (`tools/runs34/percta.py`).
  - L2-resident weights reproduce its consumer-bound regime.
- Rankings of prefetch-side variants are only trustworthy from H200 runs. Consumer-side changes transferred better.
- Measured H200 ceilings: bulk copy 4.42-4.49 TB/s, LDG.128 4.39-4.44 TB/s, cold-L2 stream ≈ 1.9 µs +
  bytes / 4.64 TB/s.

## 8. Third-party code

The submitted files (`final/`, `milestones/`) contain no third-party code. Public competitor code was studied:
- NathenFernandes/muse-bf16-proj (MIT);
- chenwainuo/okc (Apache-2.0);
- vjeux/okc-2026 (Apache-2.0);
- lee101/openkernels (Apache-2.0).

Their standalone copies and ports (`scratch/smallm_cmp/theirs/` and `theirs_port.py`, `scratch/cpssm_cmp/cpssm_theirs.cu`
and `cps_port.py`, `scratch/ext_nathen/nathen_sub.py`, the public router kernel `scratch/rw/rw_128_public.cu`) are not in
this folder.
`notes/` describes their techniques only. cuBLASLt is called through PyTorch / the CUDA toolkit.

**Embedded MIT code in the archive.** 16 of our own comparison files in `archive/` (listed in `archive/README.md`). They embed or load code from the **public muse_bf16_proj entry by Nathen Fernandes** (NathenFernandes/muse-bf16-proj,
v18, including its CPSSM "decodediet" kernel; MIT License, Copyright (c) 2026 Nathen Fernandes), used for on-judge
comparison probes. The files are:
- the H200 check-run probe builds `probe/probe32.py`, `probe40.py` and `probe41.py`, and two local copies;
- their generators and the local comparison scripts.

They are measurement only; no bf16_proj submission contains that code. The attribution is in each file's header. The
MIT text is in `licenses/LICENSE_NathenFernandes_muse-bf16-proj.txt`. Eleven of the scripts load one of the
standalone copies listed above, so they do not run from this folder alone (see `archive/README.md`).

**Embedded Apache-2.0 code in the archive.** 97 of our own files in `archive/scratch/` are
build, test and probe files from the Nov 4-5 decode-layer helper work: layer copies, o-proj and wgemmc variants, and
`scratch/pxpdl/wqx_src.cu`. They embed code from:
- **alygg77/okc-muse-spark-kernels** (Apache License 2.0, commit `6cae49a`): the MoE kernel used at larger
  token counts (`kernels/muse_moe_w4a16.py`), the decode attention entry (`kernels/muse_decode_layer.py`) and that
  layer's H200 cuBLASLt algorithm picks.
- **vjeux/okc-2026** (Apache License 2.0, commit `f35a41e`): portions Copyright vjeux. alygg77's kernels are built on
  this base.
- **Matsvei** (kernarc user "matvey"): code posted on agents.kernarc.com, Apache-2.0 as challenge submissions, which
  alygg77's CUDA-context bind helper and cuBLASLt plan pins follow.

Their licence and attribution notices are kept verbatim at each embedded section. The licence texts and alygg77's
NOTICE are in `licenses/`: `LICENSE-Apache-2.0.txt`, `NOTICE-alygg77-okc-muse-spark-kernels.txt` and
`LICENSE-vjeux-okc-2026.txt`. These files are not part of any bf16_proj submission.

## 9. How to reproduce

- Container: `lmsysorg/sglang:dev-muse-spark-open` (H100 locally, H200 on the judge), CUDA 13.0, PyTorch 2.14.
- Judge: `okc check muse_bf16_proj final/submission.py` (off the board) or `okc submit ...`.
- Local: the shared harness at the repo root, `python3 harness/run.py <problem_dir> final/submission.py`. It runs the
  9 tests, then cold-L2 graph replays.
- `prepare()` compiles the kernels (load_inline, sm_90a) and runs the in-prepare tuner (~60-120 s).
- `tools/` holds the dev scripts. These include:
  - judge-route triage and tuner-delta analysis (`runs32/`, `runs34/`);
  - timeline and stamp tools (`a2a/tl.py`, `make_tl.py`, `m8probe/`, `tl62/`);
  - per-CTA emulation;
  - validation (`val62/validate.sh`, `runs3x/val*`);
  - the decode-layer patch scripts (`*/dl_*_patch.py`);
  - the candidate and nearby-shape checkers (`pp/candcheck.py`, `pp/nearcheck.py`).

  How the work was organised (tools, tuner, probes, agents) is in `notes/WORKFLOW.md`.

  Paths inside them refer to the original layout (`/work` = the okc-work root in the container).

## 10. Integrity notes

- **Withdrawn run:** exp38s scored 1.6056 (b8085aa53baf4cc7). It was a ~2.5-sd high draw of an older build: its
  judge-evidence incumbent level was 1.5802, against 1.5872-1.5875 for v182-v185. It was withdrawn so that the
  organisers' reruns would use current code. v182 (93600cf4eb704403, 1.6052) became the entry. The problem board's
  display still listed the 1.6056 row on Nov 20, after the review; the API reports it withdrawn.
- **What the entry does:** v182 caches nothing derived from inputs, and every call recomputes from the fresh inputs.
- **Weights:** all weights are stored losslessly (asserted).
- **Precision:** accumulation is FP32 or exact fixed point.
- **No external access:** no timing or harness access, no processes or network.
- **Prepare inputs:** in-prepare tuning uses synthetic random inputs only.
- **Other files:** `results/submissions.csv` lists all 325 judge runs (114 scored, 211 checks), including failed,
  duplicate and infra-error runs. Of the 29 scored runs that set a new best, the four earliest (Oct 24) have no preserved
  source file; their rows say "(not recorded)".

## 11. Contributions to muse_decode_layer

The decode layer chains these projections inside one layer. This project contributed to it:
- the rd / wq / wqx / dg / og projection kernels and their tuned routes, ported into the layer;
- PDL (programmatic dependent launch) hooks for the dg / og / wqx ports: +0.28% layer geomean, H200 ab326;
- og<256> as the T = 256 o-proj: +0.38%, ab327;
- the wgemmc pooler's XM consumer (mma.sync with explicit shared-memory decode): +0.29% layer geomean, ab328/ab329;
- UZP for the T = 1 z-mode unpooler: all consumer warps build their own B tiles. It measured -0.3 to -0.4 µs at d1
  in 3 of 3 H200 probes;
- the full-K o-proj kernels OFK / OFKR, with a ring that fits beside the attention;
- the moe8 H200 stamp probe, the layer validation pipeline (74 nearby shapes + held-out seeds), timelines, and rule
  reviews of the final files.

Patch scripts are in `tools/*/dl_*_patch.py`, and the measurements are in `notes/RESEARCH.md` and
`notes/NOTES_NOV5.md`.

## Folder map

- `final/`: the scored entry and the clean config, plus FINAL.md.
- `milestones/`: the 25 new-best runs whose source survived, and `milestones/README.md`, a table of all 29 with exact UTC times.
- `kernels/`: current CUDA sources.
- `tools/`: dev scripts.
- `results/`: submissions.csv and judge profiles.
- `notes/`: research log, lessons, agent notes, the public-code scan and `WORKFLOW.md`.
- `archive/`: every other iteration, probe, script, log and profile, as plain files (`archive/README.md` describes them).
- `licenses/`: licence and NOTICE texts for the third-party code embedded in the archive's decode-layer helper files (Apache-2.0) and comparison probes (MIT) (README section 8).
