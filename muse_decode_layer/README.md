# muse_decode_layer

## 1. The problem

One full decoder layer of the Muse Spark MoE model, as one GPU of a TP8 / EP8 deployment runs it, for decode on a single
NVIDIA H200. Per step there are T tokens, with T = 1, 16, 32 (decode, batch B) or B x 8 (speculative verify,
q_len 8). The layer is:

- **qkv:** a fused QKV + output-gate projection (8192 -> 2304, BF16 weights).
- **Attention:** GQA attention with 16 query heads and 2 KV heads of dimension 64, over a paged FP8 E4M3 KV cache.
  The page size is 1, contexts are about 80K tokens, and a layer either attends a 2048-token sliding window or the full
  context.
- **Gated output projection** (1024 -> 8192).
- **First residual / RMS-norm boundary.**
- **Pooler** (8192 -> 4096) and **router** (256 experts, top-8; 32 experts are local to this GPU).
- **MoE:** NVFP4 experts (W13 4096 -> 2 x 4096 with SwiGLU, W2 4096 -> 4096), each output RMS-normalized and weighted.
- **Unpooler** (4096 -> 8192; at T <= 8 only this GPU's 1024-column slice).
- **Second residual boundary.**

The judge times CUDA-graph replays of the layer with a cold L2 before every replay, on six loads (decode 1 / 16 / 32,
verify 1 / 16 / 32). Each load weights its sliding and full layers 46 : 16. The score is the geometric mean of the
speedups over SGLang's implementation. The memory-bound parts dominate: per step the layer streams about 40 MB of dense
weights plus about 28 MB per distinct local expert routed (2 experts at decode 1, about 20 at verify 32).

## 2. Final result

- **Board entry at close:** `final/submission.py` (job `c4cd57530528406b`), **2.3575x**, rank **#72**. It contains a
  speculative mode from third-party code that we removed later; see section 10. We withdrew it on Nov 10.
- **Our entry now:** `final/submission_clean.py` (job `2081c2f5057d43b7`), **2.3329x**, the best SPEC-free result. Same lineage plus the
  last verified improvements. Locally it is 0.6-1.3% faster than the board entry in every token-count group; the board
  entry's score was drawn on the fastest judge node we saw.
- **Final standing:** after the kernel review finished on Nov 11, with `final/submission_clean.py` as our entry, we
  placed **#76** of the top 100 in the final overall standings.

Per-shape times of the clean final on the judge (µs; SGLang in brackets; "SOL" is the judge's speed-of-light bound):

| load | sliding | full |
|---|---|---|
| decode 1 | 63.5 (172.3), 2.71x, SOL 40.0 | 71.2 (182.1), 2.56x, SOL 44.2 |
| decode 16 | 121.1 (260.4), 2.15x, SOL 76.7 | 193.5 (426.2), 2.20x, SOL 137.5 |
| decode 32 | 137.7 (252.8), 1.84x, SOL 84.5 | 293.2 (618.3), 2.11x, SOL 208.1 |
| verify 1 | 99.7 (264.5), 2.65x, SOL 62.3 | 104.7 (261.2), 2.50x, SOL 66.4 |
| verify 16 | 243.3 (555.0), 2.28x, SOL 126.6 | 325.6 (733.7), 2.25x, SOL 188.7 |
| verify 32 | 308.1 (748.5), 2.43x, SOL 143.8 | 465.5 (1097.1), 2.36x, SOL 267.2 |

## 3. Architecture of the final kernels

One Python file (under the 1 MB limit) that compiles about 10 CUDA modules in `prepare()` (`load_inline`, sm_90a) and
repacks the weights. Every kernel is launched on one stream with programmatic dependent launch (PDL): each kernel
triggers its successor early, so the successor's CTAs become resident and prefetch their weights into shared memory
before `griddepcontrol.wait`. The chain depends on T:

| T | kernels in order |
|---|---|
| 1 (decode 1) | qkv (`rd`, 12-bit weights) -> attention (split-KV `attn_kernel`; full layers: the A7 kernel) -> o-proj (`wgemm`, pre-wait W prefetch) -> boundary (`bnd4`, 4-CTA cluster) -> pooler + router (`wgemmc`, 12-bit, router rows appended) -> **moe8** -> z-mode unpooler (`wgemmz`) -> boundary (`bnd4z`). 8 kernels. |
| 8 (verify 1) | qkv (`rd`) -> `lean8s` / `attn8g3` attention -> o-proj (`wgemm`) -> `bnd4` -> pooler -> `moeprep` -> T 2-16 MoE ("A path") -> unpooler (`wgemm`) -> `bnd4` |
| 16 / 32 | qkv (`wq`, 12-bit) -> attention (FXS / A7 sliding, HS split-KV full) -> o-proj (`ofkr` ring) -> `bnd4` -> pooler (`wgemmc`) -> `moeprep` -> A path (T 16) or XMOE + finisher `lfin` (T 32) -> unpooler (`wq`) -> `bnd4` |
| 128 / 256 (verify 16 / 32) | qkv / o-proj / pooler / unpooler as large-T GEMMs (own `dg` / `og` kernels and cuBLASLt picks tuned in `prepare`) -> `attn8q` / `attn8g` attention with FP8 queries -> `bnd7` boundaries -> XMOE + `lfin` |

Key techniques:

- **Lossless 12-bit dense weights.** BF16 weights are stored as the low byte plus a 4-bit code (sign and exponent
  relative to a per-tile base), with rare escapes corrected afterwards. That's 0.758x the bytes. They're decoded
  in-register straight into wgmma A fragments. Losslessness is asserted in `prepare()`.
- **moe8, our T = 1 MoE.** One kernel does routing (logits -> top-8 -> local experts -> unit tables), W13 + SwiGLU and W2
  over NVFP4 weights.
  - Pairs of CTAs in a cluster exchange the intermediate through DSMEM.
  - A reducer warp builds the per-unit partial sums.
  - A producer warp streams 36 KB stages with TMA (3 in flight per SM).
  - The outputs are accumulated per route in fp32 for the z-mode unpooler, which applies the per-expert norm and the
    route weights.
- **Carveout matching.** A PDL successor only co-resides with its predecessor if both use the same shared-memory
  carveout. The qkv, attention and o-proj carveouts are aligned per T so weight prefetch overlaps the attention.
- **FP8 queries (PQ0)** for the verify-16/32 attention, as the rules allow.
- **Integrated team kernels.** The T 2-16 MoE (from our `muse_moe_w4a16` work), the attention kernels (`muse_attention_decode`) and the
  projection kernels (`muse_bf16_proj`), plus two third-party kernels (section 8).

`kernels/` has every CUDA source of the clean final extracted, with the origin of each.

## 4. Time breakdown (clean final, judge profile)

Per-kernel GPU times from the judge's profile of `submission_clean.py` (`results/profiles/sub_final62f.*.txt`).
Profiled durations include time spent waiting at `griddepcontrol.wait`, so they sum to more than the graph time.

| load | MoE | qkv | attention | o-proj | pooler | unpooler | boundaries + moeprep |
|---|---|---|---|---|---|---|---|
| decode 1 sliding | 23.6 (moe8) | 9.3 | 5.6 | 7.9 | 18.2 | 5.6 | 5.5 |
| decode 1 full | 23.7 (moe8) | 9.5 | 10.6 (A7) | 8.4 | 18.5 | 7.4 | 5.3 |
| decode 16 sliding | 70.0 (A path) | 9.4 | 7.3 | 7.0 | 19.3 | 17.9 | 20.1 |
| decode 16 full | 75.5 | 9.5 | 88.4 | 13.4 | 23.4 | 18.4 | 27.2 |
| decode 32 sliding | 71.4 + 10.3 lfin (XMOE) | 11.2 | 10.2 (A7) | 7.9 | 21.4 | 19.6 | 18.9 |
| verify 1 sliding | 43.1 (A path) | 9.6 | 4.7 | 8.2 | 18.2 | 7.4 | 9.7 |

The MoE is about 30% of the decode-1 time and 45-58% of the larger loads. On the H200 the MoE ran at 58-77% of its
DRAM floor in-layer, while the dense projections ran at 70-90% of theirs. That MoE gap is where the remaining distance
to the strongest entries lies.

## 5. What worked (largest measured gains first)

Gains are board-score steps of the milestone that introduced them, or in-layer H200 A/B numbers where those exist
(`milestones/README.md` lists every board-eligible new best).

1. **The persistent T >= 2 MoE kernel from our MoE workstream** replacing a first own MoE. Board 1.488 -> 1.729 (+16%),
   the largest single step.
2. **Third-party XMOE for T >= 17** (section 8). +8.0% at verify 16 and +9.5% at verify 32 against our T >= 17 path in
   the MoE workstream's H200 tests.
3. **moe8**, our fused T = 1 MoE with in-kernel routing, and **dedicated T <= 8 handling** of the unpooler (z mode:
   only the 1024-column slice). Board 2.027 -> 2.041 when moe8 took over T <= 8. Later, routing inside moe8 removed the
   separate routing kernel at T = 1.
4. **12-bit lossless dense weights** for qkv, pooler and unpooler: 0.758x the weight bytes. At T = 32 our 12-bit qkv
   and pooler GEMVs beat cuBLAS standalone (local: 14.6 vs 16.3 µs, 26.3 vs 29.3 µs), and in-layer they gain more
   through PDL weight prefetch.
5. **PDL chaining with pre-wait weight prefetch, plus carveout matching.**
   - The attention PDL launch let the o-proj prefetch during attention: board 1.894 -> 1.907.
   - The qkv carveout at T = 8 is worth about -1 µs at verify 1 sliding on the H200.
   - Every kernel boundary was reworked the same way over time.
6. **FP8 queries (PQ0)** at verify 16/32: attention -6.3 µs (verify 16 full) and -8.3 µs (verify 32 full) on the H200,
   about +0.23% overall.
7. **Plan and cost-table re-tunes on the final code** (H200 A/B, both copies beyond the controls):
   - XMOE stream-K cost tables: -1.0..-1.4 µs at decode 32, -0.6..-1.9 µs at verify 16.
   - The decode-1 full attention plan without the cooperative grid: -0.8..-1.1 µs.
8. **Smaller H200-verified kernel changes:**
   - Parallel B-tile build in the T = 1 unpooler: -0.3..-0.5 µs.
   - Packed-scale NVFP4 decode at verify 1: -0.2..-0.4 µs.
   - T = 16 unpooler tile configuration: +0.4-0.6% at decode 16.
9. **Release tooling.** Comment and dead-code stripping kept the single file under the 1 MB limit while about 10
   modules grew. Several features only fit because of it.

## 6. What didn't work

`notes/failed_ideas.md` has the full list with numbers. The recurring reasons:

- **Standalone and H100 wins rarely survived in-layer on the H200.** Co-residency with neighbouring kernels and
  shared DRAM decide in-layer speed. On one evening, 1 of 10 standalone winners transferred.
- **In-flight TMA bytes delay latency-critical work on the same SM.** This sank dynamic work claiming, fused phases,
  in-kernel grid syncs, L2 warming during other kernels, and TMA bulk reductions.
- **L2 prefetch instructions don't keep data in L2**; only real loads do, and those block the issuing SM.
- **The MoE is near its structural limits:**
  - moe8's remaining overhead (start-up ~4 µs, reduction drain ~0.7-1 µs, unit boundaries ~0.5 µs each) resisted
    every reshaping we tried (bulk reduce, direct reduce, ring depth, early producer, L2 staging).
  - Our own larger-T MoE kernels stayed 3-23% behind the integrated ones.
- **Fusions at T = 1** (megakernel, fused unpooler + boundary, pooler on raw data) saved less than they cost in lost
  overlap.

## 7. H100 (local) vs H200 (judge)

- We ran a local judge replica on an H100 with the same harness, tests and cold-L2 graph timing
  (`tools/validation/`). It was reliable for correctness and coarse speed, unreliable for changes under about 1%.
- The H200 has 4.8 vs 3.35 TB/s of DRAM bandwidth, so the H100 is DRAM-bound where the H200 is issue-, consumer- or
  latency-bound. Effects that depend on that balance often had opposite signs: stream-K cost tables, NVFP4 decode
  costs, scale packing, FP8-query attention (4x the local gain), o-proj pipelining (local -1 µs, H200 0).
- Decisions were made with in-layer paired A/B probes on the judge (`tools/ab_probes/mk_probe_px0.py`). A probe
  times each variant against two identical-code controls inside `prepare()`, 300 replays per variant. Identical code
  spread 0.6-0.9% per shape, so we required both copies of a variant to beat every control.
- Single scored runs vary about +-1.5% between judge nodes, and one node ran 1.5-2% faster than the rest.
- The H200's `%globaltimer` ticks every ~256 ns, so in-kernel stamps resolve phases only coarsely; clock64 stamps
  were used for finer phases.

## 8. Third-party code and attribution

- **alygg77/okc-muse-spark-kernels** (Apache License 2.0, commit `6cae49a`; with portions Copyright vjeux,
  github.com/vjeux/okc-2026, Apache-2.0; and code following Matsvei / kernarc user "matvey"). Embedded with their
  licence and attribution notices retained verbatim at each embedded section:
  - **XMOE**, the T >= 17 MoE: `kernels/third_party_xmoe.cu`, with our cost tables and finisher integration;
  - **A7**, the decode attention: `kernels/third_party_a7_attention.cu`;
  - a per-thread CUDA-context bind helper and cuBLASLt plan pins (following code posted by Matsvei).
  It first appears in the milestones from `19_sub_final.py` (XMOE) / `20_sub_final2.py` (A7) (Oct 31).
  alygg77's LICENSE and NOTICE, and vjeux's LICENSE (okc-2026 has no NOTICE file), are in `licenses/`.
- **keell0renz/muse-open-kernel-challenge** (Apache License 2.0; built on alygg77's and vjeux's code). Its LICENSE and
  NOTICE are in `licenses/`; the NOTICE lists the projects it builds on, including MIT-licensed code by Nathen
  Fernandes. On Nov 1 (09:00-11:00 UTC) we ported parts of it into builds, each behind a knob for in-layer A/B tests:
  - its XMOE W-path patches (`build_v345.py`): lossless 6-bit block scales (SC6W), a deferred-flush commit group, a
    per-unit stream-K cost model, weight-ring pacing and warp-parallel stage ranges;
  - bf16 expert outputs for the finisher (YBF, `build_v347.py`);
  - the in-kernel MoE final pass (MFIN, `build_v348.py`);
  - its sk2 12-bit GEMVs for qkv, o-proj and unpooler, and its fused pooler + router, at 8 < T <= 32 (K2 / K2P,
    `build_v351.py`, `build_v353.py`).

  The derived builds were:
  - v345-v355 and their variants;
  - `sub_final6*.py`;
  - the A/B probes `sub_ab138`-`sub_ab143` and the timeline probes `sub_tl348`-`sub_tl355`.

  At 15:20 UTC the same day the team decided to use no new competitor code, and **all of these builds were dropped**.
  None is in a milestone or a final; the finals continued from final5 plus our own changes. The builds and their
  builders are kept as history in `archive/dev/dead_keell/` and `archive/dev/build_v345.py`, `v346`, `v347`, `v348`, `v351` and `v353`. `build_v346.py` there adds bnd7, our own T > 32
  boundary kernel, written after timing their row kernel; bnd7 stayed in the clean line.
- Everything else is ours or from this team's other workstreams (the sibling folders of this repository).

## 9. How to reproduce

- **Environment:** the challenge container `lmsysorg/sglang:dev-muse-spark-open` (PyTorch 2.14.1+cu130, CUDA 13.0),
  on an H100 80GB HBM3 (local) or H200 (judge).
- **Local tests and timing:** with the shared harness from the repository root mounted as `/work/harness` and the
  problem files from `okc init muse_decode_layer`:

      python3 tools/validation/run_judge.py <problem dir> final/submission_clean.py           # tests + timing
      python3 tools/validation/run_judge.py <problem dir> final/submission_clean.py --no-bench  # tests only
      bash tools/validation/qfx.sh final/submission_clean.py TAG                                # full pre-submit gate

- **Judge:** `okc check final/submission_clean.py` (off the board) or `okc submit final/submission_clean.py`.
  `prepare()` takes about 160 s on a cold judge node (limit 300 s).
- **History:** `archive/` has every iteration.
  `notes/RESEARCH.md` is the research log; `results/submissions.csv` lists every judge run with its file.
- **How we worked:** `notes/workflow.md` covers the agent sessions, the daily cycle, the local judge replica, the
  in-layer A/B method on the H200, the profiling tools and the build / release pipeline.

## 10. Integrity notes

- **SPEC mode in the board entry.** The third-party A7 attention contains a speculative path, "SPEC": kernel modes
  with bit 8, selected for batch 1, page size 1, single-cluster launches.
  - It guesses the sequence length as page-table width - q_len, starts the gather, checks the guess against
    `seq_lens`, and redoes the work if wrong. Results are always correct and at full precision.
  - But the speedup exists only because the benchmark sizes the page table to the sequence length, so a reviewer
    could reasonably call it tuning to the workload.
  - It was in every submission from `sub_final2.py` (Oct 31) to `sub_final62b.py`, and on the scored decode-1 full
    shape it was selected. Locally it was worth 0.1-0.5 µs there (<= 0.03% of the score).
  - We found it on Nov 5 during an integrity review and removed it: `sub_final62c.py` onward, including
    `final/submission_clean.py`, instantiate no SPEC kernel; a comment in the file says so.
  - The board entry at the close, `final/submission.py` (2.3575x), still contains it. We first kept it, since the
    best SPEC-free run scored only 2.3329. After a full rules review on Nov 10 we withdrew it, so the SPEC-free
    `final/submission_clean.py` (2.3329x) is our entry. `submission_clean.py` is not just "minus SPEC": it also carries
    the later verified improvements listed in `final/FINAL.md`.
- **Withdrawn runs.** 17 scored runs are withdrawn (`results/submissions.csv`, column `withdrawn`).
  - 16 were probe or lab files run in scored mode: in-layer A/B probes, an MoE trace, a memory-queue microbenchmark and
    a megakernel skeleton test. We took them off the board because a probe file should not stand there; none was a rule
    problem.
  - The 17th is the board entry at the close, `final/submission.py`, withdrawn on Nov 10 for the SPEC mode above.
  - Milestones count only runs that stayed on the board (`milestones/README.md` lists the withdrawn ones separately).
- **Rule-risk reviews of the final code** found nothing else.
  - No state reused across replays beyond correctness-neutral counters and scratch zeroing done inside the timed call.
  - No L2 data carried between replays: our `evict_last` lines are demoted or discarded after use.
  - `prepare()` uses only the weights and synthetic tuning inputs.
  - Precision: BF16 x BF16 -> fp32 for the projections and the MoE; NVFP4 dequantization is exact; FP8 E4M3 only for
    attention queries, as the rules allow.
  - Routing is computed on every call.
  - The judge's timing and harness are untouched.
- **Rejected for scored-shape tuning.** A late attention split that helped only at the scored context length (80K)
  and lost at 20K / 120K was not adopted.
