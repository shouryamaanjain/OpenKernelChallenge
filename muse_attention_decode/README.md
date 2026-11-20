# muse_attention_decode

## 1. The problem

One attention step of the Muse Spark model during decoding, as SGLang runs it on an H200. Each call gets the fused QKV
projection output for B requests and L new tokens (L = 1 for plain decode, L = 8 for speculative verify), 16 query heads and
2 KV heads of dimension 64. It must RMS-normalize and (on sliding layers) RoPE the new queries and keys, write the new keys
and values into a paged FP8 (E4M3) KV cache, attend each query over a 2,048-token sliding window or over the whole ~80K-token
context, and return the attention output RMS-normalized and gated by a sigmoid. The scored cases use page size 1: every
token's K and V rows are separate random 128-byte rows in a large pool, so the full-context shapes are random-gather
problems, and the batch-1 shapes are latency problems. The score is the geometric mean over six loads (decode and verify at
batch 1 / 16 / 32) of SGLang's time divided by ours, each load weighting a sliding layer 46x and a full layer 16x.

## 2. Final result

- **Final: 2.8702x** over SGLang (job `393a452965c14678`), rank 35 of 1,379 on the muse_attention_decode board. The
  kernel track closed on Nov 5 2026 at 07:59 UTC; the organisers' review finished on Nov 11 and left this entry unchanged.
- Team result: #76 on the overall board, which ranks the top 100 teams and follows the decode-layer board.
- Best scored run: 2.8719x (v576, `cca28d8fe87c40e9`), withdrawn to put the newer configuration on the board (see
  `final/FINAL.md`). The final entry uses no sequence-length guessing and none of the code withdrawn for integrity reasons.
- 371 judge runs in total (124 scored, 247 checks): `results/submissions.csv`. The board counts 122 scored attempts:
  the 124 minus one failed run and one duplicate. 22 milestones from 1.51x to 2.87x, with times and jobs in
  `milestones/README.md`.

## 3. Architecture of the final kernels

`final/submission.py` is one Python file with one CUDA source (`kernels/attention_final.cu`, ~10k lines) compiled with
`load_inline`. `kernel_fn` picks a specialized kernel instance and a launch plan per shape; each scored shape is a single
kernel launch that does everything (QK-norm, RoPE, cache write of the new rows, attention, cross-CTA merge, RMS norm, gate).

| Shape | Kernel | Shape of the work |
|---|---|---|
| decode B1 sliding (d1s) | `lean1s_kernel<3>` | 16-CTA cluster per KV head, 128 keys per CTA; partials pushed to owner rows through DSMEM (`st.async` + mbarrier) |
| decode B1 full (d1f) | `attn_kernel` D1F instance | 14 clusters x 16 CTAs, 3-stage cp.async ring; cluster merge, then a last-cluster merge through a self-resetting counter |
| decode B16 / B32 sliding | `attn_kernel` FX instances | compile-time cluster size (C 8 / 7) and launch facts folded in; 3-stage ring |
| decode B16 / B32 full | `attn_kernel` hidden-sort (HS) instances | split-KV; each CTA sorts its page-table slice by address while it processes the first tiles (HS_DT: delayed second prologue tile) |
| verify B1 sliding (v1s) | `lean8s_kernel<67>` | 4 key quarters per CTA, fixed-reference key-quarter merge in smem, owner-row DSMEM merge |
| verify B1 full (v1f) | `attn8g3_kernel` V1F | 15 x 4 clusters; one gatherer warpgroup + three consumer warpgroups (wgmma), 3-way intra-CTA merge |
| verify B16 sliding | `attn8ys_kernel<3>` | one KV head per CTA, 128-key tiles |
| verify B32 sliding | `attn8g3_kernel` (C 2) | gatherer + three consumers |
| verify B16 / B32 full | `attn8bq_kernel<104>` | BALQ: balanced split-KV over (request, tile) ranges with virtual gaps at request boundaries; speculative softmax reference |

Common techniques:
- K / V gathered as 128-byte rows with cp.async into swizzled shared-memory rings; FP8 converted exactly to f16 for
  `mma.sync` (q_len 1: S^T = K.Q^T with the 8 heads of a KV head as columns) or used directly by FP8 `wgmma` (q_len 8: 64
  query rows per KV head).
- Producer / consumer warpgroups with `setmaxnreg` register rebalancing for q_len 8 (with a named-barrier handshake that
  removes a re-grow deadlock).
- Thread-block clusters with distributed shared memory for the merges; global merges through self-resetting counters.
- Speculative softmax reference (SPEC): P is computed against the running reference, one warp vote detects any score past
  a threshold and only then takes the exact rescale path.
- Hidden sort for decode full: the page-table slice is bucket-sorted by physical address in the background so the gather
  stream has DRAM locality.

## 4. Time per shape (final entry, judge run `393a452965c14678`)

| Shape | SGLang (us) | Ours (us) | Speedup | Speed of light (us) |
|---|---|---|---|---|
| decode B1 sliding | 20.62 | 4.59 | 4.49x | 0.11 |
| decode B1 full | 31.42 | 10.95 | 2.87x | 4.27 |
| decode B16 sliding | 26.43 | 7.00 | 3.78x | 1.65 |
| decode B16 full | 200.74 | 85.34 | 2.35x | 63.18 |
| decode B32 sliding | 30.96 | 8.89 | 3.48x | 3.29 |
| decode B32 full | 384.19 | 142.09 | 2.70x | 126.35 |
| verify B1 sliding | 22.82 | 5.39 | 4.23x | 0.12 |
| verify B1 full | 36.11 | 13.33 | 2.71x | 4.28 |
| verify B16 sliding | 29.36 | 9.39 | 3.13x | 1.86 |
| verify B16 full | 205.60 | 93.16 | 2.21x | 63.39 |
| verify B32 sliding | 34.54 | 12.11 | 2.85x | 3.72 |
| verify B32 full | 390.43 | 172.70 | 2.26x | 126.78 |

Where the time goes (component measurements from `notes/RESEARCH.md`):
- Batch-1 decode sliding (H100 timeline): query prep 0.43 us, page-table entries landed 1.28, K/V landed 2.13, P.V done
  2.52, CTA partial merged 2.93, pushed 3.08, then the owner merge and store. Latency, not bandwidth.
- Batched decode startup on the H200: sequence length read 0.5 us, gathers issued 1.8 us, first tile computed 2.8 us.
- Verify B1 full: the tail after the slowest warpgroup (3-way merge, cluster push, finalize) is ~3.8 us of 13.3.
- Big full shapes: 1.12-1.47x the speed-of-light bound. A post-close microbenchmark (`tools/postmortem/gatherbw.py`) puts
  the H100 ceiling for random 128-byte K + V rows at 2.83 TB/s (84.5% of peak); our in-layer d32f / d16f kernels reach
  90-94% of that ceiling.

## 5. What worked (ranked by the measured judge gain of the milestone that introduced it)

| Gain | Milestone | Change |
|---|---|---|
| +14.3% | v13 -> v21 | q_len 8 on FP8 `wgmma` for Q.K^T, FP8 P.V with a consumer-side V^T transpose |
| +8.2% | v61 -> v66 | `attn8h`: one KV head per CTA for q_len-8 sliding windows, two consumer warpgroups on alternating tiles |
| +8.1% | v21 -> v28 | q_len-8 producer warpgroup: separate K ring and V landing ring, gathers 8 tiles ahead |
| +6.4% | v28 -> v41 | producer-side FP8 V^T transpose (`ldmatrix.trans` + `prmt` + `stmatrix`), pipelined consumer |
| +6.1% | v151 -> v193 | verify-full consumer codegen: opaque transpose offsets, one proxy fence per iteration, Q in registers (verify16/32 full -14% / -15%) |
| +3.5% | v41 -> v61 | full attention at q_len 8: two consumer warpgroups on alternating tiles, warp-uniform descriptors |
| +3.4% | v310 -> v382 | `lean8s` (verify B1 sliding: 5.0-5.3 -> ~3.9 us locally) and its merge trims, runtime cluster-capacity guard |
| +3.2% | v226f11 -> v256 | `attn8q` slots of 128-byte rows with hardware swizzle, startup ordering (barrier init behind the first gathers) |
| +2.8% | v66 -> v99 | split producers (gatherer + transposer warpgroups) with `setmaxnreg` |
| +1.8% | v140 -> v151 | one-pass final merge (every partial load in flight): merge 7.2 -> 3.1 us |
| +1.7% | v119 -> v140 | parallel two-tile compute for decode B1 sliding (H200 4.26 -> 3.94 us), extra V landing slots for verify B1 full (-0.9 us), compact merges; plus the `setmaxnreg` re-grow deadlock fix |
| +1.35% | v416 -> v561a | hidden sort for decode full, BALQ for verify full, speculative softmax reference |
| +1.3% | v193 -> v215 | `attn8q` gatherer at 64 registers, consumers at 104 |
| +1.3% | v99 -> v119 | decode B1 full 3-stage ring, compact prologues and merges |
| +0.7% | v407 -> v416 | `lean1s` / `lean8s` VAR 3: two QK accumulators per n-tile, fixed-reference key-quarter merge |
| +0.7% | v382 -> v407 | FX folding: compile-time constants for batched decode sliding |
| +0.65% | v256 -> v310 | dedicated split plans for decode B1 full (14 x 16) and verify B1 full (15 x 4) |
| +0.5% | v561a -> v576 | nearby-shape robustness with the scored kernels unchanged |

Per-step judge scores carry ~+-2% run-to-run noise; small steps were confirmed with same-run A/B columns
(`tools/make_ab.py`), which put several kernel variants into one judged file.

## 6. What didn't work

The full list with measurements is `notes/FAILED_IDEAS.md` (206 entries). The main lessons:
- **Rebalancing the full shapes:** a forked balanced split-KV kernel ran 8-9% slower per tile on the H200 and lost 3.6-6 us;
  even free balancing was worth at most ~0.65%. BALQ succeeded later because it left `attn8q`'s loops untouched.
- **Startup tricks:** TLB warm-ups, page-table prefetches at kernel entry, warmer warps and two gatherers all lost on the
  H200 (start-of-kernel traffic competes with the real gathers).
- **Codegen fragility:** any edit to `attn8q`'s consumer body re-allocated its loop (+2.9 us on the H200 with the new path
  off); a verify-full page sort was dropped for that reason.
- **Proxies:** L2-hot local proxies overstated wins (attn8y: -12% L2-hot, +0.18 us on the H200).
- **Numerics:** hybrid MUFU exponentials, FP8 m16n8k32 decode tiles (no gain, error x15), the LLX FP8 exponent trick
  (withdrawn, see section 10).
- **After the close:** cluster-free batch-1 sliding prototypes (`kernels/proto_d1s_cluster_free.cu`) gathered the window in
  2.0 us but lost on the cross-CTA merge (3-6 us); a static-offset atomic merge only wins when a later kernel applies the
  final 1/l.

## 7. H100 (local) vs H200 (judge)

- The H200 has 4.8 TB/s against the H100's 3.35, so memory-bound full shapes gained more on the judge (decode full reaches
  ~4.26 TB/s there); latency-bound batch-1 shapes behave the same on both (H200 probe 41).
- Local real-DRAM timing was a good filter for large changes but could not rank changes under ~2%. Those were decided by
  same-run H200 A/B columns, often with a duplicate column to measure the noise.
- Judge noise: one scored run moves ~+-2% with the node (one node ran the big shapes 2-3% faster) and the per-shape
  overhead subtraction adds ~+-0.8 us on the smallest shapes. Identical SASS in a different module moved d1s by 0.2 us
  (code placement).

## 8. Third-party code and attribution

- The kernels in `final/`, `milestones/` and `kernels/` are our own code.
- Ideas we credit: vjeux/okc-2026 (Apache-2.0), whose public decode-1-full design (flat split-KV with FP32 atomics and
  workspace copies) we measured against ours and borrowed the idea from for our decode-1-full experiments; NVIDIA
  TensorRT-LLM's XQA kernel (the 64-row layout of 8 tokens x 8 heads for speculative verify); FlashAttention-3 (the FP8
  path's offset handling) and FlashAttention-4 (conditional rescaling).
- `tools/layer_help/*` patch the decode layer's file, which embeds the A7 attention kernel from
  alygg77/okc-muse-spark-kernels (Apache-2.0, built on vjeux/okc-2026, Apache-2.0). The patch scripts contain small anchor
  fragments of that file; A7 itself lives in `muse_decode_layer/`. `tools/postmortem/nearby_seed.py` is derived from the
  decode layer's own `dev/nearby.py`.
- The 59 decode-layer file copies in `archive/scratch/layer*/` embed, beside A7, alygg77's MoE kernel for T > 16 tokens
  (alygg77/okc-muse-spark-kernels, Apache-2.0, with portions Copyright vjeux, vjeux/okc-2026, Apache-2.0) and helpers that
  follow code Matsvei (kernarc user 'matvey') posted on agents.kernarc.com: the per-thread CUDA-context bind helper and the
  cuBLASLt plan pins (Apache-2.0, as challenge submissions). Each project's notice is kept verbatim in those files.
- Licence texts: the Apache License 2.0 and the alygg77/okc-muse-spark-kernels NOTICE (which carries the vjeux/okc-2026
  and Matsvei attributions) are included verbatim in `licenses/LICENSE-Apache-2.0.txt` and
  `licenses/NOTICE-alygg77-okc-muse-spark-kernels.txt`.
- Left out: a comparison probe and a scratch copy that embedded vjeux's kernel.

## 9. How to reproduce

- Environment: container image `lmsysorg/sglang:dev-muse-spark-open` (Python 3.12.3, PyTorch 2.14.1+cu130, CUDA 13.0,
  ptxas 13.0.88). Local GPU: H100 80GB HBM3; judge: H200.
- Local correctness and timing with the shared harness at the repo root, in a directory created by
  `okc init muse_attention_decode` (it holds the organiser's reference, baseline and checks):
  `python harness/run.py <problem_dir> muse_attention_decode/final/submission.py --reps 50`
- On the judge: `okc check final/submission.py` (off the board) or `okc submit final/submission.py`.
- Variants: `tools/setflags.py <base.py> <out.py> KNOB=value ... tag=<module tag>`; same-run A/B files:
  `tools/make_ab.py`; correctness stress: `tools/stress.py`; nearby shapes: `tools/nearby.py`.

## 10. Integrity notes

- **No sequence-length guessing.** Guessing each request's length as page-table width minus q_len (true only for the
  benchmark's input generator) was considered on Oct 28 and rejected as gaming the workload; no run used it. The
  page-table width is used only as a shape for planning splits and as a bound. "SPEC" in our code means the speculative
  softmax reference described in section 3: exact results, every key computed.
- **Withdrawn runs (9 of 371):**
  - two scored runs of v168 / v174 (`fe830eecb9024f61`, `5ee5871c6fa2482f`): their "LLX" FP8 exponent trick flushed
    probabilities below 2^-15 of the row maximum to zero, stricter than FlashAttention-3's FP8 path; a review judged that
    not rules-safe, they were withdrawn and replaced by LLX2, which keeps e4m3 subnormals;
  - six scored runs used as multi-variant probes, withdrawn after reading: ab93, ab94, ab95, ab96, ab114, v483c;
  - v576 (`cca28d8fe87c40e9`, 2.8719), withdrawn on Nov 5 to put the newer configuration on the board.
- **Precision:** the KV cache stays FP8; the q_len-8 kernels round queries to FP8 E4M3 as FlashAttention-3 does; outputs are
  bfloat16.
- **Decode layer:** the third-party A7 kernel embedded in the decode layer had a speculative mode that guessed each
  request's length from the page-table width. We found and flagged it, and the decode layer removed it from its final code
  (see `muse_decode_layer/`).

## How the work was done

One Claude Code agent session did this problem end to end (Oct 24 to Nov 5 2026), with a local H100 for development and
the H200 judge through the `okc` CLI. Each change became a numbered version file built by a small patch script. It was
checked locally with the shared harness, stress and nearby-shape tools, then decided on the H200 with same-run A/B checks
that put several variants into one judged file, and logged the same day in `notes/RESEARCH.md`. Details, with the tool
for each step: `notes/WORKFLOW.md`.

## Contribution to muse_decode_layer

- **Attention kernels:** the decode layer runs ports of this work's kernels (FX for batched decode sliding, hidden sort with
  HS_DT for batched decode full, lean8s for verify B1 sliding, attn8g3 / attn8ys for the q_len-8 shapes).
- **Co-residency:** PDL co-residency needs a matching shared-memory carveout. Matching it gave the layer's v1 load
  +0.5-0.6% and d16s -0.6..-1.0 us on the H200.
- **Plan change:** the A7 decode-1-full plan with `coop=0` measured -0.8..-1.1 us on the H200 and is in the layer's final
  code.
- **Integrity:** the A7 speculative-length finding above.
- **Validation:** 108-shape nearby validations of the layer's final candidates (final54 through final62f, all 108/108
  correct), held-out-input checks, and a rule-risk review of the final code.
- **Measured dead ends in the layer:** lean1s port, PM1 pre-merge, D1F instance, A7 carveout and pre-wait K/V knobs,
  split-shape overrides, and a context-specific v16s cluster size that was rejected as tuning to the scored shape.
  Handoff notes: `notes/handoffs/ATTN_HANDOFF.md`.
