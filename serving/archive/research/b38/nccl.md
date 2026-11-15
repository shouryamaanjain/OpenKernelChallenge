# NCCL numbers for sizing the pipelined SP collectives (Batch 38)

**Labels:**
- R = read in a source (linked).
- R2 = read only in a search summary or secondary page.
- E = my inference.
- M = measured by the coordinator (rig) or read from the judge image / logs.

**The judge's stack (M):**
- NCCL 2.30.7 (`nvidia-nccl-cu13 2.30.7`; judge startup log: "sglang is using nccl==2.30.7"); torch 2.14.1+cu130.
- 8 x H200, NVLink 4 / NVSwitch (same fabric as H100 SXM: 900 GB/s bidirectional per GPU, R2).
- No NCCL INFO lines in the returned startup logs. **The algorithm, protocol and channel count NCCL picks on the judge
  are not observable from what we get back**; everything below about selection is inference.

## 1. Bus bandwidth against message size (8 MB - 512 MB)
| Source | Setup | Number | Label |
|---|---|---|---|
| [NCCL NVLink bandwidth blog](https://wayne.is-a.dev/blog/nccl-nvlink-bandwidth/) | 4 x H100 SXM NVSwitch, NCCL 2.18.3, nccl-tests | peak busbw: all-gather **344 GB/s**, reduce-scatter **350 GB/s**, all-reduce 366 GB/s | R |
| same page | 4 x H100, NCCL 2.29.2 | 16 MB busbw **247-248 GB/s** eager (329 with symmetric buffers), collective not named | R |
| research/intel.md E3-3 (NCCL #1281 / nccl-tests #326 summaries) | 8 x H100 | reduce-scatter about **360 GB/s**, all-gather about **350 GB/s** at large sizes | R2 |
| [Spheron benchmark post](https://www.spheron.network/blog/nccl-allreduce-benchmark-h100-vs-h200-vs-b200-scaling-2026/) | single-node H100 NVLink 4 | all-reduce 450-480 GB/s busbw at large sizes (unsourced) | R2 |
| [TokenWeave](https://arxiv.org/html/2505.11329v1), Fig. 6 | 8 x H100, reduce-scatter at hidden 8192, bf16 | "smaller communication sizes achieve much lower bandwidths" (no numbers in the text) | R |

My curve for 8 x H200, ring, Simple protocol (E, anchored on the rows above):

| Total size per call | 256 MiB | 128 MiB | 64 MiB | 32 MiB | 16 MiB |
|---|---|---|---|---|---|
| busbw | 350 GB/s | 340 | 320 | 290 | 250 |
| Time (S x 7/8 / busbw) | **0.671 ms** | 0.345 | 0.184 | 0.101 | 0.059 |

- The all-gather of the qkv input and the reduce-scatter of the o_proj output are both 256 MiB at 16,384 rows
  ([16384, 8192] bf16), so each is about **0.67 ms** per layer unsplit.
- The two are about 83 ms of a 0.637 s chunk (13%). That is lower than Batch 37's 16-20%, which also counted the MoE
  pair.

**Per-call latency at small sizes (R):** small-message floor 16.8 us (all-gather), 21.4 us (reduce-scatter) and
22.7 us (all-reduce) on 4 x H100, NCCL 2.18.3. All-reduce eager 23.1 us against 13.7 us in a CUDA graph.

**So per sub-collective (E):** at the sizes P can reach (>= 32 MiB per call), the fixed part is 10-20% of a call.
That makes P = 8 (32 MiB calls) pay about 20% more transfer time in total than one call, and P = 4 (64 MiB calls)
about 10%.

## 2. Algorithm and protocol NCCL picks for all-gather / reduce-scatter
**Algorithms (R, [env docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)):**
- `NCCL_ALGO` accepts Ring, Tree, CollnetChain/Direct, NVLS (2.17+), NVLSTree, PAT (2.23+). Default unset: the tuner
  chooses by topology.
- NVLS (NVLink SHARP) needs third-generation NVSwitch + Hopper. `NCCL_NVLS_ENABLE` defaults to 2; per the docs,
  2.29+ behaves as 1 (fail if resources cannot be allocated), and 2.27-2.28 silently fell back.
- [Demystifying NCCL](https://arxiv.org/html/2507.04786v2) (NCCL 2.19): NVLS also covers ReduceScatter and AllGather
  (R).

**NVLS against ring for these two (R, [NCCL #1083](https://github.com/NVIDIA/nccl/issues/1083), maintainer):**
- ReduceScatter: NVLS sends S and receives S/N per GPU; ring sends and receives (N-1)S/N.
- AllGather: NVLS sends S/N and receives S; ring the same (N-1)S/N each way.
- The larger direction sets the time, so NVLS reduce-scatter is "expected" to be slower on one node.
- **So on 8 x H200 the tuner most likely picks Ring for both at these sizes (E).** PAT targets one rank per node
  across nodes (E); it does not apply.

**Protocols (R, Demystifying NCCL):**

| Protocol | Bandwidth | Per-hop latency |
|---|---|---|
| LL | 25-50% of peak | about 1 us |
| LL128 | about 95% of peak | about 2 us |
| Simple | near peak | about 6 us |

- Buffers: Simple 512 KiB slots and 4 MiB per channel.
- LL/LL128 are chosen for small messages, Simple for large; no published size thresholds.
- **At 32-256 MiB per call the choice is Simple (E):** LL128's buffers (about 4.8 MB per channel) and LL's 50% cap
  only win at a few MB.
- Exact thresholds would need `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING`, which we cannot set on the judge.

## 3. CUDA blocks NCCL holds
- **Grid:** one CTA per channel, "Each channel is launched as a separate CUDA block that runs on its own SM";
  the tuner reduces channels for small messages (R, Demystifying NCCL).
- **Caps:** `NCCL_MIN_CTAS` / `NCCL_MAX_CTAS` replace the old channel variables; default "undefined", up to 64
  since 2.25 (R, env docs).
- **No published default** for 8 x H100 ring all-gather / reduce-scatter. One public 8-rank log shows "16 coll
  channels" (R2, unknown GPU).
- **My estimate: 16-32 CTAs per collective on 8 x H200 at these sizes (E)**, i.e. 12-24% of the 132 SMs while a
  sub-collective runs.
- **Controls from Python (M, torch 2.14.1 in the judge image):** `ProcessGroupNCCL.Options().config` has
  `max_ctas`, `min_ctas`, `nvls_ctas`, `cta_policy`, `blocking`; `Options` has `is_high_priority_stream`. A dedicated
  communicator for the side collectives can therefore cap its CTAs without any env var.
- **Zero-SM collectives** (R, [NCCL 2.30.7 notes](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-30-7.html)):
  "Added hierarchical zero-SM collectives, AllGather and All2all, that use ... Copy Engines for intra-node
  communication", enabled "with the NCCL_CTA_POLICY_ZERO flag".
  - The [2.28 blog](https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/)
    shows copy-engine all-gather above SM all-gather on Blackwell (about 780 against 620 GB/s peak), and none for
    Hopper (R).
  - Whether it needs symmetric window registration is stated only by a secondary page (R2).
  - Reduce-scatter has no copy-engine form; it needs SMs to add.

## 4. What overlapping a compute kernel does to a collective, and the reverse
- **[PyTorch async-TP post](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
  (R):** NCCL's kernels use SMs to move data over NVLink, and "the observed slowdown can exceed the percentage of
  resources consumed by the communication kernels" because the SMs they take "can tip the balance, causing the
  matmul kernels to execute an extra wave". Splitting a matmul adds wave-quantization loss; their mitigation is "two
  symmetric streams that alternate roles". Copy-engine `cudaMemcpyAsync` transfers "do not require any SMs".
- **[TokenWeave](https://arxiv.org/html/2505.11329v1) (R):**
  - "16-20 SMs used by communication in prior work".
  - Multimem all-reduce saturates NVLink with "6-8% of SMs on the H100".
  - Naive even splits cost waves (300 CTAs -> 3 waves unsplit, 4 split); fixed by uneven "smart" splits.
  - Fused-overlap baselines lost "50+%" at 1K tokens.
  - Up to 1.28x latency on 8 x H100 (MLSys 2026 version).
- **[NVIDIA forum user report](https://forums.developer.nvidia.com/t/compute-communication-overlap-causes-severe-gemm-performance-degradation-because-of-tail-effect/337991)
  (R2, search summary; the page returned 403):** on H100, a GEMM overlapped with an all-gather whose kernel held 24
  blocks fell from about 80% to about 47% MFU, the GEMM's tail running as an extra wave.
- **[env docs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) (R):** `NCCL_MEM_SYNC_DOMAIN`
  default 1 (remote), so NCCL's kernels do not share memory-sync domain fences with compute kernels on sm90.
- **[NCCL #1083](https://github.com/NVIDIA/nccl/issues/1083):** nothing on overlap.
- **No published H100/H200 number for how much a ring all-gather slows next to a GEMM on another stream.** I model
  the collective at 1.0-1.1x and the GEMM at 1.0-1.7x (E). 1.7x is the forum case.

## 5. Per-layer estimate and the P I would ship
**Model:** `pipeline_model.py` (log `pipeline_model.log`), an event simulation of the two streams.
- qkv: sub-GEMM b waits for sub-all-gather b and sub-GEMM b-1.
- o_proj: sub-reduce-scatter b waits for sub-GEMM b and sub-reduce-scatter b-1.
- Collective times from the curve above.
- GEMM side: the coordinator's H100 measurements at P = 4 (qkv 0.919 ms with the 0.10 ms reorder copy; o_proj
  0.515), interpolated for P = 2 / 8 (qkv 0.904 / 0.952, o_proj 0.468 / 0.600, E).
- alpha = GEMM slowdown while both streams run; beta = collective slowdown.

| alpha, beta | qkv P1 / P2 / P4 / P8 (ms) | o_proj P1 / P2 / P4 / P8 (ms) | Layer P1 / P2 / P4 / P8 (ms) | Saved per 16K chunk P2 / P4 / P8 |
|---|---|---|---|---|
| 1.0, 1.0 | 1.463 / 1.249 / 1.103 / 1.053 | 1.079 / 0.925 / 0.863 / 0.885 | 2.542 / 2.174 / **1.965** / 1.938 | 23 / **36** / 37 ms |
| 1.2, 1.1 | 1.463 / 1.313 / 1.203 / 1.183 | 1.079 / 0.950 / 0.905 / 0.942 | 2.542 / 2.263 / **2.108** / 2.125 | 17 / **27** / 26 ms |
| 1.4, 1.1 | 1.463 / 1.358 / 1.276 / 1.276 | 1.079 / 0.955 / 0.912 / 0.952 | 2.542 / 2.313 / **2.187** / 2.228 | 14 / **22** / 19 ms |
| 1.7, 1.1 | 1.463 / 1.406 / 1.352 / 1.374 | 1.079 / 0.970 / 0.948 / 1.022 | 2.542 / 2.376 / **2.300** / 2.396 | 10 / **15** / 9 ms |

**Ship P = 4** (`min(4, bytes // 64 MiB)` as written: 4 at 16,384 rows, 2 at 8,192).
- It is best or tied at every contention level.
- P = 8 only ties when contention is nil, and loses as soon as the GEMM pays for sharing SMs.
- P = 2 leaves about a third of the saving.
- Of the two halves, the o_proj side is the more robust (its saving is set by the reduce-scatter, not the GEMM);
  qkv carries the contention risk.

**What it buys (E):** 15-36 ms per 16K chunk = -2.4..-5.7% of the 0.637 s chunk, i.e. **+1.5..+3.6% score** through
Batch 37's chunk sensitivity (-5% chunk = +3.16%).

**What the judge check reads:**
- One 32-user check. TTFT first p90 tracks the chunk 1:1: expect **79-82 s** (from 84.0).
- **No gain** at >= 83 s.
- **Contention is the problem** if TTFT first is above 82 s while the all-turn p90 is unchanged: try a high-priority
  side stream, then a dedicated side communicator with `max_ctas` 8-16.

## Sources
- [NCCL NVLink bandwidth blog (H100 nccl-tests)](https://wayne.is-a.dev/blog/nccl-nvlink-bandwidth/)
- [NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- [NCCL 2.30.7 release notes](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-30-7.html)
- [NCCL 2.28 device API and copy-engine collectives](https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/)
- [NCCL issue #1083 (NVLS reduce-scatter on one node)](https://github.com/NVIDIA/nccl/issues/1083)
- [Demystifying NCCL (arXiv 2507.04786)](https://arxiv.org/html/2507.04786v2)
- [TokenWeave (arXiv 2505.11329)](https://arxiv.org/html/2505.11329v1), [MLSys 2026 listing](https://mlsys.org/virtual/2026/oral/3744)
- [PyTorch async tensor parallelism](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
- [NVIDIA forum: overlap and GEMM tail effect](https://forums.developer.nvidia.com/t/compute-communication-overlap-causes-severe-gemm-performance-degradation-because-of-tail-effect/337991)
- [Spheron NCCL benchmark post](https://www.spheron.network/blog/nccl-allreduce-benchmark-h100-vs-h200-vs-b200-scaling-2026/)
