# Faster Muse Spark serving on 8× H200—without large weight replication

## Executive conclusion

For the supplied TP8/EP8 deployment, I would prioritize **removing exposed scheduling/copy waits, reusing the replicas already resident, and reducing activation-communication overhead**. I would not port full AsyncEP/DWDP, replicate attention weights, or pursue another full megakernel.

The main findings are:

1. **The correct communication baseline is approximately 476 MiB sent per GPU per layer per 16K-token prefill chunk**, not a conventional TP baseline that still includes an output-projection ReduceScatter. Your replicated output projection and head All-to-All already removed part of that cost.
2. **Muse’s QKV projection also produces an output gate.** Including that gate makes the full BF16 projection matrix 288 MiB per layer. Omitting it substantially overstates the attractiveness of projection-weight streaming. The implementation uses `QKVOGateParallelLinear`, not just Q/K/V projections. [executive_conclusion[0]] [35]
3. **Full expert-weight gathering fails the memory and bandwidth tests.** A typical NVFP4 layer requires fetching about 6.272 GB of missing weights per rank; double buffering requires 12.544 GB. Streaming smaller expert groups fits memory but does not remove the transfer-volume problem.
4. **No-weight-movement balancing is useful only where a second resident copy already exists.** It cannot fix a uniquely owned hot expert without changing the routing or moving weights. The useful next step is a per-step split over your existing replica/lending arrangement—not another static placement algorithm.
5. **Copy-engine activation communication is the best architectural experiment.** It offers a genuine workaround to the rejected “overlap NCCL with GEMM” approach: replace selected communication kernels with peer copies, rather than merely run SM-consuming NCCL kernels concurrently. Its H200 benefit remains unmeasured.
6. **Several small post-v0.5.23 fixes are worth auditing, but most are conditional.** LayerNorm-SP thresholding is merged; native DFlash KV-write batching, Marlin tile-density correction, and several HiCache fixes were still proposals at the research snapshot. Blackwell and AMD results must not be presented as H200 gains.

There is **no primary-source-supported, drop-in 2× improvement** satisfying all the constraints. A **5–10% whole-workload improvement is a reasonable experimental objective, not a forecast**. Even that requires finding an exposed cost in this particular implementation; overlapping ceilings below must not be added together.

**Research snapshot:** sources inspected through November 16, 2026. SGLang v0.5.23 was published on **November 2, 2026**, not October 28. [executive_conclusion[1]] [6]

---

## 1. Interpretation and performance model

I use three labels throughout:

- **M — measured:** a published measurement, with its original hardware and workload.
- **S — stated:** an implementation property or author claim, without a matching measurement for your workload.
- **I — inferred:** arithmetic or a proposed design derived from your profile. It is not an observed speedup.

“Lossless” also needs two distinctions:

- **Representation-preserving:** no quantization, approximation, changed expert selection, or changed model.
- **Bitwise execution-preserving:** the same floating-point rounding and reduction order.

A routing or GEMM-dispatch change can satisfy the first and fail the second. Where strict identity is required, those candidates remain gated on exact-output testing; unchanged precision alone is insufficient.

### Whole-workload conversion

Your midpoint first-prefill profile sums to approximately:

\[
3.6+1.1+1.35+0.6+1.75+0.9=9.3\text{ ms/layer}.
\]

At concurrency 32, first prefill occupies 60% of wall time. If a change saves \(\Delta\) milliseconds per first-prefill layer, the estimated whole-workload speedup is:

\[
G=\frac{1}{1-0.60\Delta/9.3}.
\]

| First-prefill saving | Whole-workload speedup, I |
|---:|---:|
| 0.168 ms/layer | 1.0109× |
| 0.227 ms/layer | 1.0149× |
| 0.50 ms/layer | 1.0333× |
| 0.70 ms/layer | 1.0473× |
| 0.75 ms/layer | 1.0508× |
| 1.20 ms/layer | 1.0839× |

A 20% faster first-prefill phase gives only **1.111× overall** under this mix. These estimates do **not** transfer unchanged to concurrency 1–4, where decode occupies 40–55% of wall time.

Your objective is **total tokens/s/GPU**. Many published results below measure output tokens/s, interactivity, SLO-constrained capacity, or a kernel score. They are not interchangeable.

---

## 2. Ranked candidates

This is an implementation-priority ranking, conditional on the activation gate in each row. Memory and patch-size estimates are **I**, refer to the minimal production path, and exclude tests. A full upstream PR can be much larger.

| Priority | Candidate and affected component | Evidence and estimated benefit for this setup | Extra device memory / code | Losslessness and activation gate |
|---|---|---|---|---|
| **1** | **Remove a demonstrably active cache or synchronization pathology**: SWA-prefix retention, host-blocking write-back, duplicated communicator buffers | Potentially larger than kernel tuning, but **no unconditional TPS estimate**. The relevant upstream reports show cache-hit collapse or exposed scheduler waits, not a universal H200 improvement. | Often zero or negative memory; a narrow fix can be small, but some complete PRs span Rust/Python or several communicator consumers | Only if the affected cache/HiCache path is actually enabled. Do not introduce a host tier merely to use these fixes. #50416, #50469 |
| **2** | **Threshold LayerNorm SP by actual pass size**, especially isolated 750-token later extends | **M:** 7–17% latency reduction below 1,024 tokens on 4× GB300. **I:** if all of your 14% later-prefill time qualified, whole-job gain would be about **1.010–1.024×**. Batched later extends often do not qualify. | Approximately zero incremental memory; roughly 2–4 KB for a narrow adaptation | Representation-preserving; preserve the existing norm kernel. Merged as #48947. [2_ranked_candidates[0]] [65] [2_ranked_candidates[0]] [65] |
| **3** | **Per-step route splitting over already resident expert replicas** | **I:** eliminating the 3.6→2.9 ms slow-rank gap has a **1.047× whole-job ceiling**. This is a ceiling, not expected attainment. | Small counters/route metadata; approximately 5–10 KB if existing routing and replica maps are reusable | No new weights or placement. Exactness depends on GEMM shape and finalization/reduction order. Relief supports the fixed-placement split principle, not a ready-made Muse/H200 speedup. [2_ranked_candidates[1]] [17] |
| **4** | **Correct Marlin’s EP tile-density estimate—only on a live fallback path** | **M:** pinned serving-frontier score **1.0155×**, with a regression at four users. Your custom Hopper expert kernel may bypass it entirely, yielding **zero benefit**. | Essentially no memory; production change is tiny | No precision change, but published numerical checks do not establish bitwise identity. Open #50508. [2_ranked_candidates[2]] [25] |
| **5** | **Copy-engine activation gathers with two-way compute/communication overlap** | **I experimental target:** recover 0.50–0.75 ms/layer of exposed work, giving **1.033–1.051× overall**. No source measures this design on your H200 configuration. | Approximately 128–256 MiB staging; 5–10 KB only if existing peer mappings/events can be reused | Copies are bit-preserving; do not change GEMM/norm arithmetic. Must show real CE execution and overlap under the 700 W cap. Inspired by TokenWeave’s scheduling and DWDP’s peer-copy mechanism, not a direct port. [2_ranked_candidates[3]] [18] [2_ranked_candidates[4]] [11] |
| **6** | **Rank-deduplicated sparse MoE activation exchange**, replacing pooled AG/RS | **I:** under uniform top-8 routing, MoE traffic falls from 224 to **148.25 MiB/rank/layer**. At an assumed effective 350 GB/s, the byte-only ceiling is approximately **1.015× overall**, before packing and metadata. | Approximately 0.15–0.30 GB scratch; 5–10 KB only with existing IPC/routing infrastructure | Serious reduction-order gate: returning one rank partial can change floating-point results. If preserving the original order requires returning each route separately, savings can disappear. |
| **7** | **Layer-streamed TP4/sequence-DP2 QKV+gate projection**, leaving attention/KV TP8 | **I:** 476→420 MiB/rank/layer at 16K. Byte-only estimate at 350 GB/s gives **1.011× overall**. This is much smaller than a naïve replication estimate. | Approximately 0.15–0.25 GB; 5–10 KB only with reusable subgroup/IPC machinery | No format change, but different GEMM dimensions can change rounding. Must include the output gate and transpose back to the existing head owners. |
| **8** | **Batch native DFlash/DFlash2 context-KV stores across draft layers** | **M:** substantial cache-writer microbenchmark gains on H20; **all reported whole-generation changes were below 1%** on the tested Qwen pairs. No Muse whole-model result. | Descriptor storage rather than another full KV copy; minimal production subset roughly 6–10 KB | Projection, RMSNorm and RoPE numerics are unchanged; native FP16/BF16 only, with fallbacks. Open #50084. [2_ranked_candidates[5]] [4] [2_ranked_candidates[5]] [4] |
| **9** | **DFlash context-projection overlap with acceptance/sampling** | Timing is unverified. It avoids the specific NCCL-vs-GEMM contention objection, but overlap may be tiny at greedy sampling. | Small stream/event plumbing if safe to reuse existing storage | The relevant bundle was closed without merging; use only the isolated idea, not the whole bundle. #47807. [2_ranked_candidates[6]] [10] |

### Gain per additional GB

Zero- or negative-memory fixes should be evaluated first when their activation gate is met; their gain/GB ratio is not meaningfully defined. Among the speculative memory-consuming candidates:

| Candidate | Conditional whole-job gain | Approximate gain per extra GB, I |
|---|---:|---:|
| CE activation overlap | 3.3–5.1% target, unmeasured | Roughly 12–39 percentage points/GB |
| Sparse rank exchange | Approximately 1.5% byte-only ceiling | Roughly 5–10 points/GB |
| TP4/DP2 QKV streaming | Approximately 1.1% byte-only ceiling | Roughly 4–7 points/GB |

These are **screening ratios, not performance predictions**. They exclude contention, packing overhead, graph changes, and numerical-identity constraints.

---

## 3. Exact communication accounting

### 3.1 Existing baseline

Assumptions: BF16 activations, eight ranks, 16,384 tokens, hidden size 8,192, pooled hidden size 4,096. Counts are **bytes sent per rank**, excluding local copies, metadata and protocol overhead. Receive volume is the same.

| Operation already present | Sent/rank/layer |
|---|---:|
| Hidden-state AllGather | \(\frac78\times16384\times8192\times2\) = **224 MiB** |
| Head All-to-All associated with replicated output projection | \(\frac78\times\frac{16384\times8192\times2}{8}\) = **28 MiB** |
| Pooled-activation AllGather | **112 MiB** |
| Pooled-output ReduceScatter | **112 MiB** |
| **Total** | **476 MiB sent + 476 MiB received** |

Thus:

- Endpoint TX+RX: **952 MiB/rank/layer/chunk**.
- Aggregate sent across the node: **3,808 MiB/layer/chunk**.
- Across the 74,160-token first prompt, assuming linear payload accounting: **2,154.55 MiB sent/rank/layer**.

A baseline retaining a normal output-projection ReduceScatter would be larger. **That is not your baseline**, because replicated O plus head All-to-All is already implemented.

### 3.2 TokenWeave: useful principle, not a byte reduction here

TokenWeave splits token work into at most two wave-aware pieces and overlaps communication plus normalization for one piece with computation for the other. Its fused AllReduce–RMSNorm uses ReduceScatter, local normalization, and AllGather. It exploits Multimem/NVSHARP to keep communication SM usage low. [3_exact_communication_accounting[0]] [18] [3_exact_communication_accounting[0]] [18]

However:

- Your critical path is not simply the paper’s conventional pair of TP AllReduces.
- Applying its scheduling principle does **not automatically reduce the 476 MiB**.
- Its benefit comes from reduced exposed time and HBM/kernel overhead, not elimination of the logical network payload.
- The released implementation is BF16-only and has model/compile limitations. [3_exact_communication_accounting[0]] [18] [3_exact_communication_accounting[0]] [18]

**A workable adaptation:** split one existing activation gather into two contiguous token regions, perform peer copies through CE-capable paths, and launch the existing GEMM on a completed region. Reuse existing peer mappings rather than importing TokenWeave’s entire communicator.

This differs materially from rejected NCCL overlap: the communication payload need not consume a persistent set of SMs. It can still lose through HBM, link, power, or enqueue contention. An API call named `cudaMemcpyAsync` is not proof of the desired engine path—confirm it in the trace.

Reference implementation: `microsoft/tokenweave/csrc/tokenweave_fused_kernels.cu`. Its RMSNorm/reduction implementation must not replace your existing arithmetic without identity testing. [3_exact_communication_accounting[1]] [26] [3_exact_communication_accounting[2]] [53]

### 3.3 Helix: the wrong workload for a direct transplant

Helix addresses **multi-million-token decode**, where reading the long KV cache becomes dominant. It uses KV parallelism for attention, switches the FFN sharding strategy, and overlaps communication through HOP-B. The paper explicitly replicates QKV projection work across KV-parallel ranks to avoid a pre-attention query gather. [3_exact_communication_accounting[3]] [28]

That does not provide a free solution for a 74K first prefill:

- The published evaluation is a **GB200 NVL72 simulation-based study**, not an H200 implementation result for this model.
- Exact attention requires communication of partial attention results/softmax statistics.
- Replicating the full projection weights violates your memory limit.
- A temporary projection-only hybrid is possible, but needs the accounting below. [3_exact_communication_accounting[3]] [28]

### 3.4 Projection-only hybrid: include the output gate

For Muse:

\[
Q=8192,\quad K=1024,\quad V=1024,\quad O_{gate}=8192.
\]

The projection produces **18,432 columns**, and its BF16 weight matrix occupies:

\[
8192\times18432\times2=288\text{ MiB/layer}.
\]

Permanent full replication adds:

\[
(1-1/8)\times288\times62=15.258\text{ GiB/rank},
\]

consistent with your approximately 16 GB rejection. The gate is applied in the attention-output path; it cannot simply be omitted from communication or reconstruction. [3_exact_communication_accounting[4]] [35] [3_exact_communication_accounting[4]] [35]

**Proposed hybrid, I:** retain TP8 attention/KV and your current O/expert paths. For projection only, use TP degree \(t\) and sequence-DP degree \(d=8/t\). Gather the layer’s missing projection shards, compute a token partition, then transpose Q/K/V/gate results to the existing TP8 head owners.

For a chunk of \(T\) tokens, sent bytes per rank are:

\[
C=\frac{t-1}{t}\frac{T}{d}(8192)(2)
+288\text{ MiB}\left(\frac1t-\frac18\right)
+\frac{d-1}{d}\frac{T}{8}(18432)(2)
+252\text{ MiB},
\]

where the final 252 MiB is your unchanged head-A2A plus pooled AG/RS at 16K.

| Projection layout | Hidden AG | Weight fetch | QKV+gate transpose | Unchanged traffic | Total at 16K |
|---|---:|---:|---:|---:|---:|
| Existing TP8 | 224 MiB | 0 | 0 | 252 MiB | **476 MiB** |
| TP4 / sequence-DP2 | 96 MiB | 36 MiB | 36 MiB | 252 MiB | **420 MiB** |
| TP2 / sequence-DP4 | 32 MiB | 108 MiB | 54 MiB | 252 MiB | **446 MiB** |
| TP1 / sequence-DP8 | 0 | 252 MiB | 63 MiB | 252 MiB | **567 MiB** |

The **byte-count crossovers**, not latency crossovers, are approximately:

- TP4/DP2: **6,411 tokens/chunk**.
- TP2/DP4: **12,822 tokens/chunk**.
- TP1/DP8: **25,645 tokens/chunk**.

Therefore full per-layer QKV replication is unattractive at your 16K chunk size. TP4/DP2 is the only variant worth an early experiment.

A conservative pair of complete TP4 projection-weight banks is **144 MiB**, before activation scratch. The expected savings are nevertheless modest: 56 MiB at an assumed 350 GB/s is only **0.168 ms/layer**. Do not stream O weights: your O projection is already replicated.

### 3.5 Rank-deduplicated sparse MoE exchange

A useful alternative to pooled AG/RS is **not** a naïve top-8 token All-to-All.

For each token:

1. Determine the distinct ranks owning its selected experts.
2. Send its 4,096-wide pooled input **once per destination rank**.
3. Compute all that rank’s selected expert routes.
4. Return one rank-local partial, if the finalization semantics permit it.

For \(m_t\) remote destination ranks per token, aggregate node traffic is:

\[
2\times4096\times2\times\sum_t m_t.
\]

Under uniform selection of eight distinct experts from 256, with 32 experts/rank:

\[
p(\text{a rank is touched})=1-\frac{\binom{224}{8}}{\binom{256}{8}}
=0.6618315.
\]

Expected distinct destination ranks are **5.29465**, and pooled MoE traffic becomes:

\[
224\text{ MiB}\times0.6618315=148.2503\text{ MiB/rank/layer}.
\]

Total traffic becomes approximately **400.25 MiB**, saving **75.75 MiB**.

Important qualifications:

- Real routing may be more or less concentrated; collect actual destination masks.
- Eight distinct destinations approach the existing dense traffic.
- Sending each expert route separately can be worse than the baseline.
- FP32 return partials increase traffic and can remove the benefit.
- Per-route normalization/finalization must occur at the original point. A nonlinear norm cannot be moved across a sum.
- A rank-local partial changes reduction grouping. **Strict bitwise identity may make this design inadmissible.**

DeepEP-style dispatch APIs are relevant infrastructure, but their existence does not establish this particular deduplication property or its benefit for your graph. [3_exact_communication_accounting[5]] [56]

---

## 4. Expert balancing without moving more weights

### 4.1 What can and cannot be balanced

If expert \(e\) has only one resident owner, changing the token permutation cannot move its work elsewhere while preserving the routing. The remaining options are kernel efficiency or moving/replicating weights—which you already explored.

Where expert \(e\) already has resident copies on ranks \(R_e\), a per-step split is useful. Let:

- \(n_e\): selected routes for expert \(e\);
- \(x_{e,r}\): routes assigned to resident rank \(r\);
- \(f_r\): load from non-replicated experts.

An optimistic fractional problem is:

\[
\min z,\qquad
f_r+\sum_e x_{e,r}\le z,
\quad\sum_{r\in R_e}x_{e,r}=n_e,
\quad x_{e,r}\ge0.
\]

Use measured tile/runtime costs rather than raw token counts where possible. Integer route counts and tile quantization make the realizable result worse than this fractional lower bound.

Useful lower bounds include:

\[
z\ge\frac{\text{total load}}8,
\qquad z\ge\max_r f_r,
\]

and, for any expert subset \(A\),

\[
z\ge\frac{\sum_{e\in A}n_e}{|\bigcup_{e\in A}R_e|}.
\]

The last bound identifies bottlenecks that no split over the current copies can solve.

### 4.2 Relief and metro: different objectives, different evidence

**Relief** is directly relevant to the distinction between placement and splitting. It performs clipped pairwise half-gap relaxations along the replica graph, leaving placement fixed. Its principal study uses two replicated slots per rank and specific graph placements; it is not an empirical bound for Muse’s 256-expert/top-8 routing. Its sub-microsecond headline is for a hardware engine, not a Python/JIT GPU planner. [4_expert_balancing_without_moving_more_weights[0]] [17] [4_expert_balancing_without_moving_more_weights[0]] [17] [4_expert_balancing_without_moving_more_weights[0]] [17]

**metro** is particularly relevant to decode: it optimizes **activated experts**, not merely route count, in the memory-bound regime. Its real-system evaluation uses Qwen3-30B-A3B on eight A100s; the much larger 1.98–4.11× fixed-TPOT results are simulations for larger models on B200 configurations. [4_expert_balancing_without_moving_more_weights[1]] [13] [4_expert_balancing_without_moving_more_weights[1]] [13]

For your decode profile, reducing the busiest rank from 11 to seven streamed experts gives an **11/7 = 1.57× ceiling on that weight-read component**, not on the complete 12 ms verify step. The four collectives and other kernels remain.

**Recommended implementation:** count route loads, calculate the fixed-copy lower bound, and split only over existing replicas. If the lower bound remains near the observed 3.6 ms slow-rank time, stop: another planner cannot create missing placement freedom.

---

## 5. Why full AsyncEP/DWDP does not fit—and what ISER contributes

### 5.1 Memory and transfer-volume test

Using your approximately 28 MB NVFP4 expert size:

| Quantity | Per GPU, per NVFP4 layer |
|---|---:|
| All 256 experts | **7.168 GB** |
| Existing local 32 experts | **0.896 GB** |
| Missing 224 experts | **6.272 GB** |
| Two missing-weight buffers | **12.544 GB** |
| Two buffers of eight experts each | **448 MB**, but unchanged total layer traffic |

At an assumed effective 350 GB/s, fetching 6.272 GB takes **17.92 ms/layer**—already longer than the complete 9.3 ms first-prefill layer. Smaller buffers solve capacity, not bandwidth.

For the BF16 boundary layers, using the corresponding 96 MiB/expert shape, missing weights are **21 GiB/layer/rank**, or **42 GiB** for two buffers.

Comparing weight traffic with the existing 224 MiB pooled AG/RS gives a rough byte crossover of **437,500 tokens in one chunk**. This is not the total conversation length. Your model executes 16K chunks, so it does not obtain a 74K-token overlap window.

Host streaming is worse. A published H200 host-transfer experiment reports approximately **57 GiB/s H2D** for a 500 MiB transfer; even the local 896 MB NVFP4 layer share would take approximately **14.6 ms**, before shared-host-bandwidth effects. This is a host-transfer result, not an H200 GPU-to-GPU CE measurement. Primary experiment.

### 5.2 What the papers actually establish

**MoE-Prefill / AsyncEP** gathers expert weights rather than shipping activations, with attention weights replicated and future layers gathered asynchronously. Its reported zero communication is **zero exposed/on-path communication**, not zero network traffic. It targets throughput-oriented, prefill-only workloads and can discard KV where prefix reuse is absent—neither assumption matches your full multi-turn serving job. [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[0]] [19] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[0]] [19]

Its crossover is calibrated from transfer time and achieved compute throughput; it is not a universal “long prompt” threshold. The implementation is based on vLLM 0.11.0 and is not a small SGLang patch. [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[0]] [19] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[0]] [19]

**DWDP** uses serial peer pulls through `cudaMemcpyAsync`, double buffering, and split local/remote weight consumption. Its approximately 16K crossover is measured for **DeepSeek-R1 on GB200 NVL72**, not Muse on H200, and against a different DEP communication baseline. It also requires replicated attention weights. [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[1]] [11] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[1]] [11]

The useful transferable ideas are:

- CE-based peer movement;
- consuming local and fetched weights without an extra merge;
- measuring exposed prefetch rather than quoting nominal overlap.

They do not make full DWDP admissible here. The implementation touches executor and C++/operator paths, including `_torch/pyexecutor/dwdp.py`, rather than being a 10 KB Python-only change. [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[2]] [24]

### 5.3 ISER-MoE: small helper banks, but not a new recommendation for your setup

ISER-MoE dynamically replicates only hot experts, using HALO-Q and in-switch multicast. This is much closer to your existing lending mechanism than full gathering.

For four helper slots with two shared banks, your 28 MB expert size implies approximately **224 MB** of helper storage. The paper’s different DeepSeek-V4-Pro expert size gives approximately **297 MB** for shared banks; a per-layer-resident configuration consumes much more. Do not mix those configurations. [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[3]] [20] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[3]] [20] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[4]] [14]

Nevertheless, the published implementation:

- targets DeepSeek-V4-Pro’s **384 experts/top-6**, not Muse’s 256/top-8;
- requires the MegaMoE NVFP4 DEP path and CUDA 13.1 or later;
- overlaps replication with a shared-expert window that Muse does not provide;
- has backend and CUDA-graph restrictions;
- is not a drop-in Hopper implementation. [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[3]] [20] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[3]] [20] [5_why_full_asyncep_dwdp_does_not_fit_and_what_iser_contributes[4]] [14]

Since hot-expert IPC lending is already implemented, **do not count ISER as another independent gain**. Its contribution is a comparison point for planner quality and publication bandwidth.

---

## 6. Post-v0.5.23 source audit

“Closed,” “merged,” “listed in a paper,” and “available in your installed wheel” are different states.

### 6.1 Merged changes worth inspecting

| Change | Status at snapshot | Applicability and implementation location |
|---|---|---|
| **#48947: LayerNorm-SP minimum tokens** | Merged November 12; confirmed in main history | Adds `--layernorm-sp-min-tokens`; decision must use the pass’s actual token count before entry scatter and agree at exit/graph dispatch. Inspect `layers/layernorm_sp.py`, `arg_groups/layernorm_sp_hook.py`, and Muse entry/exit calls. [6_post_v0_5_23_source_audit[0]] [65] [6_post_v0_5_23_source_audit[1]] [58] |
| **#49382: shared symmetric communicator workspace** | Merged November 13 | One per-group allocation for push/pull resources, with leases and capture-time finalization. Potential memory recovery, but no published MB saving for your setup. Inspect `symm_workspace.py` and communicator consumers. [6_post_v0_5_23_source_audit[2]] [64] [6_post_v0_5_23_source_audit[2]] [64] |
| **#49365: unified epoch-counter synchronization** | Merged November 11 | Correctness/maintenance improvement, not a demonstrated speedup: tested B300 timings were within ±0.8%. H200 multi-GPU tests passed. Do not partially mix old and new synchronization protocols. [6_post_v0_5_23_source_audit[3]] [66] [6_post_v0_5_23_source_audit[3]] [66] |
| **#47129: B200 projection eligibility and serving changes** | Merged November 7 in main history | Projection optimization is SM100-specific. The serving/scheduling and allocator pieces are separable ideas, but the complete B200 gain is not an H200 prediction. [6_post_v0_5_23_source_audit[4]] [63] [6_post_v0_5_23_source_audit[1]] [58] |
| **#50528: fix symmetric-memory fallback tests** | Merged November 14 | **Test-only correction**, not a production performance fix. It repairs tests coupled to unrelated rendezvous-call counts after #49382. [6_post_v0_5_23_source_audit[5]] [67] [6_post_v0_5_23_source_audit[5]] [67] |
| **#49704: AMD Muse prefill/decode optimization** | Merged in the inspected API history | MI355X FlyDSL attention/MoE/finalization work. Not usable as an H200 kernel patch. [6_post_v0_5_23_source_audit[6]] [42] [6_post_v0_5_23_source_audit[7]] [7] |

The shared-workspace PR also encountered H100 TP2 systems that advertised multicast support but could not map the required memory; the implementation probes and falls back. That is a relevant guard for any new multicast design. [6_post_v0_5_23_source_audit[2]] [64]

### 6.2 Open or unmerged proposals

| Change | Status / useful content | Why not blindly cherry-pick |
|---|---|---|
| #50084 | Open: batched native BF16/FP16 DFlash context-KV writer | Native layouts only; rebind routed cache buffers after allocation/rebuild. Main files include `kernels/ops/kvcache/batched_store_cache.py`, fused materialization glue, and `speculative/dflash_worker_v2.py`. [6_post_v0_5_23_source_audit[8]] [57] |
| #50508 | Open: global expert density for Marlin tile selection | Your custom expert path may bypass it. Production edit is in `layers/muse_spark/muse_spark_fp4_moe.py`; pinned-runtime score is not current-main or bitwise evidence. [6_post_v0_5_23_source_audit[9]] [25] [6_post_v0_5_23_source_audit[10]] [55] |
| #50432 | Open: remove Muse hook’s false SWA-free override | A source-level correction is compatible with the no-environment-change constraint. Verify prefix/window semantics under your cache implementation. [6_post_v0_5_23_source_audit[11]] [60] |
| #50469 | Open: fence write-back eviction on streams rather than block the scheduler | Applies to HiCache write-back. The backup must read completed KV; the next forward must not overwrite a freed slot before backup finishes. [6_post_v0_5_23_source_audit[12]] [22] |
| #50743 | Open: bounded cached-window shares and batched reclaim waits | CUDA unified hybrid pools, no state pool, non-`joint_lru` configuration. Two measured configurations had different throughput outcomes. [6_post_v0_5_23_source_audit[13]] [32] [6_post_v0_5_23_source_audit[13]] [32] |
| #49226 | Open: retain completed L3-prefetch host pages until admission | Full patch spans cache lifecycle and Rust/Python paths; not a safe tiny frozen-wheel backport. Operation-identity guard is essential. [6_post_v0_5_23_source_audit[14]] [36] |
| #49158 | Open: write-back admission must account for unreclaimable device KV | Relevant to observed prefill OOM, but involves tree-core accounting and host-capacity semantics. [6_post_v0_5_23_source_audit[15]] [34] [6_post_v0_5_23_source_audit[16]] [40] |
| #50065 | Open: expert TP with EP1 | Explicit SM10x restrictions, specialized finalize/RMSNorm operator, no DP attention. Not an available Hopper switch. [6_post_v0_5_23_source_audit[17]] [48] |
| #50232 | Open: pipeline-parallel DFlash prefill | Large cross-runtime change with a generic dependency; published numbers are not PP-vs-TP gains. [6_post_v0_5_23_source_audit[18]] [33] |
| #50050 | Open: AMD address-math optimization | Targets the MI355X FP8 Gluon extend kernel, not Hopper BF16 FA3. [6_post_v0_5_23_source_audit[19]] [12] |
| #47807 | Closed without merging as a bundle | Contains LayerNorm thresholding, context-projection overlap, sampling and cache changes. LayerNorm landed separately; that does not mean the whole bundle landed. [6_post_v0_5_23_source_audit[20]] [37] [6_post_v0_5_23_source_audit[21]] [10] |

### 6.3 Already included in v0.5.23

Do not credit these as new post-release improvements:

- Muse runtime/operators: #44665/#44666.
- Unified KV support: #45356.
- One-token CuTe router: #45508.
- BF16 MegaMoE prefill tile change: #45637.
- DFlash verify-mask fix: #43054.
- Fused DFlash KV in unified SWA pools: #45700.
- DFlash attention-DP support: #46330.
- Marlin workspace/route-count budgets: #45462.
- Whole-window retention and tail-only SWA backup work: #43168/#44173. [6_post_v0_5_23_source_audit[22]] [6] [6_post_v0_5_23_source_audit[22]] [6] [6_post_v0_5_23_source_audit[22]] [6] [6_post_v0_5_23_source_audit[22]] [6] [6_post_v0_5_23_source_audit[22]] [6]

The stock cookbook says prefill sequence parallelism and MegaMoE need SM100 kernels, whereas H200 uses Marlin W4A16 experts. Your custom Hopper SP/expert implementation is therefore **not the stock recipe path**; applicability must follow your actual call graph. [6_post_v0_5_23_source_audit[23]] [8]

---

## 7. Scheduling and launch configurations

### 7.1 Preserve large efficient chunks; bound decode starvation

Sarathi-Serve establishes the value of chunked prefill and stall-free mixed scheduling, but its headline results are SLO-constrained serving capacity on older models without this speculative-decoding path. It does not establish that shrinking your 16K chunks to 512 tokens will help. Small chunks can add material prefill overhead, and tile-boundary effects matter. [7_scheduling_and_launch_configurations[0]] [9] [7_scheduling_and_launch_configurations[0]] [9] [7_scheduling_and_launch_configurations[0]] [9]

A relevant SGLang issue reports severe decode starvation under sustained prefill-first scheduling, including speculative configurations. It was closed, but the inspected issue did not identify a linked production fix. Enabling mixed chunking or a small continuous-decode setting was not a universal workaround in the independent reproduction. [7_scheduling_and_launch_configurations[1]] [16] [7_scheduling_and_launch_configurations[1]] [16] [7_scheduling_and_launch_configurations[1]] [16]

For your workload, I would test:

1. Keep 16K as the starting prefill chunk.
2. Sweep 8K/16K/32K only with measured TTFT and tile efficiency.
3. Permit a ready decode verify after a bounded number of prefill chunks or a decode deadline.
4. Make the scheduling decision rank-consistent, but **do not force conversations into lockstep**.
5. Disable SP only for genuinely small passes, not merely because each individual request added 750 tokens.

Using the profile as a rough service-time model:

\[
62\times9.3\text{ ms}=576.6\text{ ms/full chunk}.
\]

A 12 ms verify inserted after such a chunk costs approximately **2.1% of that chunk’s service time**. This makes bounded interleaving plausible, but it is not a queueing proof of the required TTFT ≤2×. Admission and tail latency must be tested under the full arrival trace.

### 7.2 Published AgentPerf presets—not H200 recommendations

The official cookbook publishes the following GB300 Dynamo+SGLang operating points. All use DFlash2; they are specific AgentPerf recipes, not the cookbook’s generic “high throughput means speculation off” strategy. [7_scheduling_and_launch_configurations[2]] [8] [7_scheduling_and_launch_configurations[2]] [8]

| Published concurrency | Worker layout | Selected settings in the recipe |
|---:|---|---|
| 1 | TP8/EP8 across two four-GPU trays | Max running requests 32; memory fraction 0.85 |
| 4 | TP8/EP8 across two trays | Low-latency configuration |
| 16 | TP4/EP4, four GPUs | Continuous-decode interval 64; max running 32; memory fraction 0.85 |
| 64 | TP4/EP4, four GPUs | Interval 24; max running/graph batch 64; memory fraction 0.85 |
| 160 | TP4/EP4 with HiCache | Interval 6; max running/graph batch 176; host tier 120 GB/rank; memory fraction 0.90 |

I found **no matching published H200 preset at your concurrency 32 and BF16-KV/custom-kernel configuration**. These values should not be copied as an evidence-backed optimum. The listed interval values are reported settings, not a verified universal interpretation of scheduling cadence.

---

## 8. Memory recovery before spending the extra 2 GB

### 8.1 KV arithmetic

At TP8, each rank has two KV heads. BF16 KV storage per token per layer per rank is:

\[
2\;(K,V)\times2\text{ heads}\times64\times2\text{ bytes}=512\text{ bytes}.
\]

For a 74,160-token conversation:

| Allocation model | KV/rank/conversation, I |
|---|---:|
| All 62 layers retain full history | **2.19246 GiB** |
| 16 full-attention layers + 46 layers retaining 2,048 tokens | **0.61072 GiB** |
| Difference | **1.58174 GiB** |

At 32 conversations, the difference is approximately **50.62 GiB/rank**. This is a **counterfactual capacity difference**, not recoverable memory if your sliding-window pools are already correctly sized and reclaimed.

The reported Muse hook bug is specifically relevant: setting the SWA out-of-window free default to false can preserve window KV for entire cached prompts and collapse prefix reuse under pressure. The issue reports 0.1% versus 96.9% cache-hit behavior on MI450, not an H200 speedup. [8_memory_recovery_before_spending_the_extra_2_gb[0]] [5] [8_memory_recovery_before_spending_the_extra_2_gb[1]] [60]

Do not retain only a tail and then claim arbitrary historical branch points remain cache hits. A branch may require recomputation. Full-attention layers still need their history, and speculative commits must retain the correct window behind committed tokens.

### 8.2 Other memory categories

| Category | What to check | What not to claim |
|---|---|---|
| **Communicator scratch** | For serialized operations in the same compatible group, compare the sum of old buffers with the maximum simultaneously required shared buffer. | No published H200 MB saving was found. Concurrent groups cannot blindly alias. [8_memory_recovery_before_spending_the_extra_2_gb[2]] [64] |
| **CUDA graph pools** | Audit existing deduplication, borrowing and pre-carving settings before adding another scheme. | These are already enabled by the Muse hook; they are not automatically new savings. [8_memory_recovery_before_spending_the_extra_2_gb[3]] [30] |
| **DFlash context taps** | A replicated BF16 74,160×8,192 tensor is approximately **1.132 GiB per tap**; a 16K chunk is 256 MiB. Release or shard only after confirming lifetime/consumer semantics. | Tap count and redundant retained copies were not established. Do not budget an assumed multi-GB leak. [8_memory_recovery_before_spending_the_extra_2_gb[4]] [35] |
| **Original versus repacked weights** | Release only a proven-unused retained allocation after post-load preparation. | Packed and original tensors are not necessarily aliases or interchangeable; no evidence establishes a 16 GB Marlin duplicate-weight leak here. [8_memory_recovery_before_spending_the_extra_2_gb[4]] [35] |
| **HiCache host pools** | Audit sizing and write-back admission only if that tier is already in use. | Host capacity is not GPU capacity, and introducing offload changes the problem. |

The 2 GB limit must be checked at **peak graph capture and warmup**, not only after the server reaches steady state.

---

## 9. Raw published measurements

### 9.1 Parallelism, balancing and communication papers

| Source | Hardware/model/workload | Published measurement | Interpretation |
|---|---|---|---|
| **TokenWeave** | 8× H100; Llama-3.3-70B, Qwen2.5-72B, Mixtral-8×22B; ShareGPT/arXiv | Up to **1.28× latency speedup**, **1.19× throughput**; fused AR–RMSNorm **1.34–1.39×** over 64–32K tokens | Not Muse; logical payload is not eliminated. [9_raw_published_measurements[0]] [18] [9_raw_published_measurements[0]] [18] [9_raw_published_measurements[0]] [18] |
| **Helix** | GB200 NVL72 study; long-context Llama-405B/DeepSeek-R1 decode | R1 up to **1.5× interactivity**, up to **32× batch capacity**; Llama **1.13× interactivity**, **4× throughput/batch capacity** | Simulation-based evaluation of a different regime. [9_raw_published_measurements[1]] [28] |
| **MoE-Prefill** | Qwen3-235B; 8× A100 BF16, H100 BF16/FP8, H200 FP8 | Aggregated-workload throughput **1.37/1.36/1.35/1.37×**; synthetic context sweeps **1.30/1.30/1.52/1.49×** | Prefill-only, different memory/communication strategy. [9_raw_published_measurements[2]] [19] [9_raw_published_measurements[2]] [19] |
| **DWDP** | DeepSeek-R1, GB200 NVL72 | **+8.8% output TPS/GPU** in reported 8K/1K scenarios; context tests **1.09–1.11× TPS/GPU**, **1.11–1.27× TTFT speedup** | End-to-end TTFT increases at some serving operating points; do not mix experiments. [9_raw_published_measurements[3]] [11] [9_raw_published_measurements[3]] [11] [9_raw_published_measurements[3]] [11] |
| **ISER / HALO-Q** | DeepSeek-V4-Pro routing, EP4/8/16/24 | Mean imbalance **1.20/1.44/1.84/2.24 → 1.002/1.006/1.010/1.020** with four helper slots | **98.4–99.0% of excess load removed** in replay—not a Muse result. [9_raw_published_measurements[4]] [20] [9_raw_published_measurements[5]] [14] |
| **ISER kernel** | GB200, pre-merge measurements | Mean layer call **1,999.3→1,624.3 µs**, **1.23×**; individual layers improved **1.3–42.8%** | Different backend/model. [9_raw_published_measurements[5]] [14] |
| **ISER serving** | GB300 EP8 prefill | **+17.4% GSM8K**, **+7.2% agentic prompts**; disaggregated output throughput **+1.4–1.9%**, P90 request latency **−3.1–4.3%** | Prefill-only and full-serving gains differ sharply. [9_raw_published_measurements[4]] [20] |
| **ISER transfer** | GB200 prototypes/builds | Owner-direct **258 GB/s on eight SMs**; SAMI approximately **481 GB/s on four SMs**; **101–107 µs** per 35.4 MiB expert in reported groups | Not H200 CE bandwidth. [9_raw_published_measurements[4]] [20] [9_raw_published_measurements[5]] [14] |
| **Relief** | Trace replay plus proposed silicon/FPGA engines | Twelve-pass examples attain **99.84%/99.51%** of per-step optimum at G16/G64; silicon solve approximately **0.75–0.79 µs** | Not a GPU software timing. The cited GPU LP solve is approximately **102 µs**. [9_raw_published_measurements[6]] [17] [9_raw_published_measurements[6]] [17] [9_raw_published_measurements[6]] [17] |
| **metro** | Real 8× A100 40 GB, Qwen3-30B; separate B200 simulations | Real-system improvements reported up to **15.9% throughput** and **12.9% lower decode latency**; simulation **1.98–4.11× decode throughput at fixed TPOT** | The large Pareto gains are simulations, not the A100 deployment result. [9_raw_published_measurements[7]] [13] [9_raw_published_measurements[7]] [13] |

For communication-engine calibration, the Stanford PGL article reports **726 GB/s CE, 669 GB/s TMA, and 541 GB/s register-based movement**, against a 900 GB/s reference. Those measurements are **B200**, not H200; they must not replace your measured effective rate. [9_raw_published_measurements[8]] [51]

The Chinese-language Tencent material and its HPC-Ops repository provide relevant fused collective/norm and overlap designs, but not a verified, small, bitwise-preserving H200 Muse port. SwiftEP’s released implementation is approximately 2,500 CUDA/C++ lines, and its H20 results require a substantially different communication implementation—not a permissible wheel-free patch. SwiftEP paper, artifact. [9_raw_published_measurements[9]] [49]

### 9.2 DFlash native KV-write batching

H20 96 GB, Python 3.12.13, Torch 2.14.1+cu130. Five draft layers, native BF16 rows. [9_raw_published_measurements[10]] [4] [9_raw_published_measurements[11]] [39]

| Context rows | Write type | Existing per-layer writes | Batched writes |
|---:|---|---:|---:|
| 16 | Ordinary | 4.49 µs | 1.70 µs |
| 128 | Ordinary | 4.77 µs | 2.44 µs |
| 128 | Prefix | 10.94 µs | 2.25 µs |
| 1,024 | Prefix | 54.12 µs | 5.41 µs |
| 8,192 | Ordinary | 104.10 µs | 98.56 µs |
| 8,192 | Prefix | 408.52 µs | 51.20 µs |

A separate four-layer/128-row host-enqueue measurement fell from **70.2→36.5 µs** for ordinary writes and **90.5→37.0 µs** for prefix writes. These are cache-writer measurements. Whole-generation deltas for the tested Qwen DFlash/DFlash2 pairs were all below 1% in magnitude. [9_raw_published_measurements[10]] [4] [9_raw_published_measurements[10]] [4]

### 9.3 Other runtime changes

| Change | Raw result | Limitation |
|---|---|---|
| **#47129 B200 serving** | C16 non-streaming **4.0056→4.2156 req/s**, **+5.24%**; streaming **+11.42%**; startup **966.46→1,022.48 s**; peak device memory **155.273→155.125 GiB** | B200-specific projection eligibility plus other changes; not a clean Hopper prediction. [9_raw_published_measurements[12]] [63] [9_raw_published_measurements[12]] [63] |
| **#50508 Marlin** | Frontier aggregate **1.0155×**; c1 **6,440.1→6,664.4 tok/s/GPU**; c4 **10,019.7→9,838.7**; reported c16/c32 ratios **1.0209/1.0250×** | GPU model unspecified in the cited run; pinned runtime. Prefill KL **0.052**, decode KL **0.011**, prefill top-1 agreement **0.82** do not establish bitwise identity. [9_raw_published_measurements[13]] [25] |
| **#50469 write-back fencing** | Updated same-day A/B: reported total metric **958.8k→998.9k**, prefill **92.8k→96.4k**; TTFT p50/p90 **4.26/12.0→2.73/9.6 s**; TPOT approximately **+1%** | DeepSeek-V4.1/GB300 disaggregated serving. The source’s total-throughput normalization is quoted as labeled and was not independently reconciled; do not use its absolute value for cross-system comparison. [9_raw_published_measurements[14]] [43] |
| **#50743 hybrid reclaim** | **7.74→7.89 req/s**, TTFT **0.34→0.33 s** in one setting; **7.59→7.51 req/s**, TTFT **1.01→0.77 s** in another | Muse/GB300/HiCache; throughput is not uniformly better. [9_raw_published_measurements[15]] [32] |
| **#49226 prefetch retention** | Earlier c16 trials: hit rate **33.18→96.52%**, latency **5.098→1.479 s**, recomputed tokens **88,320→0**; second trial **39.21→96.52%**, **4.569→1.101 s** | Small, single-phase cache-pressure experiments. Updated test reports **5.076→1.274 s**; do not combine versions into a replicated production benchmark. [9_raw_published_measurements[16]] [36] [9_raw_published_measurements[17]] [41] |
| **#49158 admission accounting** | Follow-up run: **2,694 requests, zero errors**, **24,959 tok/s/GPU**, TTFT p50/p90 **1.32/3.26 s** | DeepSeek-V4.1-Flash, four TP4 servers, write-back/Mooncake; not an isolated speedup. [9_raw_published_measurements[18]] [34] [9_raw_published_measurements[19]] [40] |
| **#50065 expert TP** | B300 TP8/EP1 c1/8/32: **488.09/1,958.55/4,388.69 tok/s**; TP4/EP1: **374.09/1,414.80/3,300.83**; GSM8K **0.9773/0.9757** | Helps low concurrency, loses at high concurrency; EP=TP remains recommended. SM10x path. [9_raw_published_measurements[20]] [46] [9_raw_published_measurements[21]] [48] |
| **#50232 PP wiring** | Matched PP1 prefill→TEP8 decode: c1 **1,004.871→1,014.042**, c16 **3,071.810→3,115.921**, c64 **3,115.770→3,360.669 total tok/s** | These are dependency-only versus added wiring measurements, **not PP versus TP**. [9_raw_published_measurements[22]] [33] |
| **H200 BF16 projection challenge** | Judged aggregate **1.5186×**, range **1.4958–1.5413×**, 9/9 tests | Token counts **1,8,16,32,128,256**; not 2,048-row/16K prefill. Compressed source meets a 1 MB challenge limit, not your small-patch target. [9_raw_published_measurements[23]] [23] |

### 9.4 AMD attention measurements—not Hopper FA3 results

The MI355X address-math patch preserves its kernel’s output on the tested shapes, but targets FP8 Q/KV and a different extend implementation. [9_raw_published_measurements[24]] [12]

| New tokens : context | Before | After | Speedup |
|---|---:|---:|---:|
| 8,192 : 250K | 15,334 µs | 14,016 µs | 1.09× |
| 8,192 : 128K | 8,010 | 7,306 | 1.10× |
| 8,192 : 64K | 4,116 | 3,732 | 1.10× |
| 8,192 : 16K | 1,228 | 1,117 | 1.10× |
| 4,400 : 300K | 11,863 | 10,953 | 1.08× |
| 8,000 : 150K plus 192 : 0 | 9,344 | 8,709 | 1.07× |
| 4,096 : 20K plus 4,096 : 0 | 746 | 694 | 1.07× |
| 2,048 : 100K | 1,574 | 1,426 | 1.10× |

On four MI355X GPUs, TP4/EP4, MXFP4 weights, FP8 KV, page 16, chunk 8,192:

| Prompt tokens | TTFT before | After | Change |
|---:|---:|---:|---:|
| 32,768 | 1.091 s | 1.075 s | −1.5% |
| 65,536 | 2.309 | 2.258 | −2.2% |
| 131,072 | 5.176 | 5.074 | −2.0% |
| 262,144 | 13.068 | 12.136 | −7.1% |

[9_raw_published_measurements[24]] [12]

The separate MI355X serving optimization reports **16,220 total tok/s/GPU**, p90/p50 interactivity **218.8/267.2 tok/s/user**, and mean/p50 TPOT **3.71/3.74 ms**, at concurrency 28 with **simulated acceptance length 4.05**. That acceptance mode prevents treating it as your real-acceptance result. [9_raw_published_measurements[25]] [7]

### 9.5 Dynamo’s Muse measurements

These recipes use **NVFP4 weights plus FP8 KV** on GB200/GB300. They are not precision-compatible H200 comparisons. SGLang is marked recommended; vLLM and TensorRT-LLM are experimental. [9_raw_published_measurements[26]] [1] [9_raw_published_measurements[26]] [1]

The SGLang rows use the full trace: **3,541 requests, 3,526 passed, 15 failed**.

| Recipe | GPUs | Concurrency | Output tok/s, node | Output tok/s/GPU | Per-user p50 tok/s | TTFT p50, ms |
|---|---:|---:|---:|---:|---:|---:|
| GB200 aggregated | 4 | 12 | 514.30 | 128.58 | 57.43 | 221.70 |
| GB200 disaggregated | 8 | 16 | 768.50 | 96.07 | 58.77 | 1,335.20 |
| GB200 KV-router | 8 | 22 | 934.20 | 116.78 | 54.51 | 239.20 |
| GB300 aggregated | 4 | 16 | 635.80 | 158.95 | 50.97 | 177.90 |
| GB300 disaggregated | 8 | 16 | 835.80 | 104.48 | 62.12 | 289.40 |
| GB300 KV-router | 8 | 20 | 1,054.70 | 131.84 | 66.70 | 158.40 |

[9_raw_published_measurements[26]] [1]

The following are only the **first 500 requests: 499 passed, one failed**, explicitly functional rather than full-trace performance runs:

| Engine / GPU | GPUs | Concurrency | Output tok/s, node | Output tok/s/GPU | Per-user p50 tok/s | TTFT p50, ms |
|---|---:|---:|---:|---:|---:|---:|
| vLLM / GB200 | 4 | 24 | 475.20 | 118.81 | 27.23 | 2,339.90 |
| vLLM / GB300 | 4 | 24 | 564.80 | 141.20 | 28.84 | 292.90 |
| TensorRT-LLM / GB200 | 4 | 24 | 384.58 | 96.15 | 30.82 | 11,533.66 |
| TensorRT-LLM / GB300 | 4 | 24 | 583.23 | 145.81 | 31.37 | 600.34 |

They cannot establish an apples-to-apples engine ranking. [9_raw_published_measurements[26]] [1]

Deployment and benchmark assets are available in the Dynamo recipe directory, including `perf/perf.yaml`. [9_raw_published_measurements[26]] [1]

---

## 10. Other runtimes, negative results, and unsupported extrapolations

### Other runtimes

- **vLLM supports Muse**, but its launch blog’s speculator is **DSpark**, not an assurance that your existing SGLang DFlash2 checkpoint is interchangeable. Adopting the released DSpark model would also violate the no-new-model-files constraint. The blog’s fused normalization/gating/residual/finalization work is useful source material, not a measured H200 migration gain. [10_other_runtimes_negative_results_and_unsupported_extrapolations[0]] [15] [10_other_runtimes_negative_results_and_unsupported_extrapolations[0]] [15]
- **TensorRT-LLM Muse support is on a dedicated feature branch** in the inspected documentation. The support matrix and Meta deployment guide differ on prebuilt-artifact availability; neither establishes a compatible Hopper wheel for this setup. Building the branch is outside your constraint. [10_other_runtimes_negative_results_and_unsupported_extrapolations[1]] [47] [10_other_runtimes_negative_results_and_unsupported_extrapolations[2]] [50]
- **Expert TP/EP1** is an interesting longer-term alternative because it removes rank-level expert ownership imbalance without increasing total permanent weight storage. The available Muse implementation is SM10x-specific and needs its specialized finalization contract. Porting it to your Hopper expert kernels is not an existing small switch. [10_other_runtimes_negative_results_and_unsupported_extrapolations[3]] [48]
- **Generic DFlash speedups**—including large Blackwell gains for gpt-oss and other models—do not predict an additional gain when you already run DFlash2 with acceptance near four. [10_other_runtimes_negative_results_and_unsupported_extrapolations[4]] [2] [10_other_runtimes_negative_results_and_unsupported_extrapolations[4]] [2]

### Approaches I would not pursue under these constraints

| Approach | Reason |
|---|---|
| Full AsyncEP/DWDP expert gathering | Fails memory and per-chunk transfer-volume tests. |
| Permanent full QKV or attention replication | Approximately 15.26 GiB for QKV+gate alone; exceeds budget. |
| Another static expert placement or static replica plan | Already implemented/rejected; cannot address all per-step skew. |
| Blind TokenWeave or SwiftEP import | Different operation graph, substantial communicator integration, arithmetic/ABI concerns. |
| Full ISER implementation | Overlaps your existing lending; incompatible backend/scope and larger integration. |
| Longer speculative trees or new draft weights | Explicitly excluded; no need to re-propose them. |
| KV-cache-free prefill | Incompatible with later-turn prefix reuse and generation. |
| FP8/NVFP4 activation or KV conversion | Violates the precision constraint, even if a published recipe is fast. |
| Approximate softmax or a different norm/reduction implementation | Not lossless. |
| Blind entropy-compression port | No measured entropy or small fused decoder for this NVFP4 workload. |

The prior HPC-Ops router benchmark reports a maximum absolute error of **0.00177 versus FP32 cuBLAS**. That is good numerical accuracy, not exact FP32 equivalence. Likewise, DFloat11’s BF16 lossless compression does not establish a speedup here: its own documentation reports approximately **2× slower batch-one inference**, with benefits improving at larger batches. HPC-Ops benchmark, DFloat11.

### Bugs and failure modes that matter

1. **Decode starvation:** prefill-first scheduling can leave streams stalled despite a busy GPU. Closed issue status is not proof of a fix. [10_other_runtimes_negative_results_and_unsupported_extrapolations[5]] [16] [10_other_runtimes_negative_results_and_unsupported_extrapolations[5]] [16]
2. **SWA prefix-cache collapse:** retaining out-of-window KV for all cached history can destroy effective prefix reuse. [10_other_runtimes_negative_results_and_unsupported_extrapolations[6]] [5]
3. **Write-back admission OOM:** nominally evictable device tokens may be unreclaimable when the host tier is full or pinned. [10_other_runtimes_negative_results_and_unsupported_extrapolations[7]] [34]
4. **Prefetch success followed by admission miss:** completed host pages can be evicted before load-back; stale operations can revoke newer ones without identity checks. [10_other_runtimes_negative_results_and_unsupported_extrapolations[8]] [36]
5. **Asynchronous eviction corruption:** removing a host wait without fencing the next forward can overwrite a slot before its backup reads it. [10_other_runtimes_negative_results_and_unsupported_extrapolations[9]] [22]
6. **Multicast advertised but unusable:** probe actual mapping and retain a fallback. [10_other_runtimes_negative_results_and_unsupported_extrapolations[10]] [64]
7. **Mixed communicator synchronization versions:** partial epoch/workspace backports can hang or corrupt. Backport the complete compatible JIT protocol or neither.
8. **Speculative cache details:** preserve reserved slot zero, per-layer physical locations, commit masks, pool-rebuild bindings, and full/SWA routing in the batched writer. [10_other_runtimes_negative_results_and_unsupported_extrapolations[11]] [4] [10_other_runtimes_negative_results_and_unsupported_extrapolations[12]] [57]
9. **Numerical changes hidden by accuracy scores:** GSM8K, cosine similarity, KL, or unchanged greedy samples do not prove bitwise identity across all shapes.

### Still unverified

- Effective **H200 GPU-to-GPU CE bandwidth** on your exact topology and power cap.
- Whether CE overlap helps when your WGMMA kernels and memory system are already busy.
- The fraction of the unexplained 0.7–1.1 ms that is host scheduling, graph gaps, allocator work, or real GPU computation.
- Actual expert-destination masks and the fixed-resident-copy balancing lower bound.
- Bitwise viability of sparse rank returns and projection-only hybrid GEMMs.
- Recoverable communicator/tap/graph memory in your fork.
- A published exact-match H200/TP8/EP8/BF16-KV/DFlash2 benchmark for this trace.
- A small frozen-wheel-compatible implementation of expert TP on Hopper.

---

## 11. Recommended execution plan

### Experiment A — establish whether the “unexplained” time is removable

Before changing kernels, trace several complete first-prefill chunks and later turns:

- Separate host enqueue gaps, GPU idle, collectives, peer copies, and expert stragglers.
- Identify whether HiCache write-back or the SWA hook pathology is active.
- Inventory peak live allocations, including graph capture and DFlash taps.
- Check which Marlin/fallback and LayerNorm-SP paths are actually executed.

Apply only an active, narrow source fix. Do not rebuild extensions or change environment variables. Where a full PR crosses a precompiled ABI, reproduce only a demonstrably self-contained Python/JIT subset or leave it out.

### Experiment B — replace one activation gather with CE movement

Use a single operation and the existing peer mappings:

1. Measure the original gather, CE-only transfer, and two-way overlap separately.
2. Start with contiguous token halves; avoid a general-purpose communicator.
3. Keep existing GEMM/norm kernels and rounding boundaries.
4. Measure at fixed clocks and 700 W, with the real concurrent workload.
5. Abandon it if the saved exposed time is consumed by staging, enqueue, HBM, or power contention.

A 0.5 ms/layer reduction is already worth approximately **3.3% overall** at concurrency 32. It is a more useful target than a large isolated collective speedup that does not shorten the critical path.

### Experiment C — use the replica freedom already paid for

Capture per-step expert counts, active-expert counts, and current resident-copy sets. Calculate the fractional lower bound before implementing a planner. Then test a small clipped pairwise splitter and deterministic route compaction.

Proceed only if:

- placement freedom predicts meaningful headroom;
- no additional weight movement is introduced;
- finalization order and exact-output requirements pass;
- planner/packing overhead is well below the saved slow-rank time.

### Acceptance criteria

Evaluate each change independently, then retest the combination:

- Same model/draft files, precision, power cap and clocks.
- Same complete multi-turn trace at concurrency **1, 4, 16 and 32**.
- Report **total tok/s/GPU**, output tok/s/GPU, TTFT distribution, TPOT, and failures separately.
- Enforce **TTFT ≤2×** at the required percentile—not just on an average.
- Compare the complete greedy output streams; where strict losslessness is required, also compare affected operator outputs bitwise.
- Record peak device memory through capture/warmup; remain within **+2 GB/GPU**.
- Use interleaved A/B runs and report spread.

**Bottom line:** the highest-value path is to expose and remove waits around the existing fast kernels, then exploit the replica flexibility already resident. Large weight-moving schemes are quantitatively mismatched to 16K chunks on H200; their attractive GB200/Blackwell results do not survive this deployment’s memory, precision, patch-size, and workload constraints.

## References

1. *Muse-Spark-Open-816B-A42B*. https://docs.nvidia.com/dynamo/dev/recipes/Muse-Spark-Open
2. *Boost Inference Performance up to 15x on NVIDIA Blackwell Using DFlash Speculative Decoding | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/boost-inference-performance-up-to-15x-on-nvidia-blackwell-using-dflash-speculative-decoding
3. *Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding*. https://arxiv.org/abs/2507.07120
4. [[Perf] [NVIDIA] dflash: Batch native context KV writes across draft layers by zhangxin81 · Pull Request #50084 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50084)
5. [[Bug] Muse Spark: the hook's `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False` default collapses the prefix cache when SWA memory is tight · Issue #50416 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/50416)
6. *Release v0.5.23 · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/releases/tag/v0.5.23?plain=1
7. [[Perf] [AMD] muse-spark: Prefill and decode optimization by zijiecode · Pull Request #49704 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/49704)
8. *Muse Spark Open*. https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen
9. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*. https://www.usenix.org/system/files/osdi24-agrawal.pdf
10. [[Perf] [NVIDIA] serving: LayerNorm SP min tokens, DFLASH overlap, small-batch reject sampling, HiCache host sizing, NVFP4 hybrid SWA KV fix by rohithrr9 · Pull Request #47807 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/47807)
11. *DWDP: Distributed Weight Data Parallelism forHigh-Performance LLM Inference on NVL72*. https://arxiv.org/html/2604.01621v1
12. [[Perf] [AMD] muse-spark: Optimize prefill performance by amd-wsung102 · Pull Request #50050 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50050)
13. *Efficient MoE Serving in the Memory-Bound Regime: Balance Activated Experts, Not Tokens*. https://arxiv.org/html/2512.09277
14. *TensorRT-LLM/docs/source/blogs/tech_blog/blog32_ISER-MoE_In-Switch_Expert_Replication_for_Load-Balanced_MoE_Prefill.md at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog32_ISER-MoE_In-Switch_Expert_Replication_for_Load-Balanced_MoE_Prefill.md
15. *Day 0 support for Muse Spark Open on vLLM | vLLM Blog*. https://vllm.ai/blog/2026-10-15-muse-spark-open
16. [[Bug] Decode starved to ~1 batch per 24s under sustained chunked-prefill load (strict prefill-first scheduling, spec decode) · Issue #32549 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/32549)
17. *A Per-Step Load-Balancing Enginefor Expert-Parallel MoE Serving*. https://arxiv.org/html/2611.11402v1
18. *TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference*. https://proceedings.mlsys.org/paper_files/paper/2026/file/73ba81c7b25134a559c8a9c39ec1a4c3-Paper-Conference.pdf
19. *MoE-Prefill: Zero Redundancy Overheads in MoE Prefill Serving*. https://arxiv.org/html/2605.02960v2
20. *ISER-MoE: Dynamic In-Switch Replication of Hot Experts for Load Balancing in Expert-Parallel*. https://arxiv.org/pdf/2611.09008
21. [[Roadmap] Muse Spark Open Development & Optimization · Issue #44678 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/44678)
22. [[Perf] hicache: Fence write_back eviction copies on the forward stream instead of blocking the scheduler by weireweire · Pull Request #50469 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50469)
23. *GitHub - NathenFernandes/muse-bf16-proj: H200 projection kernels for the Muse Spark Open Kernel Challenge. [reported speedup removed]. · GitHub*. https://github.com/NathenFernandes/muse-bf16-proj
24. [[None][feat] Add DWDP (Distributed Weight Data Parallelism) support for MoE inference by tianyuz-nv · Pull Request #12136 · NVIDIA/TensorRT-LLM · GitHub](https://github.com/NVIDIA/TensorRT-LLM/pull/12136/changes)
25. [[Perf] muse-spark: Use global expert density for Marlin tiles by abhijithneilabraham · Pull Request #50508 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50508)
26. *GitHub - microsoft/tokenweave: Accepted to MLSys 2026 · GitHub*. https://github.com/microsoft/tokenweave
27. [[None][feat] Add DynamicEPLB kernels and runtime integration by JintaoPengCS · Pull Request #19646 · NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/pull/19646)
28. *Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding*. https://arxiv.org/pdf/2507.07120
29. *HiCache System Design and Optimization*. https://docs.sglang.ai/advanced_features/hicache_design.html
30. *sglang/python/sglang/srt/arg_groups/muse_spark_hook.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/muse_spark_hook.py
31. *Releases · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/releases
32. [[Perf] [NVIDIA] mem_cache: Bound cached sliding windows by their share and batch FULL write-back waits under unified memory by shyeh25 · Pull Request #50743 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50743)
33. [[Feat] muse_spark: support pipeline-parallel disaggregated DFLASH prefill by shyeh25 · Pull Request #50232 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50232)
34. [[Fix] hicache: Keep write-back admission from promising device KV that eviction cannot free by alphabetc1 · Pull Request #49158 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/49158)
35. *sglang/python/sglang/srt/models/muse_spark.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/muse_spark.py
36. [[Fix] hicache: retain prefetched host pages until admission by zeyuan-lcl · Pull Request #49226 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/49226)
37. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/47807
38. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50232
39. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50084
40. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/49158
41. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/49226
42. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/49704
43. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50469
44. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50050
45. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50508
46. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50065
47. *Supported Models — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/models/supported-models.html
48. [[Feat] muse_spark: Support expert TP (`--ep-size 1`) for NVFP4 checkpoints by shyeh25 · Pull Request #50065 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50065)
49. *SwiftEP: Accelerating MoE Inference with Buffer Fusion and TMA Offloading*. https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf
50. *Run inference - Meta Model API*. https://dev.meta.ai/docs/muse-spark-open/deploy
51. *One Kernel for All Your GPUs · Hazy Research*. https://hazyresearch.stanford.edu/blog/2025-09-22-pgl
52. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/commits?path=python/sglang/srt/speculative/dflash_worker.py&per_page=100
53. *tokenweave/csrc/tokenweave_fused_kernels.cu at main · microsoft/tokenweave · GitHub*. https://github.com/microsoft/tokenweave/blob/main/csrc/tokenweave_fused_kernels.cu
54. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/commits?path=python/sglang/srt/layers/moe/moe_runner/marlin.py&per_page=100
55. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50508/files
56. *GitHub - deepseek-ai/DeepEP: DeepEP: an efficient expert-parallel communication library · GitHub*. https://github.com/deepseek-ai/DeepEP
57. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50084/files
58. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/commits?path=python/sglang/srt/models/muse_spark.py&per_page=100
59. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/47807/files
60. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/pulls/50432
61. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/commits?path=python/sglang/srt/layers/layernorm_sp.py&per_page=30
62. *Sgl Project*. https://api.github.com/repos/sgl-project/sglang/commits?path=python/sglang/srt/speculative/dflash_worker_v2.py&per_page=30
63. [[Perf] [NVIDIA] muse-spark: Add B200 runtime optimizations by Zhuofeng-Li · Pull Request #47129 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/47129)
64. [[Refactor] custom-ar-v2: Share one symmetric workspace per group by DarkSharpness · Pull Request #49382 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/49382)
65. [[Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated by rohithrr9 · Pull Request #48947 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/48947)
66. [[Refactor] custom-ar-v2: Single-word push epoch and consume-style pull semaphores by DarkSharpness · Pull Request #49365 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/49365)
67. [[CI] mem_cache: Scope the rendezvous mock in the unmapped-rank gather tests to the pool construction by rainj-me · Pull Request #50528 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50528)
