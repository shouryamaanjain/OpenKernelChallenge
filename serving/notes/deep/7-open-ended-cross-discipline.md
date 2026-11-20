# Five Exact Patches for a Faster H200 MoE Server

## Executive Summary

**Bottom line:** I would first test **copy-engine bulk exchanges**, **earlier PDL dependency release in existing kernels**, and **request-local proposals that improve acceptance without increasing the eight-token block**. None requires rebuilding a precompiled wheel or adding model weights. The implementation and memory estimates below are engineering estimates, not measured patches.

Evidence labels throughout: **U** = your supplied measurements/specification; **M** = a source's measured result; **S** = a source's stated mechanism or inspected code; **I** = my inference, calculation, or recommendation. **All speedups for your server are I, not M.**

- **Bulk Communication Has A Specific Workaround**: **S:** NCCL zero-CTA copy-engine collectives support NVLink AllGather and AlltoAll, but not ReduceScatter or AllReduce. This directly avoids the SM competition that defeated your earlier overlap experiment. **I:** Hiding a net **0.5-0.9 ms** of your approximately **9.3 ms** layer/chunk gives **1.057-1.107x prefill**, or approximately **1.04-1.08x total throughput at 32 conversations** if both prefill phases benefit. [executive_summary[0]] [33]
- **PDL Is More Than An Enable Flag**: **M:** An H100 experiment reduced an 81-kernel CUDA-graph chain from **1169.071 us to 1009.711 us** while retaining separate kernels. **S:** SGLang already uses PDL; the remaining opportunity is moving release points earlier and useful independent work before the wait, not merely switching it on. **I:** Inspect your JIT kernels before attempting fusion. [executive_summary[1]] [40][executive_summary[2]] [39]
- **Acceptance Can Beat Kernel Tuning**: **U:** You accept about **4 tokens per verify**. **I:** Raising that to **5-6**, at unchanged verify shape, gives **1.25-1.50x verify-amortized decode throughput before proposal overhead**. Use only this conversation's history, one linear candidate, and the existing greedy verifier. **S:** ArcticInference explicitly supports disabling its global cache with `max_cached_requests=0`. [executive_summary[3]] [50]
- **Fuse Communication Boundaries, Not The Decoder**: **M:** NVIDIA reports approximately **3x kernel-time speedup** and approximately **27% decode-latency improvement** from one-shot AllReduce plus normalization/add fusion on **8 H100s**. **I:** Transplant the narrow boundary, preserving BF16 rounding points; do not import that end-to-end percentage into your MoE model. [executive_summary[4]] [7]
- **The Grouped-GEMM Tail Needs Honest Attribution**: **U:** Your slowest rank is **3.6 ms**, versus a **2.9 ms** mean. **I:** A local tile scheduler cannot redistribute rank-level expert ownership. Cache-aware tile order can reduce avoidable work, but **3.6/2.9 = 1.24x is not its promised gain**. **M:** A closely relevant H100 grouped-GEMM study reports **1.33x** from scheduling, with **+60% L2 cache hit rate**. [executive_summary[5]] [27]
- **A Successful Kernel Can Still Be An Invalid Patch**: **S:** SonicMoE token rounding changes routing; the PDL reconstruction artifact does not use full-trajectory token equality as its correctness oracle; custom collective implementations have reported multi-stream deadlocks. **I:** Preserve routing, casts, acceptance, and communicator ordering independently of performance. [executive_summary[6]] [5][executive_summary[7]] [47][executive_summary[8]] [29]

## Ranked Candidates And The Arithmetic That Limits Them

**I:** Ranking emphasizes fit to your constraints and information gained per experiment, not the largest published headline. R-numbers identify the URLs and code paths in References. Code sizes are estimated **new source**, assuming reuse of your current JIT infrastructure; memory is incremental scratch, not weights.

| Rank / name | Mechanism in implementable terms | Evidence: number, hardware, conditions | Target | Expected gain for your setup, with arithmetic | Lossless? | Extra GPU memory, I | New source, I | URLs / code entry points |
|---|---|---|---|---|---|---|---|---|
| **1. CE gather pipeline** | Dedicated zero-CTA NCCL process group; symmetric input/output arenas; 2-4 token stripes; copy stripe i+1 while the existing GEMM consumes stripe i. Keep reductions on their existing path. | **S:** NVLink CE support since NCCL 2.28. **M:** Syncopate reports **400 GB/s per direction** on H100 and **2-3 us** CE launch cost. [ranked_candidates_and_the_arithmetic_that_limits_them[0]] [33][ranked_candidates_and_the_arithmetic_that_limits_them[1]] [18] | **B**, principally prefill | **I:** If net exposed time falls **0.5-0.9 ms**, `9.3/(9.3-save)` = **1.057-1.107x prefill**; **1.04-1.08x overall at C32**. No gain if transfers remain fully blocking. | Yes: data movement only, provided synchronization and token indices remain correct. | Approximately **144-576 MiB** for two staging slots; reuse between layers. | **3-8 KiB** Python/wrapper changes | R1-R3; `ProcessGroupNCCL.Options`, `symm_mem.empty/rendezvous`, `all_gather_into_tensor` |
| **2. Early-release PDL islands** | In selected JIT producer/consumer pairs, trigger programmatic launch early; consumer preloads independent weights/metadata, then waits before reading activations. Preserve separate kernels and graph nodes. | **M:** H100 graph chain **1169.071 -> 1009.711 us**, same operator bodies; CUDA 12.8/PyTorch 2.7.0+cu128. [ranked_candidates_and_the_arithmetic_that_limits_them[2]] [41][ranked_candidates_and_the_arithmetic_that_limits_them[3]] [40] | **C**, launch/prologue bubbles | **I:** For **300-600 eligible boundaries**, saving **0.5-1 us** each removes **0.15-0.60 ms**: **1.013-1.053x decode**. Eligible-boundary count must come from your graph. | Yes if only scheduling changes; retain existing arithmetic and correct waits. | **0** new global scratch in the basic version; extra register/SMEM residency can hurt occupancy. | **2-8 KiB** across a few existing kernels/wrappers | R4-R6; `cudaTriggerProgrammaticLaunchCompletion`, `cudaGridDependencySynchronize`, programmatic graph edges |
| **3. Fixed-eight, request-local suffix arbitration** | Maintain a per-conversation token index. Before drafting, choose either one copied eight-token continuation or the normal DFlash path. Use the same verifier; no tree and no second target pass. | **M:** SuffixDecoding, Llama-3.1-8B, one H100, batch 1: AgenticSQL **5.3x vs vanilla**, **2.8x vs EAGLE-2/3**. These are not fixed-eight/DFlash results. [ranked_candidates_and_the_arithmetic_that_limits_them[4]] [11] | **C**, amortizes both HBM and communication per accepted token | **I:** `S=(A_new/4)*12/(12+lookup_ms)` if 12 ms represents the comparable step. At **5-6 accepted** and **0.16 ms** added overhead: **1.234-1.480x decode proxy**; approximately **1.08-1.22x overall** at decode shares 40-55%. | Yes under unchanged greedy target verification and correct drafter/KV state updates. | Negligible GPU memory; index lives on CPU. | **3-8 KiB** for a bounded exact-match index and adapter, not a full suffix-tree library | R7-R9; `arctic_inference/suffix_decoding/cache.py`, `SuffixDecodingProposer` |
| **4. One-shot reduction + epilogue islands** | Reuse the existing IPC/symmetric-memory protocol. Gather peer partials once, reduce, preserve stock casts, perform residual add and RMSNorm, store the final result. | **M:** NVIDIA's 8xH100 Gemma2 example reports approximately **3x** fused-kernel speedup and approximately **27%** decode-latency improvement. [ranked_candidates_and_the_arithmetic_that_limits_them[5]] [7] | **C**, eligible tiny reductions and adjacent kernels | **I:** If **62-124** boundaries save **3-6 us** each, remove **0.186-0.744 ms**: **1.016-1.066x decode**. Your four collectives/layer are not necessarily four eligible AllReduces. | Conditional on preserving accumulation dtype, casts, residual semantics and norm math. | Approximately **2-8 MiB** reusable peer mailboxes/flags for small messages. | **6-10 KiB** only if the existing protocol is reused | R10-R13; `all_reduce_fusion.cuh`, `all_reduce_fusion.py`, `trtllm_allreduce_fusion.cuh` |
| **5. Affinity-preserving whole-tile scheduling** | Keep expert ownership and routing unchanged. Remap existing CTA tiles so adjacent M tiles reuse one expert/N stripe; assign complete tiles from a cheap persistent/static work list. | **M:** H100 BF16 grouped GEMM: **1.33x**, **+60% L2 hit rate** for `(groups,M,K,N)=(8,4096,2048,7168)`. [ranked_candidates_and_the_arithmetic_that_limits_them[6]] [27] | **A**, and avoidable rereads in **C** | **I:** Test a slowest-rank reduction **3.6 -> 3.3-3.0 ms**, not an assumed result. This means **1.033-1.069x prefill**, approximately **1.02-1.05x overall at C32**. Could be zero for already-good locality. | Yes for whole tiles with unchanged within-tile accumulation and output ownership. | **0** with formulaic mapping; normally below **1 MiB** for task descriptors. | **2-6 KiB** in the existing expert scheduler | R14-R17; grouped-GEMM tile-ID mapping and `grouped_problem_visitor.h` |

**I:** These ranges are **conditional sensitivity calculations, not confidence intervals or measured predictions**. Failure to satisfy the stated condition can produce zero gain or a regression. Candidates 2 and 4 can save the same boundary; do not multiply their standalone gains.

**U/I:** Your prefill components sum to **8.85-9.75 ms**; I use the midpoint **9.3 ms**. At C32, the supplied shares are 74% prefill, 22% decode, and 4% other. For phase speedups `P` and `D`:

`total multiplier = 1 / (0.74/P + 0.22/D + 0.04)`

**I:** Even removing all midpoint communication, **1.75 ms**, gives only **1.232x prefill** and **1.162x total at C32**. The CE proposal cannot remove all of it because reductions remain. Likewise, `62*175 us = 10.85 ms`, not 12 ms; retain the unexplained **1.15 ms** rather than attributing it automatically to launches.

## 1. Copy Engines Transfer The Halo-Exchange Pattern Without Stealing SMs

**S:** The relevant analogy is HPC halo exchange: expose a region as ready, begin its transfer, and compute on another ready region. NCCL's CE path provides the important difference from your rejected experiment: AllGather/AlltoAll data movement runs on copy engines rather than communication CTAs. Supported zero-CTA collectives include AllGather and AlltoAll, **not reduction collectives**. [1_copy_engines_transfer_the_halo_exchange_pattern_without_stealing_sms[0]] [10][1_copy_engines_transfer_the_halo_exchange_pattern_without_stealing_sms[1]] [33]

**M:** Syncopate's H100 study reports **400 GB/s per direction** for CE transfers and **2-3 us** launch cost. It also finds that overlap schedules can differ by more than **2x** with tile-order choices. Separately, ByteDance's Chinese COMET report describes **31.8%-44.4% lower forward latency on 8 H800s** for its evaluated MoE models, but COMET is approximately **12,000 C++/CUDA lines plus 2,000 Python lines**. The useful transfer is its dependency-aware scheduling, not importing the framework. [1_copy_engines_transfer_the_halo_exchange_pattern_without_stealing_sms[2]] [18][1_copy_engines_transfer_the_halo_exchange_pattern_without_stealing_sms[3]] [34]

**I - smallest implementation:** Create a dedicated data-movement process group rather than applying zero-CTA policy indiscriminately to the existing reduction group. Its configuration is:

```python
opts = dist.ProcessGroupNCCL.Options()
opts.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
```

**S:** The documented path allocates with `symm_mem.empty`, rendezvouses both input and output, and calls `dist.all_gather_into_tensor(..., async_op=True)`. No environment-variable change is required. Creation/rendezvous order must match across ranks. The functional AllGather API can allocate its output through ordinary `at::empty`, bypassing the required pool; the explicit output-buffer API avoids that problem. [1_copy_engines_transfer_the_halo_exchange_pattern_without_stealing_sms[0]] [10][1_copy_engines_transfer_the_halo_exchange_pattern_without_stealing_sms[4]] [30]

**I:** Start with four stripes of the 16,384-token chunk and two reusable slots. For the 256 MiB hidden-state tensor, one gathered stripe is 64 MiB and its local input is 8 MiB: `2*(64+8)=144 MiB`. Two full-size slots would instead be `2*(256+32)=576 MiB`. Preserve original token indices when gathering stripes from rank-local shards; do not silently change position IDs or the expert-token permutation.

**I:** The consumer waits only for its stripe, while the next CE transfer runs. First target QKV or expert-input consumption. Do not assume FlashAttention can consume partially prepared K/V without respecting its own causal dependencies. Leave ReduceScatter alone initially. Reuse the arenas between layers, and account for contention with your **already-existing expert-lending CE copies**.

**I - arithmetic and experiment:** At your 350 GB/s, 128 and 256 MiB correspond to approximately **0.383 and 0.767 ms** of simple byte-transfer time, not automatically NCCL collective latency; bus-bandwidth conventions matter. On one H100, replay the real GEMM with prepopulated stripes to measure the cost of replacing one large call with 2/4 calls. This tests the compute penalty and indexing, **not NVLink benefit**. On the real node, compare serial stock, serial CE, and pipelined CE. Keep the patch only if exposed communication saved exceeds smaller-GEMM overhead, CE contention, and any power-induced slowdown.

## 2. PDL Reconstructs A Dataflow Pipeline Without A Megakernel

**M:** The strongest directly relevant case is the H100 PDL reconstruction experiment. It keeps the same BF16 operator bodies, binary and kernel entries, but changes graph dependencies. The default chain takes **1169.071 us**; the PDL chain takes **1009.711 us**; the persistent implementation takes **983.127 us**. Thus the separate-kernel PDL chain is **1.158x faster than the default chain**, while remaining 2.704% slower than persistence. [2_pdl_reconstructs_a_dataflow_pipeline_without_a_megakernel[0]] [41][2_pdl_reconstructs_a_dataflow_pipeline_without_a_megakernel[1]] [40]

**S:** PDL is available from compute capability 9.0. A producer calls `cudaTriggerProgrammaticLaunchCompletion()`. A consumer launched with `cudaLaunchAttributeProgrammaticStreamSerialization` can execute independent preparation early, but calls `cudaGridDependencySynchronize()` before consuming predecessor results. CUDA Graphs support programmatic dependency edges. Execution overlap is opportunistic, and a design requiring simultaneous residency can deadlock. [2_pdl_reconstructs_a_dataflow_pipeline_without_a_megakernel[2]] [37]

**I:** The analogy is task-runtime dataflow scheduling: separate the task's admission and independent prologue from the moment its input dependence must be satisfied. Your small patch is **not** a new scheduler or a megakernel. It is moving dependency-release/wait points inside a few existing JIT kernels.

**I - concrete sequence:** For a projection-to-consumer boundary, trigger after independent work has been issued, not at the final instruction. In the next kernel, compute addresses and initialize barriers or load input-independent weight tiles before the dependency wait. Put the wait immediately before the first activation-dependent operation. For attention, K/V preparation can precede availability of Q only where the kernel's actual dependencies permit it. Do not preload residuals that the preceding kernel still writes.

**S:** This last hazard is real: FlashInfer's fusion source explicitly constructs its residual/RMSNorm helper **after** dependency synchronization because that constructor loads `residual_in`. SGLang's low-latency write-up also says PDL already exists and identifies earlier releases as the optimization. Its reported serving gains are on GB300/MI355X, not H200. [2_pdl_reconstructs_a_dataflow_pipeline_without_a_megakernel[3]] [44][2_pdl_reconstructs_a_dataflow_pipeline_without_a_megakernel[4]] [39]

**I - arithmetic and experiment:** The H100 example saves approximately **1.992 us per graph edge on average**, but that is not a universal launch tax. Your 930-1,240 kernels include nonpatchable or ineligible boundaries. Start with 300-600 eligible boundaries and a deliberately smaller **0.5-1 us** sensitivity, yielding **0.15-0.60 ms** saved. Count only newly improved edges; already-well-placed PDL has no additional upside.

**I:** On one H100, capture 100 repetitions of one actual producer/consumer pair. Compare normal graph edges, existing PDL, and early-release PDL with identical math, data and warmup. Include randomized inputs and verify intermediate tensors. Do not use the published reconstruction's trajectory behavior as an accuracy guarantee: its artifact explicitly tolerates nondeterminism near low-margin argmax decisions. Preserve your existing reductions instead. [2_pdl_reconstructs_a_dataflow_pipeline_without_a_megakernel[5]] [47]

## 3. Request-Local Dictionary Proposals Improve Work Per Verify

**S:** SuffixDecoding treats repeated token sequences as a source of cheap proposals. Its paper maintains both a global tree and a per-request tree; the target accepts proposals only up to the first discrepancy. The paper states that it preserves the target output distribution. Its usual algorithm also uses variable proposal lengths and a speculation tree, neither of which I recommend importing here. [3_request_local_dictionary_proposals_improve_work_per_verify[0]] [11]

**M:** On one H100 with Llama-3.1-8B-Instruct at batch one, the paper reports **5.3x versus vanilla** and **2.8x versus EAGLE-2/3** on AgenticSQL; on SWE-Bench it reports **2.5x versus vanilla** and **1.7x versus prompt lookup decoding**. It loses to EAGLE-2/3 and Token Recycling on non-agentic Spec-Bench workloads. The mechanism is strongly workload-dependent. [3_request_local_dictionary_proposals_improve_work_per_verify[0]] [11]

**I:** The adjacent-field analogy is lossless dictionary compression: identify a likely repeated phrase, but retain the target verifier as the authority. Your agentic history makes this a plausible opportunity; it does not establish a hit rate. The constraints-compatible version uses **one eight-token continuation from this conversation only**, or falls back to DFlash. It neither lengthens the block nor builds a token tree.

**I - smallest patch:** Maintain an incremental CPU index over exact token IDs in the request's prompt and accepted history. Index a few bounded suffix lengths, verify candidate equality after any hash lookup, and retrieve the following eight tokens from an earlier occurrence. Rank candidates using only request-local evidence, such as match length and previous acceptance. Choose the entire proposal before target verification; do not verify both lookup and DFlash candidates.

**S:** ArcticInference's `max_cached_requests=-1` default means unlimited cached requests. **Zero disables the global cache while retaining a local tree.** Its normal update path otherwise makes response tokens available to other requests. Use that code as a semantic reference, or implement the bounded index yourself to avoid importing another compiled dependency. [3_request_local_dictionary_proposals_improve_work_per_verify[1]] [50]

**I:** Preserve DFlash's hidden-state/KV bookkeeping after accepted lookup tokens. An adapter that merely replaces proposal IDs while leaving the drafter on the wrong prefix is incorrect. Retain the existing definition of the eight-token block and any bonus-token accounting. At greedy temperature, every emitted proposal must equal the corresponding target argmax; the first mismatch uses the target's own result.

**I - arithmetic and experiment:** More generally,

`S_decode = (A_new/A_old) * T_old_step/T_new_step`.

At equal 12 ms steps, four accepted tokens give a verify-only proxy of **333.3 tokens/s/node**, or **41.7/GPU**; five and six give **52.1 and 62.5/GPU**. If lookup adds 0.16 ms, the speedups become **1.234x and 1.480x**. The paper's approximately **20 us/token** proposal cost motivates that sensitivity but does not predict your Python implementation. If your 12 ms excludes drafter time, measure both full-step times before using the formula. [3_request_local_dictionary_proposals_improve_work_per_verify[0]] [11]

**I:** The cheapest experiment needs no NVLink: replay recorded tokens and target-verified continuations, use only the prefix available at each position, and measure accepted-prefix length capped at eight, lookup latency, and indexing cost. Build the index during normal prompt handling; do not rescan 74K tokens per verify or add a second prefill. Reject the idea if acceptance does not beat the actual DFlash baseline after overhead.

## 4. Fuse Only The Collective's Immediate Consumers

**M:** NVIDIA's JAX/XLA case study runs Gemma2 with eight-way TP on eight NVLink-connected H100s. It replaces ring-style communication with a one-shot peer-access reduction, then fuses normalization and pointwise addition. The fused operation reports approximately **3x kernel-time speedup** and approximately **27% decode-latency improvement**. A further **5%** from CUDA Graphs is irrelevant to your already-graphed server. [4_fuse_only_the_collective_s_immediate_consumers[0]] [7]

**I:** The analogy is database pipeline fusion: a materialized intermediate is read immediately by the next operator, so produce the final consumer result directly. Here the profitable boundary is partial output -> collective -> residual -> normalization, not the whole decoder. Keep the precompiled GEMMs; replace only the JIT-accessible communication/epilogue island.

**S:** A SGLang communication PR provides a particularly relevant reference: deferred-MoE finalize -> one-shot push AllReduce, with optional shared-expert addition and RMSNorm. Your model has no shared expert, so omit that branch. The inspected paths include `csrc/distributed/all_reduce_fusion.cuh` and `ops/communication/all_reduce_fusion.py`. FlashInfer's fusion source also exposes accumulation variants and explicit release/acquire synchronization. [4_fuse_only_the_collective_s_immediate_consumers[1]] [52][4_fuse_only_the_collective_s_immediate_consumers[2]] [44]

**I - smallest implementation:** Reuse existing peer buffer mappings, rank ordering, epoch protocol and graph-capture registration. Each CTA owns a disjoint output region, reduces peer contributions, performs the original cast, then residual add and the original norm computation. If stock materializes a BF16 residual before RMSNorm, reproduce that rounding point even though no HBM intermediate is written. Do not silently substitute FP32 collective accumulation, an approximate reciprocal square root, quantization, or different norm epsilon.

**I:** A simple lower-risk first patch fuses only residual add and RMSNorm into an already-correct custom collective. Defer producer-side fusion until that version passes. Likewise, do not turn an AllGather or the head-output AlltoAll into an AllReduce: first identify which of your four per-layer collectives actually perform reductions.

**I - arithmetic:** One eligible boundary per layer, saving 3 us, gives `62*3 us=0.186 ms`; two, saving 6 us, give **0.744 ms**. This is **1.016-1.066x** against 12 ms. One-shot algorithms trade more traffic for fewer stages, so use a measured size cutoff. With eight verify rows and hidden size 8,192, a BF16 tensor is **128 KiB** at batch one; at batch 32 it is **4 MiB**, where the same choice may lose.

**I - local experiment:** On one H100, put eight rank-like arrays in device memory and compare the fused math against the exact baseline cast sequence, including cancellation-heavy values. This validates arithmetic and launch savings but **does not validate peer visibility or NVLink latency**. On the node, run a size sweep and graph replay with deliberately skewed rank arrival. Serialize operations sharing a communicator unless independent channels are demonstrably implemented; the reported multi-stream deadlocks make this mandatory. [4_fuse_only_the_collective_s_immediate_consumers[3]] [26][4_fuse_only_the_collective_s_immediate_consumers[4]] [29]

## 5. Apply Database Morsels And Cache Affinity Inside The Expert Kernel

**S:** Morsel-driven database execution schedules small work fragments while retaining locality of data and operator state. CUTLASS grouped GEMM similarly lets a persistent CTA repeatedly obtain complete tiles. The useful analogy is **small schedulable units with affinity**, not moving expert weights or rebalancing experts again. [5_apply_database_morsels_and_cache_affinity_inside_the_expert_kernel[0]] [25][5_apply_database_morsels_and_cache_affinity_inside_the_expert_kernel[1]] [8]

**M:** The H100 cache-aware grouped-GEMM case reports **1.33x** scheduling speedup and **+60% L2 cache hit rate** for eight groups with `M=4096,K=2048,N=7168`. Its larger **2.62x** headline is against a manual PyTorch loop, which is irrelevant to your already-single-launch kernel. A separate FP16 MoE study reports **2.7x** at batch two, with approximately **50% fewer DRAM accesses**, but also reports expert-mapping problems during end-to-end integration. [5_apply_database_morsels_and_cache_affinity_inside_the_expert_kernel[2]] [27][5_apply_database_morsels_and_cache_affinity_inside_the_expert_kernel[3]] [4]

**I - exact transplant:** Retain your NVFP4 decoder, m64 WGMMA tiles, routing, expert replicas and lending. Change only the mapping from work ID to `(expert, M_tile, N_tile)`. Try small groups of adjacent M tiles for one expert/N stripe before advancing N, rather than interleaving unrelated expert weights. Use formulaic persistent assignment first; add an atomic work queue only if a trace demonstrates a residual tail that static assignment cannot address.

**I:** For your full chunk, average routed tokens per expert are `16384*8/256=512`, or **eight m64 tiles**. That creates real within-expert weight reuse in prefill. For an illustrative N tile of 128, a full-K weight stripe contains `4096*128` values; NVFP4 values plus one byte of scale per 16 values occupy approximately **288 KiB**, excluding the tiny tensor scale. Grouping M tiles can keep that stripe useful instead of cycling through many experts.

**I:** Decode is different. If an expert's work fits one M tile, changing M order cannot remove a compulsory weight read. From your own counts, the 60 NVFP4 layers stream approximately **11.76 GB/GPU** at seven experts/layer, or **18.48 GB** if eleven were needed on every layer, before the two BF16 layers. The latter is a stress scenario, not a measured per-rank total. A cache policy cannot make these compulsory reads disappear.

**I - arithmetic and experiment:** Save each rank's actual expert-count and token-per-expert histogram, then replay all eight workloads serially on your H100. Compare **the maximum** of their times, not just their mean. Sweep tile order and a few persistence settings; inspect HBM bytes, L2 hit rate, achieved clock and final-wave occupancy. A **3.6 -> 3.3-3.0 ms** target would remove 0.3-0.6 ms from 9.3 ms, but establish it before attributing any gain to the server.

**I:** Keep complete tiles and their existing reduction order. Do not start with Stream-K: it splits reduction work and needs partial-sum communication. Do not use CUTLASS's descending-K heuristic mechanically either: your expert GEMMs have the same K, whereas that documented approximately 30% win uses unequal K. [5_apply_database_morsels_and_cache_affinity_inside_the_expert_kernel[4]] [24][5_apply_database_morsels_and_cache_affinity_inside_the_expert_kernel[1]] [8]

## Raw Numbers: What The Sources Actually Measured

**M unless marked S.** These figures establish mechanisms and limits; they are not interchangeable multipliers. NR means the cited material did not establish the software version or another listed detail. Rows describing the same study are not independent corroboration.

| Measurement | Exact reported value / units | Hardware and conditions | Software / applicability | Source |
|---|---|---|---|---|
| CE transport and launch cost | **400 GB/s per direction**; **2-3 us** | H100 communication-mechanism comparison | Syncopate testbed: 8 H100, CUDA 12.9, NVSHMEM 3.3.9, PyTorch 2.7 | [raw_numbers_what_the_sources_actually_measured[0]] [18] |
| Syncopate end-to-end | Average **1.3x**, maximum **4.7x** | Evaluated multi-GPU workloads, not this server | Same H100 study; broad framework result | [raw_numbers_what_the_sources_actually_measured[0]] [18] |
| Syncopate schedule sensitivity | **More than 2x** from tile order; example optimum **2-3 splits, about 128MB** | GEMM/collective schedule experiments | Not a universal chunk size | [raw_numbers_what_the_sources_actually_measured[0]] [18] |
| NCCL CE AllGather | Approximately **780 GBps** CE multicast; nearly **620 GBps** SM nonsymmetric; **1.25x** over SM symmetric at **4 GB** | One node, eight Blackwell Umbriel GPUs | NCCL 2.28 article; **not Hopper** | [raw_numbers_what_the_sources_actually_measured[1]] [6] |
| PDL complete chain | **1169.071 us** default; **1009.711 us** PDL; **983.127 us** persistent | H100 SXM5 80 GB, Llama-3.2-1B, 81 kernels, P32/D128 | CUDA 12.8, PyTorch 2.7.0+cu128; 700 W reported | [raw_numbers_what_the_sources_actually_measured[2]] [40][raw_numbers_what_the_sources_actually_measured[3]] [41] |
| PDL transformer body | **967.162 vs 776.942 us** before; **809.626 vs 777.123 us** after; **82.8%** of lost performance recovered | Same H100 experiment | Not a separate end-to-end gain | [raw_numbers_what_the_sources_actually_measured[3]] [41] |
| H20 PDL microbenchmark, larger work | Baseline **203.219 ms**, PDL **163.746 ms**, Graph+PDL **164.076 ms**; **1.24x** | H20, N=65536, 100 pairs, tail/head 16384 iterations | CUDA 12.8; synthetic independent work | [raw_numbers_what_the_sources_actually_measured[4]] [38] |
| H20 PDL microbenchmark, smaller work | **13.767 ms**, **10.070 ms**, **9.988 ms**; **1.37x**, **1.38x** | Same setup, tail/head 1024 iterations | Do not interpret as 1.38x beyond graph-only baseline | [raw_numbers_what_the_sources_actually_measured[4]] [38] |
| SGLang low-latency serving | **671.2 -> 928.4 tokens/s**, **1.38x**, P90 per-user | Four GB300, DeepSeek-V4.1-Flash + DSpark, one AgentX session | Bundled changes, not Hopper or PDL alone | [raw_numbers_what_the_sources_actually_measured[5]] [39] |
| SGLang layer timing / graph size | **96.8 -> 68.4 us** median layer; **1205 -> 1189** kernels | NVIDIA low-latency path | Demonstrates launch count alone does not explain gain | [raw_numbers_what_the_sources_actually_measured[5]] [39] |
| SGLang AMD serving | **331.6 -> 516.0 tokens/s**, **1.56x** | Four MI355X, four AgentX sessions | Not portable to H200 | [raw_numbers_what_the_sources_actually_measured[5]] [39] |
| Fused one-shot collective | Approximately **3x** kernel-time speedup; approximately **27%** decode-latency improvement; another **5%** with graphs | Gemma2, TP8, 8 H100 NVLink | JAX/XLA custom CUDA; exact version NR | [raw_numbers_what_the_sources_actually_measured[6]] [7] |
| TokenWeave fused AllReduce/RMSNorm | Up to **1.40x**; **2-8 SMs** versus **16-20 SMs** cited for prior communication | H100 multimem implementation, BF16 | Complete TokenWeave is not a small patch | [raw_numbers_what_the_sources_actually_measured[7]] [15] |
| TokenWeave model results | **1.18x-1.29x** dense-model improvement; **net overhead** for Mixtral at **1K/2K** | 8 H100 | Short-workload counterexample | [raw_numbers_what_the_sources_actually_measured[7]] [15] |
| Low-latency collective research | **11.0 us -> 2.37 us**; **8.7%** ITL reduction | Four GB200 GPUs, Llama-3.1-70B | vLLM container 26.02, CUDA 13.1, vLLM 0.15.1, PyTorch 2.11 | [raw_numbers_what_the_sources_actually_measured[8]] [13] |
| SuffixDecoding, AgenticSQL | **5.3x** vanilla; **2.8x** EAGLE-2/3; **1.9x** Token Recycling | Llama-3.1-8B-Instruct, H100, batch one | Variable/tree-style algorithm; not your restricted version | [raw_numbers_what_the_sources_actually_measured[9]] [11] |
| SuffixDecoding, SWE-Bench | **2.5x** vanilla; **1.7x** PLD; end-to-end **1.8-4.5x** vanilla | Same study | Workload- and baseline-specific | [raw_numbers_what_the_sources_actually_measured[9]] [11] |
| Suffix proposal generation | Approximately **20 microseconds per token** | Paper's implementation | No GPU overhead claimed; not measured Python-port cost | [raw_numbers_what_the_sources_actually_measured[9]] [11] |
| Cache-aware grouped GEMM | **1.33x**, **+60% L2 cache hit rate** | H100 BF16; 8 groups, M4096/K2048/N7168 | Triton/torchtitan; exact version NR | [raw_numbers_what_the_sources_actually_measured[10]] [27] |
| Persistent grouped-GEMM comparisons | Up to **1.50x** versus unoptimized Triton; up to **2.62x** versus manual PyTorch loop | H100; end-to-end 16B DeepSeekv3 training on 8 H100 | Already-fused baseline matters | [raw_numbers_what_the_sources_actually_measured[10]] [27] |
| Column-major MoE GEMM | Up to **4x A100**, **4.4x H100**; H100 batch two **2.7x**, batch 512 **4.4x** | FP16 MoE kernels | Separate test environment; mapping issue in integration | [raw_numbers_what_the_sources_actually_measured[11]] [4] |
| Column-major traffic reduction | **2.54x** L2 hit rate, approximately **50%** fewer DRAM accesses; figure reports **49%** fewer global loads | H100, M=2 analysis | Do not conflate relative hit-rate improvement with hit-rate percentage points | [raw_numbers_what_the_sources_actually_measured[11]] [4] |
| Split-K MoE improvement | Approximately **18-20%** | Same locality study | Adds atomic communication; not adopted here | [raw_numbers_what_the_sources_actually_measured[11]] [4] |
| Stream-K | Average **1.23x FP64**, **1.63x FP16->32** vs equivalent CUTLASS; **6%/13%** vs cuBLAS | A100, 108 SMs, **400 W**, **1005 MHz**, 32,824 shapes | CUTLASS 2.11, CUDA 11.8; memory-bound cases can lose | [raw_numbers_what_the_sources_actually_measured[12]] [24] |
| CUTLASS grouped scheduling | Around **30%** runtime improvement from sorting | GA100, 108 SMs, unequal-K four-GEMM example | Same-K expert workload is materially different | [raw_numbers_what_the_sources_actually_measured[13]] [8] |
| SonicMoE exact-kernel headline | **1.86x** compute throughput, **45%** activation-memory reduction | H100, fine-grained 7B MoE, ScatterMoE BF16 baseline | Training-oriented; not your existing fused baseline | [raw_numbers_what_the_sources_actually_measured[14]] [5] |
| SonicMoE routing modification | Additional **1.16x**; up to **16%** higher TFLOPS | Tile-aware token rounding under sparsity | **Rejected: changes routing** | [raw_numbers_what_the_sources_actually_measured[14]] [5] |
| COMET | **1.96x** typical-layer and **1.71x** average end-to-end speedup | H800/L20 evaluation; H800 server has 8x80 GB GPUs | CUDA 12.3, NVSHMEM 2.11, PyTorch 2.4.0, Megatron `6dbe4c` | [raw_numbers_what_the_sources_actually_measured[15]] [20] |
| Chinese COMET deployment report | **31.8%-44.4%** lower forward latency; **1.28x-2.37x** layer speedups | 8 H800, Mixtral-8x7B and Qwen2-MoE | Same project, not independent corroboration | [raw_numbers_what_the_sources_actually_measured[16]] [34] |
| Flux illustrative H800 comparison | Layer 0 **4.702 -> 1.146 ms**; layer 1 **10.452 -> 1.863 ms** | TP8/EP1, 32 experts, top-4, H800 NVLink | Baseline explicitly described as functional and unoptimized | [raw_numbers_what_the_sources_actually_measured[17]] [43] |
| Chinese H20 overlap study | Decode throughput **6.0%-23.6%** higher; **1.74x-6.29x** the performance gain of two-batch scheduling | Single server, 8 H20, Qwen3-30B | Datatype/software NR; the latter is **not** a throughput multiplier | [raw_numbers_what_the_sources_actually_measured[18]] [2] |
| Tencent Chinese AllReduce+Norm report | Up to **1.68x** versus NCCL/FlashInfer | TP8, 8K-32K tokens | CUDA 13, PyTorch 2.11.0+cu130; retrieved excerpt does not establish exact GPU SKU | [raw_numbers_what_the_sources_actually_measured[19]] [35] |
| Tencent MoE and router examples | MoE **1.5x-1.6x TP8/EP1**, **1.2x-1.5x TP1/EP8**; router **3.22x** at M512, **2.86x** at M4096 | Operator benchmarks | Router maximum absolute error **0.00177**, versus about **0.06464** TF32: accuracy is not exactness | [raw_numbers_what_the_sources_actually_measured[19]] [35] |
| Purlin datapath choice | Approximately **10-12%** higher pull/push performance using `cp.async` rather than TMA at **256 KiB-1 MiB** | Hopper/Blackwell implementation discussion | Useful counterexample to assuming TMA always wins | [raw_numbers_what_the_sources_actually_measured[20]] [49] |

**I:** The strongest transfer evidence is the controlled H100 PDL comparison, the explicit CE API behavior, and H100 collective fusion. Large framework-level gains mostly compare different baselines or include changes already present in your server.

## Negative Results, Correctness Traps, And Hard Limits

| Pitfall | Evidence or constraint | Consequence for your patch |
|---|---|---|
| **CE is not a zero-SM reduction engine** | **S:** Supported zero-CTA list excludes AllReduce/ReduceScatter. [negative_results_correctness_traps_and_hard_limits[0]] [33] | **I:** Route only data-movement collectives to the CE group; retain reductions. |
| **Incorrect registration or stream choice** | **S:** All ranks must use consistent registration; mixing registered/unregistered buffers is undefined. CE could not use the default stream in the documented NCCL 2.28.9 test. [negative_results_correctness_traps_and_hard_limits[0]] [33][negative_results_correctness_traps_and_hard_limits[1]] [30] | **I:** Preallocate/rendezvous consistently; use asynchronous/nondefault-stream execution. Test your exact 2.30 build. |
| **Multi-stream symmetric-memory deadlock** | **M:** Four-GPU PyTorch repro deadlocks in **<50 iterations**; ordered version runs **300** bitwise-correct iterations. Hardware is RTX PRO 6000 Blackwell, not H200. [negative_results_correctness_traps_and_hard_limits[2]] [26] | **I:** Serialize a communicator's operations on one stream, or use a genuinely channel-separated implementation. |
| **SGLang custom-AllReduce deadlock** | **M:** Two A100s, CUDA 13.0/NCCL 2.28.9: **3/3** wedges; distinct communicators and NCCL-only each complete **220/220** iterations. [negative_results_correctness_traps_and_hard_limits[3]] [29] | **I:** Do not overlap graph replays on the same protocol state. Preserve epochs and buffer lifetime. |
| **PDL correctness is not automatic** | **S:** Overlap is opportunistic; waiting for concurrent residency can deadlock. Residual reads before dependency synchronization are specifically unsafe. [negative_results_correctness_traps_and_hard_limits[4]] [37][negative_results_correctness_traps_and_hard_limits[5]] [44] | **I:** Wait before dependent loads; no cyclic grid waits; do not fuse away required cast boundaries. |
| **Published PDL accuracy is weaker than your requirement** | **S:** Reconstruction artifact does not use full-trajectory token equality as its oracle because of atomic-order nondeterminism. [negative_results_correctness_traps_and_hard_limits[6]] [47] | **I:** Borrow scheduling only, not its arithmetic or tolerance policy. |
| **SonicMoE token rounding is not lossless** | **S:** It changes token assignments by up to a tile; some rounding choices increase validation perplexity. [negative_results_correctness_traps_and_hard_limits[7]] [5] | **I:** Exclude it despite attractive kernel numbers. |
| **Locality microbenchmarks can hide integration bugs** | **S:** FP16 column-major MoE work reports expert-mapping inconsistencies end-to-end; BF16 atomic support was also an issue in that implementation. [negative_results_correctness_traps_and_hard_limits[8]] [4] | **I:** Keep your expert mapping and whole-tile ownership; transplant scheduling only. |
| **More overlap can lose on short workloads** | **M:** TokenWeave adds net overhead at Mixtral sequence lengths 1K and 2K. [negative_results_correctness_traps_and_hard_limits[9]] [15] | **I:** Do not force first-turn prefill settings onto later-turn 750-token additions. |
| **Full runtimes violate the source budget** | **S:** COMET is approximately 14K lines across CUDA/C++/Python. [negative_results_correctness_traps_and_hard_limits[10]] [20] | **I:** Use it as evidence, not as the proposed 10 KiB patch. |

**I - power and cache limits:** At your 700 W cap, overlap can change achieved frequency. Under a simple compute-bound approximation, a **5% clock loss** turns 3.6 ms into `3.6/0.95=3.789 ms`, consuming approximately **0.189 ms** of apparent communication savings. Similarly, disabling 10% of compute capacity would require a clock above `1.35/0.9=1.50 GHz` merely to break even. I found no verified exact, small-patch power-scheduling result that justifies recommending this over the five candidates.

**I:** Do not use L2 persistence as an expert cache across layers: the relevant question is reuse of tiles during one expert computation, not pinning the full routed working set. Do not move the pooler/unpooler through reductions and call real-arithmetic distributivity sufficient proof of identical greedy output; changed intermediate BF16 rounding can matter. Your pre-expert pooler already addresses the obvious input-width reduction.

**I:** Likewise, a replica-aware work-stealing scheme would largely revisit your existing lending/replication machinery. Without evidence of a new task-granularity bottleneck, it is not a sixth independent multiplier.

## What Remains Unverified Or Inaccessible

**I:** I found no public measurement of these five changes on your exact Muse Spark configuration, NVFP4 WGMMA kernel, SGLang 0.5.23 build, or eight-H200 node. I treat the model dimensions, versions and timings as supplied inputs, not independently verified public benchmark claims.

**S/I:** The inspected SGLang JIT guide places runtime-compiled sources under `python/sglang/kernels/jit`, whereas the custom-AllReduce bug report uses the older `python/sglang/jit_kernel` layout. The fusion PR establishes relevant symbols, but I did not establish that every current file, flag or PR is included unchanged in your **v0.5.23 tag**. Use the named symbols to locate your installed implementation rather than assuming a current-main pathname or a turnkey flag. [what_remains_unverified_or_inaccessible[0]] [51][what_remains_unverified_or_inaccessible[1]] [29][what_remains_unverified_or_inaccessible[2]] [52]

**I:** The important unresolved local quantities are:

- How much of 1.5-2.0 ms is CE-eligible data movement versus reduction, synchronization or rank skew.
- Which of the four decode collectives per layer are reductions, and their latency at each concurrency.
- How many PDL boundaries are already well placed and which compiled consumers cannot be patched.
- Whether the 12 ms includes drafting, acceptance and graph-boundary work.
- Request-local fixed-eight lookup acceptance against **DFlash 2**, rather than another speculative baseline.
- Extra arena allocation/registration overhead, power-induced clock changes, and interference with existing CE expert lending.

**I:** One H100 cannot establish NVSwitch speedup, remote acquire/release correctness, or eight-rank deadlock freedom. It can eliminate bad compute schedules, incorrect fusion arithmetic, useless PDL prologues and poor lookup acceptance before scarce node runs.

**I:** Native Chinese primary/developer material was usable for COMET, the H20 overlap study and Tencent operators. I did not obtain comparably useful Japanese/Korean primary measurements for these exact patches; retrieved material was indirect or off-target. I also did not find an accessible thesis, patent or conference talk establishing a stronger constraints-compatible multiplier than the primary papers/code above. No such result is assumed.

## Synthesis: The Three Bets And How They Interact

| Strategy | Mechanism and scope | Best workload regime | Main trade-off | Evidence strength / next decision |
|---|---|---|---|---|
| CE pipeline | Moves bulk traffic off SMs, overlaps ready stripes | Prefill-heavy C32 | Extra staging, smaller GEMMs, CE/power contention | Strong API support; actual H200 overlap remains a node experiment |
| Early-release PDL | Overlaps admission/prologue without merging kernels | Latency-sensitive decode | More simultaneous resource demand; existing PDL may leave little upside | Controlled H100 experiment; cheap local falsification |
| Request-local lookup | Increases accepted tokens per target pass | Repetitive agentic turns, especially low concurrency | Acceptance variance and drafter-state integration | Strong agentic precedent, no fixed-eight DFlash result |
| Collective/epilogue fusion | Removes boundaries and intermediate traffic | Small-message decode | Protocol safety and exact rounding; loses appeal at larger messages | Direct 8xH100 precedent, but baseline/model differ |
| Tile affinity | Reduces avoidable expert-weight rereads and CTA tail | Prefill with multiple M tiles/expert | Cannot repair inter-GPU routing imbalance or compulsory decode reads | Relevant H100 kernel evidence; existing kernel may already capture it |

**I:** The non-obvious distinction is between **less time per verify** and **more output per verify**. CE, PDL and fusion mostly optimize exposed latency. Request-local proposals amortize **all** target work, including expert weights that no cache trick can avoid. Tile affinity attacks repeated reads, not the irreducible sparse working set. That is why the largest plausible low-concurrency payoff is acceptance, while the safest prefill-heavy payoff is CE scheduling.

**I:** Gains must be combined in time space. As an illustration, not a forecast: suppose CE plus tile order save **1.1 ms** from 9.3 ms, PDL plus fusion save a **nonoverlapping 0.7 ms** from the 12 ms step, and lookup raises acceptance to five while adding **0.16 ms**. Then:

`1 / [0.04 + 0.74*(8.2/9.3) + 0.22*(4/5)*(11.46/12)] = 1.162x`.

That is a credible scale for a successful combined C32 experiment, not a reason to multiply unrelated 1.3x-5x literature headlines. At low concurrency the acceptance lever matters more because your decode share is larger. At C16, no wall-time split was supplied, so use measured phase fractions rather than interpolating C32.

**I - my three bets, in order:**

1. **CE AllGather/AlltoAll pipelining.** It directly removes the reason your previous overlap experiment failed, fits the memory budget, and targets the dominant C32 phase. First spend one node run separating transport, compute splitting and overlap.
2. **Early-release PDL in a few real JIT boundaries.** It preserves modular kernels, avoids the megakernel code-size problem, and can be evaluated thoroughly on your H100. Keep only boundaries that improve beyond SGLang's existing PDL.
3. **Request-local fixed-eight proposal arbitration.** It has the largest conditional low-concurrency upside and the cheapest initial rejection test. Pursue it only if recorded-history replay demonstrates better accepted tokens per millisecond than DFlash, with unchanged greedy verification.

## References And Code Locations

The URL index below gives the source and implementation trail; inline citations above identify the particular evidence. Current-main paths are references, not promises about the contents of your installed tag.

- **R1 - PyTorch Symmetric Memory / CE API:** `https://docs.pytorch.org/docs/stable/symmetric_memory.html`. Symbols: `symm_mem.empty`, `rendezvous`, `ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO`. [references_and_code_locations[0]] [10]
- **R2 - CE test and allocation caveat:** `https://github.com/pytorch/pytorch/pull/170265`. Follow-through from documentation to concrete API test/review. [references_and_code_locations[1]] [30]
- **R3 - NCCL registration and supported collectives:** `https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html`; Syncopate paper: `https://www.usenix.org/system/files/osdi26-qiang.pdf`. [references_and_code_locations[2]] [33][references_and_code_locations[3]] [18]
- **R4 - CUDA PDL semantics:** `https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html`. [references_and_code_locations[4]] [37]
- **R5 - H100 PDL engineering study:** `https://tie-pilot-qxw.github.io/blog/reconstructing-a-megakernel-with-pdl`; code: `https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction`; second-hop experiment instructions: `experiments/pdl-reconstruction/README.md`; implementation/build path: `demos/low-latency-llama`. [references_and_code_locations[5]] [41][references_and_code_locations[6]] [40][references_and_code_locations[7]] [47]
- **R6 - Existing SGLang PDL and H20 microbenchmark:** `https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/`; `https://github.com/carlushuang/gcnasm/blob/master/pdl_bench/README.md`. [references_and_code_locations[8]] [39][references_and_code_locations[9]] [38]
- **R7 - SuffixDecoding paper:** `https://papers.nips.cc/paper_files/paper/2025/file/b7aea253ab34a773967f1e4cdea9e4fb-Paper-Conference.pdf`. [references_and_code_locations[10]] [11]
- **R8 - Request-local/global-cache implementation:** `https://github.com/snowflakedb/ArcticInference/blob/main/arctic_inference/suffix_decoding/cache.py`. Paper -> repository -> actual cache implementation. [references_and_code_locations[11]] [50]
- **R9 - Proposer integration example:** `https://github.com/vllm-project/vllm/blob/main/vllm/v1/spec_decode/suffix_decoding.py`; `SuffixDecodingProposer`. This is not a DFlash adapter. [references_and_code_locations[12]] [42]
- **R10 - NVIDIA H100 one-shot fusion case:** `https://developer.nvidia.com/blog/optimizing-for-low-latency-communication-in-inference-workloads-with-jax-and-xla`. [references_and_code_locations[13]] [7]
- **R11 - SGLang narrow fusion PR:** `https://github.com/sgl-project/sglang/pull/39653`; `csrc/distributed/all_reduce_fusion.cuh`, `ops/communication/all_reduce_fusion.py`. [references_and_code_locations[14]] [52]
- **R12 - FlashInfer fusion implementation:** `https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/comm/trtllm_allreduce_fusion.cuh`. Inspect `Fp32Acc`, PDL waits, and release/acquire operations; do not copy quantization branches. [references_and_code_locations[15]] [44]
- **R13 - JIT extension guide:** `https://docs.sglang.io/docs/developer_guide/development_jit_kernel_guide`; current paths `python/sglang/kernels/jit/{csrc,include}`, Python `load_jit` interface. [references_and_code_locations[16]] [51]
- **R14 - Cache-aware grouped-GEMM study/code:** `https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel`; `https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/kernels/triton_contiguous_group_gemm`. [references_and_code_locations[17]] [27]
- **R15 - Grouped scheduler implementation:** `https://docs.nvidia.com/cutlass/media/docs/cpp/grouped_scheduler.html`; `include/cutlass/gemm/kernel/grouped_problem_visitor.h`; `examples/24_gemm_grouped/gemm_grouped.cu`; independent example: `https://github.com/triton-lang/triton/blob/main/python/tutorials/08-grouped-gemm.py`. [references_and_code_locations[18]] [8][references_and_code_locations[19]] [48]
- **R16 - Morsel-driven scheduling:** `https://db.in.tum.de/~leis/papers/morsels.pdf`. [references_and_code_locations[20]] [25]
- **R17 - Locality/Stream-K evidence and caveats:** `https://pytorch.org/blog/accelerating-moe-model`; `https://arxiv.org/pdf/2301.03598`. [references_and_code_locations[21]] [4][references_and_code_locations[22]] [24]
- **R18 - Collective deadlock reports:** `https://github.com/pytorch/pytorch/issues/189228`; `https://github.com/sgl-project/sglang/issues/31117`. [references_and_code_locations[23]] [26][references_and_code_locations[24]] [29]
- **R19 - TokenWeave:** `https://arxiv.org/html/2505.11329v3`; implementation: `https://github.com/microsoft/tokenweave`. [references_and_code_locations[25]] [15]
- **R20 - COMET primary paper and Chinese developer report:** `https://proceedings.mlsys.org/paper_files/paper/2025/file/e27ea0cd50b798ff8942caf9203f0992-Paper-Conference.pdf`; `https://seed.bytedance.com/zh/blog/comet-has-been-deployed-in-large-scale-clusters-saving-millions-of-gpu-hours-moe-communication-optimization-technology-comet-is-now-open-source`; code/performance: `https://github.com/bytedance/flux/blob/main/docs/performance.md`; tests under `test/python/{ag_gemm,gemm_rs,moe_ag_scatter,moe_gather_rs}`. [references_and_code_locations[26]] [20][references_and_code_locations[27]] [34][references_and_code_locations[28]] [43]
- **R21 - Chinese H20 overlap paper:** `https://c-s-a.org.cn/csa/article/abstract/10213`. [references_and_code_locations[29]] [2]
- **R22 - Tencent Chinese operator report:** `https://cloud.tencent.com/developer/article/2688857`; code: `https://github.com/Tencent/hpc-ops`; `hpc/allreduce.py`, `hpc/fuse_moe.py`. [references_and_code_locations[30]] [35][references_and_code_locations[31]] [9]
- **R23 - SonicMoE:** `https://proceedings.iclr.cc/paper_files/paper/2026/file/6ed5bf446f59e2c6646d23058c86424b-Paper-Conference.pdf`; `https://github.com/Dao-AILab/sonic-moe`. [references_and_code_locations[32]] [5]
- **R24 - Blackwell-only comparison sources:** `https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28`; `https://spcl.ethz.ch/Publications/.pdf/shen-low-latency-nccl.pdf`. [references_and_code_locations[33]] [6][references_and_code_locations[34]] [13]
- **R25 - Purlin communication datapath study:** `https://mast.stanford.edu/pubs/purlin/paper.pdf`. [references_and_code_locations[35]] [49]

## References

1. *MSCCL++: Rethinking GPU Communication Abstractions for AI Inference*. https://arxiv.org/abs/2504.09014
2. *MoE模型采用专家并行推理时的计算通信重叠调度优化*. https://c-s-a.org.cn/csa/article/abstract/10213
3. *Superoptimizing RMSNorm and Linear *. https://mirage-project.readthedocs.io/en/latest/tutorials/rms-norm-linear.html
4. *Accelerating MoE model inference with Locality-Aware Kernel Design*. https://pytorch.org/blog/accelerating-moe-model
5. *S M E: A M E IO T - O*. https://proceedings.iclr.cc/paper_files/paper/2026/file/6ed5bf446f59e2c6646d23058c86424b-Paper-Conference.pdf
6. *Fusing Communication and Compute with New Device API and Copy Engine Collectives in NVIDIA NCCL 2.28 | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28
7. *Optimizing for Low-Latency Communication in Inference Workloads with JAX and XLA | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/optimizing-for-low-latency-communication-in-inference-workloads-with-jax-and-xla
8. *Grouped Kernel Schedulers — NVIDIA CUTLASS Documentation*. https://docs.nvidia.com/cutlass/media/docs/cpp/grouped_scheduler.html
9. *GitHub - Tencent/hpc-ops: High Performance LLM Inference Operator Library · GitHub*. https://github.com/Tencent/hpc-ops
10. *PyTorch Symmetric Memory — PyTorch 2.11 documentation*. https://docs.pytorch.org/docs/stable/symmetric_memory.html
11. *SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications*. https://papers.nips.cc/paper_files/paper/2025/file/b7aea253ab34a773967f1e4cdea9e4fb-Paper-Conference.pdf
12. *sglang/docs/docs/advanced_features/speculative_decoding.mdx at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx
13. *Every Microsecond Matters: Achieving Near Speed-of-Light Latency in GPU Collectives*. https://spcl.ethz.ch/Publications/.pdf/shen-low-latency-nccl.pdf
14. *Optimizing MoE Communication with One-Sided AlltoAll Over NVLink — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/1.3.0rc19/blogs/tech_blog/blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.html
15. *TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference*. https://arxiv.org/html/2505.11329v3
16. *Balancing and Beyond: Communication-Centric Optimizations in Expert Parallelism*. https://ennanzhai.github.io/pub/sigcomm26-acclep.pdf
17. [Strangely, Matrix Multiplications on GPUs Run Faster When Given "Predictable" Data! [short]](https://www.thonking.ai/p/strangely-matrix-multiplications)
18. *Syncopate: Efficient Multi-GPU AI Kernels via Automatic Chunk-Centric Compute-Communication Overlap*. https://www.usenix.org/system/files/osdi26-qiang.pdf
19. *Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis*. https://arxiv.org/html/2501.12084v2
20. *Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts*. https://proceedings.mlsys.org/paper_files/paper/2025/file/e27ea0cd50b798ff8942caf9203f0992-Paper-Conference.pdf
21. *GitHub - microsoft/tokenweave: Accepted to MLSys 2026 · GitHub*. https://github.com/microsoft/tokenweave
22. *GitHub - Dao-AILab/sonic-moe: Accelerating MoE with IO and Tile-aware Optimizations · GitHub*. https://github.com/Dao-AILab/sonic-moe
23. *Release v0.5.23 · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/releases/tag/v0.5.23
24. *Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU*. https://arxiv.org/pdf/2301.03598
25. *Morsel-Driven Parallelism: A NUMA-Aware Query Evaluation Framework for the Many-Core Age*. https://db.in.tum.de/~leis/papers/morsels.pdf
26. [[symm_mem] one/two-shot all-reduce deadlocks when issued from multiple streams: ops lack channel plumbing · Issue #189228 · pytorch/pytorch · GitHub](https://github.com/pytorch/pytorch/issues/189228)
27. *Accelerating MoE’s with a Triton Persistent Cache-Aware Grouped GEMM Kernel*. https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel
28. *4.15. L2 Cache Control — CUDA Programming Guide*. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
29. [[Bug] custom all-reduce (V2 one-shot push) deadlocks when one communicator is issued concurrently from two CUDA streams · Issue #31117 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/31117)
30. *Test Copy Engine All-Gather by kwen2501 · Pull Request #170265 · pytorch/pytorch · GitHub*. https://github.com/pytorch/pytorch/pull/170265
31. *GitHub - snowflakedb/ArcticInference: ArcticInference: vLLM plugin for high-throughput, low-latency inference · GitHub*. https://github.com/snowflakedb/ArcticInference
32. *Distributed communication package - torch.distributed — PyTorch 2.14 documentation*. https://docs.pytorch.org/docs/stable/distributed.html
33. *User Buffer Registration — NCCL 2.32.3 documentation*. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html
34. *团队动态 - 字节跳动Seed*. https://seed.bytedance.com/zh/blog/comet-has-been-deployed-in-large-scale-clusters-saving-millions-of-gpu-hours-moe-communication-optimization-technology-comet-is-now-open-source
35. *腾讯混元 AI Infra 新开源：HPC-Ops 推理核心算子全面升级-腾讯云开发者社区-腾讯云*. https://cloud.tencent.com/developer/article/2688857
36. *CUDA Runtime API :: CUDA Toolkit Documentation*. https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html
37. *4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide*. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
38. *gcnasm/pdl_bench/README.md at master · carlushuang/gcnasm · GitHub*. https://github.com/carlushuang/gcnasm/blob/master/pdl_bench/README.md
39. *SGLang Low-Latency Mode: Kernels and Runtime - LMSYS Org*. https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/
40. *GitHub - tie-pilot-qxw/pdl-megakernel-reconstruction: Code and reproducibility artifacts for reconstructing megakernel persistence with CUDA PDL · GitHub*. https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction
41. *81 Kernels, 97.4% of a Megakernel: Reconstructing Persistence with PDL · Xinwei Qiang*. https://tie-pilot-qxw.github.io/blog/reconstructing-a-megakernel-with-pdl
42. *vllm/vllm/v1/spec_decode/suffix_decoding.py at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/vllm/v1/spec_decode/suffix_decoding.py
43. *flux/docs/performance.md at main · bytedance/flux · GitHub*. https://github.com/bytedance/flux/blob/main/docs/performance.md
44. *flashinfer/include/flashinfer/comm/trtllm_allreduce_fusion.cuh at main · flashinfer-ai/flashinfer · GitHub*. https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/comm/trtllm_allreduce_fusion.cuh
45. *Memcpy based P2P communication for pipeline parallelism instead NCCL - distributed - PyTorch Developer Mailing List*. https://dev-discuss.pytorch.org/t/memcpy-based-p2p-communication-for-pipeline-parallelism-instead-nccl/2184
46. *ArcticInference/arctic_inference/suffix_decoding at main · snowflakedb/ArcticInference · GitHub*. https://github.com/snowflakedb/ArcticInference/tree/main/arctic_inference/suffix_decoding
47. *pdl-megakernel-reconstruction/experiments/pdl-reconstruction/README.md at main · tie-pilot-qxw/pdl-megakernel-reconstruction · GitHub*. https://github.com/tie-pilot-qxw/pdl-megakernel-reconstruction/blob/main/experiments/pdl-reconstruction/README.md
48. *triton/python/tutorials/08-grouped-gemm.py at main · triton-lang/triton · GitHub*. https://github.com/triton-lang/triton/blob/main/python/tutorials/08-grouped-gemm.py
49. *https://arxiv.org/pdf/2609.36954*. https://mast.stanford.edu/pubs/purlin/paper.pdf
50. *ArcticInference/arctic_inference/suffix_decoding/cache.py at main · snowflakedb/ArcticInference · GitHub*. https://github.com/snowflakedb/ArcticInference/blob/main/arctic_inference/suffix_decoding/cache.py
51. *Development Guide for JIT Kernels*. https://docs.sglang.io/docs/developer_guide/development_jit_kernel_guide
52. *dsv4.1: communication kernels and wrappers by hnyls2002 · Pull Request #39653 · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/pull/39653
