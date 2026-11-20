# Public Muse Spark Kernels and Deployable Throughput Gains

## Executive Summary

- **The Headline Results Are Real, But Not Node-Level Multipliers.** Captured official problem pages report best speedups of **[board scores removed]** over the competition's SGLang baselines. These are single-H200 kernel-track measurements. In particular, the decoder-layer test replaces communication with identity operations; it does not measure an eight-GPU serving system. [executive_summary[0]] [2] [executive_summary[0]] [2] [executive_summary[1]] [10] [executive_summary[1]] [10] [executive_summary[2]] [8] [executive_summary[3]] [4]
- **Your Existing Implementation Already Captures Much Of The Public Breakthrough.** Persistent MoE execution, weight prefetch, fused attention, and reduced launch counts account for much of the public entries' advantage. The most relevant remaining measured changes are generally **small component-level improvements**, such as KPERM3's approximately 1.25% MoE-board gain and a PDL change's approximately 0.9% layer gain. Neither implies a comparable end-to-end serving gain. [executive_summary[4]] [29] [executive_summary[4]] [29] [executive_summary[5]] [21]
- **Register-Sourced Expert Weights Are The Clearest Distinct Kernel Mechanism.** Several public implementations decode NVFP4 weights directly into the tensor-core register-A operand while keeping activations in shared memory. This is materially different from your shared-dequantized-weight WGMMA path. However, the public evidence does not isolate its gain over an otherwise identical implementation of your design. [executive_summary[6]] [20] [executive_summary[7]] [25]
- **The Strongest Communication Lead Is Zero-SM CE Collectives.** NCCL documents Copy Engine-based, zero-CTA communication that can address your objection that communication overlap steals SMs. It is not a general replacement for all-reduce/reduce-scatter, and no matching public eight-H200 Muse measurement was located. PyTorch 2.14 exposure of the required configuration also remains unverified. [executive_summary[8]] [36] [executive_summary[8]] [36] [executive_summary[8]] [36] [executive_summary[9]] [35]
- **BF16 Attention Is A Major Transfer Barrier.** The challenge attention kernels use a paged FP8 cache, and some also reduce query precision. Your BF16 KV requirement rules out copying those arithmetic paths. Only their grouping, split planning, address-generation, and synchronization techniques are candidates for adaptation to your already-fused attention. [executive_summary[2]] [8] [executive_summary[10]] [24]
- **Lossless Weight Compression Has Two Important Traps.** Exact weight reconstruction does not by itself establish identical GEMM arithmetic, especially when escaped values are handled through output corrections. Also, keeping both the original BF16 weights and a compressed copy can exceed your memory allowance: compressed copies of all 62 poolers alone would add about **2.91 GiB**, before escape tables. [executive_summary[11]] [32] [executive_summary[11]] [32]
- **More Fusion And Deeper Pipelines Are Not Reliable Wins.** Public negative results include slower whole-layer megakernels, slower fused MoE phases, deeper rings with no benefit, and dense kernels that reach high tensor utilization yet lose on intermediate-memory traffic. These results support your existing exclusions rather than overturning them. [executive_summary[5]] [21] [executive_summary[5]] [21] [executive_summary[12]] [28] [executive_summary[13]] [31]
- **No Matching Public Serving Multiplier Was Verified.** The prominent 517-to-1,109 tokens/s result is on **eight GB300s**, batch one, with a DFlash2 token tree and different kernels. It is useful architectural evidence, not an applicable H200 throughput prediction. [executive_summary[14]] [53] [executive_summary[15]] [19]

### Evidence Labels

**M** = source-reported measurement, not independently rerun here. **S** = source-stated implementation, rule, or requirement. **I** = inference, engineering estimate, or explicitly conditional calculation for your configuration.

All memory and patch-size estimates below are **I**, unless marked otherwise. A zero-memory estimate assumes that a new layout **replaces** the existing resident representation. Retaining another full expert-weight copy is not a zero-memory optimization.

## 1. Ranked Candidates For Your Current System

### How The Serving-Gain Estimates Were Calculated

Your supplied prefill breakdown gives a central additive model of:

`P = 3.6 + 1.1 + 1.35 + 0.6 + 1.75 + 0.9 = 9.30 ms`

The range from your communication and unexplained-time ranges is approximately **8.85-9.75 ms**. Because some categories may overlap, this is a conditional accounting model, not a reconstructed GPU timeline.

For concurrency 32, using your wall-time shares:

`S32 = 1 / [1 - 0.74*(saved_prefill_ms/9.30) - 0.22*(saved_verify_ms/12)]`

For a decode-only change at lower loads, using your 40-55% decode share:

`Slow = 1 / [1 - f*(saved_verify_ms/12)], where f = 0.40...0.55`

These formulas estimate total-throughput multipliers only if the component saving survives integration without changing acceptance, scheduling, or another bottleneck. Public judge scores are not substituted for component speedups in these formulas.

| Rank | Implementable mechanism and attacked component | Public evidence and transfer conditions | Conditional gain in your setup | Losslessness, extra memory, and patch size |
|---|---|---|---|---|
| **1** | **Register-A NVFP4 decode inside your existing persistent MoE**, plus cost-aware intra-GPU work partitioning. Replace shared-memory decoded weights with register operands; keep activations in shared memory. | **S:** Public CUDA and Gluon implementations use this orientation. KPERM and job-cost work address its instruction and scheduling costs. There is no clean measured RS-versus-your-SS comparison. [1_ranked_candidates_for_your_current_system[0]] [20] [1_ranked_candidates_for_your_current_system[1]] [25] [1_ranked_candidates_for_your_current_system[2]] [21] | **I:** If the slow-GPU expert phase falls from 3.6 to 2.9 ms, `dP=0.7`, giving **1.059x S32**. Reaching 2.4 ms would give **1.106x**, a ceiling scenario, not a forecast. The 3.6-versus-2.9 gap is not automatically recoverable: local scheduling does not remove inter-GPU routing skew. | Exact NVFP4 values are compatible with your constraint; preserve all BF16 rounding boundaries. Approximately **8-15 KB** for an isolated modification to an existing kernel, not a whole-file port. Little retained extra memory if layouts are replaced; register pressure may make it lose. |
| **2** | **Zero-SM CE all-gather/all-to-all with dependency-safe tiled consumption**, primarily prefill communication. | **S:** NCCL supports zero-CTA CE paths under registration/configuration requirements. No matching Muse/H200 speedup was verified. A row-tiled all-gather can expose ready rows to a consumer while later rows transfer, but only where the computation permits independent consumption. [1_ranked_candidates_for_your_current_system[3]] [36] [1_ranked_candidates_for_your_current_system[3]] [36] | **I:** If half of 1.75 ms communication is eligible and half of that becomes hidden, `dP=0.4375`, giving **1.036x S32**. No gain should be credited to ineligible all-reduces/reduce-scatters. | No numerical change. Potentially **0** extra retained memory with reusable registered buffers; approximately **256-512 MiB** if two extra 128-256 MiB buffers are needed. Roughly **5-15 KB**, but the PyTorch/JIT interface is unverified. CE contention with your expert lending and HBM/power limits can erase the gain. |
| **3** | **KPERM3-style lossless K reordering**, composed with your existing expert layout. Attacks scale extraction and operand-preparation instructions. | **M:** MoE board approximately **+1.25%**; d32 **+2.6%**, v16 **+3.9%**, v32 **+3.1%**. An associated loop count fell from 20.12 to 18.44 instructions per weight word. [1_ranked_candidates_for_your_current_system[4]] [29] [1_ranked_candidates_for_your_current_system[5]] [31] | **I:** If MoE is half of verify time and its local speedup is 1.026-1.039, **S32 = 1.0028-1.0041x**. There is no demonstrated transfer to your 2,048-row local prefill GEMMs. | Same codes and scales; reorder activation K consistently. Approximately **2-6 KB**. Zero retained extra memory only if this replaces/composes with the canonical layout; reject a second full expert-weight copy. |
| **4** | **Fuse remaining local glue and preserve the FP32 router path**, rather than adopting another whole-layer kernel. | **M:** An early public report reduced post-expert normalization/scaling/masking from **25 to 3 us** at small M. Other entries fused the exact small-M FP32 router into the pooler. These may already be present in v0.5.23 or your custom path. [1_ranked_candidates_for_your_current_system[6]] [52] [1_ranked_candidates_for_your_current_system[6]] [52] [1_ranked_candidates_for_your_current_system[4]] [29] | **I:** Finding **5 us per layer** saves `62*5 us = 0.31 ms`, giving **1.0057x S32**, or **1.0104-1.0144x** at low loads. The old 22-us normalization saving across 60 layers would give 1.0248x S32, but is only an upper diagnostic scenario if that old path still exists. | Exact if reference rounding and FP32 router activation are retained. Approximately **3-8 KB**, small workspace. Gain is zero if already fused. |
| **5** | **Move the PDL trigger to the last independent weight issue**, prefetch constant weights before the dependency wait, and wait before dependent activation loads. | **M:** Approximately **+0.9% layer** in one public entry. PDL was disabled at T=256 because it lost about 1%. [1_ranked_candidates_for_your_current_system[2]] [21] [1_ranked_candidates_for_your_current_system[7]] [33] | **I:** Optimistically carrying a 1.009x benefit to the entire 12-ms verify path saves **0.107 ms**: **1.0020x S32**, or **1.0036-1.0049x** at low loads. Applying it only to eligible kernels yields less. | No precision change. Approximately **1-3 KB**, essentially no retained memory. Compiler-hoisted loads and stale dependency reads are material correctness risks. |
| **6** | **Lossless six-bit encoding of NVFP4 block-scale metadata**, with an exact byte lookup and fallback for unsuitable tensors. | **M:** Approximately **+2% MoE at M=32-256**; source tensors had only 33 distinct E4M3 scale bytes. This alphabet size is not established for your actual weights. [1_ranked_candidates_for_your_current_system[2]] [21] | **I:** With MoE half of verify, a 1.02x MoE speedup gives **1.0022x S32**. No large-M prefill speedup is established. | This is metadata recoding, not lower-precision scaling. If applicable to all 60 NVFP4 layers and replacing eight-bit scales, estimated saving is **1.406 GiB/GPU**. Approximately **2-5 KB**. Verify each tensor's alphabet; otherwise use the original bytes. |
| **7** | **Selective small-M BF16 12-bit weight encoding**, initially limited to matrices that fit the memory and arithmetic constraints. | **M:** A public M=8 pooler path was **21.20 -> 13.55 us**, but that comparison includes more than the codec. Large-M compression frequently lost. [1_ranked_candidates_for_your_current_system[8]] [48] [1_ranked_candidates_for_your_current_system[5]] [31] | **I:** Borrowing the entire 7.65-us difference for **16 selected layers** saves **0.1224 ms**, giving **1.00225x S32**, or **1.0041-1.0056x** at low loads. This is an optimistic scenario, not an isolated codec result. | Exact stored values, but the escaped-value arithmetic needs special scrutiny. Retaining BF16 plus compressed copies for 16 poolers adds **0.75 GiB**, plus escape tables. Approximately **10-20 KB**: already above your comfortable patch size. All 62 poolers would add 2.906 GiB and fail the allowance. |
| **8** | **Refine grouping, split planning, and lookahead in your existing BF16 attention kernel.** Do not re-propose attention fusion or adopt FP8 arithmetic. | **S/M:** Public kernels process two KV heads with their 16 associated query heads per CTA and tune split counts per shape. Most headline speedups also include fusion and FP8 paths that you cannot borrow. [1_ranked_candidates_for_your_current_system[9]] [24] [1_ranked_candidates_for_your_current_system[9]] [24] | **I:** An illustrative saving of **1 us on each of 46 sliding layers plus 5 us on each of 16 full layers** is 0.126 ms: **1.0023x S32**, or **1.0042-1.0058x** at low loads. No source establishes those deltas for your BF16 kernel. | Preserve BF16 Q/K/V, reference exp/softmax behavior, and an exact supported merge. Approximately **2-8 KB** plus split workspace. Fixed-reference FP8 merges should not be assumed safe for your path. |

**Interpretation:** ranks 1 and 2 have the largest conditional relevance because your concurrency-32 workload is prefill-dominated. Ranks 3-6 have narrower, better-defined mechanisms, but their expected whole-service leverage is much smaller. None justifies importing a several-hundred-kilobyte submission wholesale.

## 2. What The Competition Actually Measured

### Official Scope And Rules

The kernel track ran **October 22-November 4, 2026**. The serving track was moved to **November 12-19**. Kernel submissions ran on one H200 SXM; serving submissions used a full eight-H200 node. The captured kernel image was `lmsysorg/sglang:dev-muse-spark-open`, whereas the serving track explicitly moved to **SGLang v0.5.23**, commit `297e54fd`. [2_what_the_competition_actually_measured[0]] [11] [2_what_the_competition_actually_measured[0]] [11] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7]

The distinction matters for correctness too:

- Kernel-track rules permitted fast approximate math accurate to BF16 precision.
- Serving patches had to be lossless, with no lower precision, approximations, or skipped work beyond stock SGLang.
- Serving changes were limited to source/JSON under `python/sglang`, excluded `model_loader`, and could not include binary changes. The rules allowed launch-flag changes, subject to fixed flags, and imposed **+2 GB/GPU** and **TTFT no worse than 2x at each load**. [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7] [2_what_the_competition_actually_measured[1]] [7]

Your refusal to use lower precision or approximate math is therefore stricter than what many kernel-track entries were permitted to do, and consistent with the serving-track restriction.

| Official problem | Captured SGLang aggregate | Captured best aggregate | Speedup | Important limitation |
|---|---:|---:|---:|---|
| `muse_moe_w4a16` | 13.45 ms | [removed] | [removed] | One rank's local experts; M=1/16/32 decode and 8/128/256 verify. |
| `muse_decode_layer` | 22.62 ms | [removed] | [removed] | Communication is identity; approximately 80K context; FP8 KV. |
| `muse_attention_decode` | 3.77 ms | [removed] | [removed] | Paged FP8 cache, GQA8, 2,048-token sliding window or full context. |
| `muse_bf16_proj` | 4.83 ms | [removed] | [removed] | Shape-dependent BF16 projections and FP32 router; small-M unpooler is only this GPU's 1,024-wide slice. |

Sources: [2_what_the_competition_actually_measured[2]] [2] [2_what_the_competition_actually_measured[2]] [2] [2_what_the_competition_actually_measured[2]] [2] [2_what_the_competition_actually_measured[3]] [10] [2_what_the_competition_actually_measured[3]] [10] [2_what_the_competition_actually_measured[3]] [10] [2_what_the_competition_actually_measured[3]] [10] [2_what_the_competition_actually_measured[4]] [8] [2_what_the_competition_actually_measured[4]] [8] [2_what_the_competition_actually_measured[5]] [4] [2_what_the_competition_actually_measured[5]] [4] [2_what_the_competition_actually_measured[5]] [4]

These aggregate times must **not** be added together or compared directly with your 12-ms full-model verify time. The scores combine the judge's workloads and weights; they are not four independent measurements of a full 62-layer node step.

The organizer update says kernel review is finished and the overall leaderboard displays the final top 100. Historical repository ranks and blog screenshots below remain historical; they are not silently promoted to final standings. [2_what_the_competition_actually_measured[6]] [3]

### Public Implementations And Exact Code Locations

All multipliers in this table are **M**, relative to the respective source's SGLang judge baseline. They are not incremental gains over your implementation.

| Public artifact | Decode / MoE / Attention / Projections / Prefill | Code location and provenance |
|---|---|---|
| vjeux/okc-2026 | No README score used here. | Five self-contained root files: `<problem>.py`, compiled through `torch.utils.cpp_extension.load_inline`. A major public starting point. [2_what_the_competition_actually_measured[7]] [5] [2_what_the_competition_actually_measured[7]] [5] |
| keell0renz/muse-open-kernel-challenge | [scores removed] | `kernels/<problem>.py`; October 31 snapshot. CUDA 12.8+, PyTorch 2.11, H100/H200. These best board rows are not all the scores of the exact checked-in files. [2_what_the_competition_actually_measured[8]] [18] [2_what_the_competition_actually_measured[8]] [18] [2_what_the_competition_actually_measured[8]] [18] [2_what_the_competition_actually_measured[8]] [18] [2_what_the_competition_actually_measured[8]] [18] [2_what_the_competition_actually_measured[8]] [18] [2_what_the_competition_actually_measured[8]] [18] |
| alygg77/okc-muse-spark-kernels | [scores removed] | `kernels/<problem>.py`, `RESULTS.md`, `docs/H200_MEASURED_FACTS.md`, `docs/NEGATIVE_RESULTS.md`. Builds on vjeux. [2_what_the_competition_actually_measured[9]] [29] [2_what_the_competition_actually_measured[9]] [29] |
| operatorstack/open-kernel-challenge-solutions, team bigboateng | [scores removed] | `<problem>/submission.py`, `RESULT.json`, hashes. Triton/Gluon with inline PTX, not a CUDA C++/CUTLASS implementation. [2_what_the_competition_actually_measured[10]] [15] [2_what_the_competition_actually_measured[10]] [15] [2_what_the_competition_actually_measured[10]] [15] [2_what_the_competition_actually_measured[10]] [15] |
| erkin98/muse-open-kernel-challenge | [scores removed] | `kernels/<problem>/submission.py`. Explicitly credits vjeux; reports only about 0.6% additional attention and 1.4% additional MoE gain from its changes. [2_what_the_competition_actually_measured[11]] [6] [2_what_the_competition_actually_measured[11]] [6] [2_what_the_competition_actually_measured[11]] [6] [2_what_the_competition_actually_measured[11]] [6] [2_what_the_competition_actually_measured[11]] [6] [2_what_the_competition_actually_measured[11]] [6] |
| trxphxle/okc-2026-muse-kernels | [scores removed] | `kernels/`; approximately 14 PDL-chained kernels; builds on vjeux and alygg77. [2_what_the_competition_actually_measured[12]] [28] [2_what_the_competition_actually_measured[12]] [28] [2_what_the_competition_actually_measured[12]] [28] [2_what_the_competition_actually_measured[12]] [28] [2_what_the_competition_actually_measured[12]] [28] [2_what_the_competition_actually_measured[12]] [28] [2_what_the_competition_actually_measured[12]] [28] |
| ruwwww/open-kernel-challenge | [scores removed] | Per-problem `submission.py` and associated task/profile material; cold-L2 CUDA-graph evaluation. [2_what_the_competition_actually_measured[13]] [30] [2_what_the_competition_actually_measured[13]] [30] [2_what_the_competition_actually_measured[13]] [30] [2_what_the_competition_actually_measured[13]] [30] [2_what_the_competition_actually_measured[13]] [30] [2_what_the_competition_actually_measured[13]] [30] |
| gonzalezerik/muse-open-kernel-log | [scores removed] | `kernels/`, `docs/experts.md`, `docs/dead-ends.md`, `docs/methods.md`. Starts from keell0renz; unchanged base scored [removed], with only a few tenths of a percent median gain from subsequent work. [2_what_the_competition_actually_measured[14]] [16] [2_what_the_competition_actually_measured[14]] [16] [2_what_the_competition_actually_measured[14]] [16] [2_what_the_competition_actually_measured[14]] [16] |
| lee101/openkernels | [scores removed] | Off-board `okc check` scores, not submitted leaderboard results; `muse_*/submission_vN.py`. [2_what_the_competition_actually_measured[15]] [41] [2_what_the_competition_actually_measured[15]] [41] [2_what_the_competition_actually_measured[15]] [41] [2_what_the_competition_actually_measured[15]] [41] [2_what_the_competition_actually_measured[15]] [41] [2_what_the_competition_actually_measured[15]] [41] |
| Srijan Bhushan's report | [scores removed] | Agent-directed engineering report with attribution and negative results. [2_what_the_competition_actually_measured[16]] [26] |
| Nikolas Sapalidis's report | [scores removed] | October 27 snapshot; public bases plus local changes. The higher tick marks in its chart are leaders, not the author's scores. [2_what_the_competition_actually_measured[17]] [27] [2_what_the_competition_actually_measured[17]] [27] [2_what_the_competition_actually_measured[17]] [27] [2_what_the_competition_actually_measured[17]] [27] [2_what_the_competition_actually_measured[17]] [27] [2_what_the_competition_actually_measured[17]] [27] |

The important two-hop lineage is:

`keell0renz -> alygg77 -> vjeux`

and, separately:

`gonzalezerik -> keell0renz`, `erkin98 -> vjeux`, `trxphxle -> alygg77 + vjeux`.

Credits also identify contributions from Matsvei/`matvey` on `agents.kernarc.com`, ZhimaoL, and other public authors. Those attributions are evidence of provenance, not independent performance measurements for every borrowed fragment. [2_what_the_competition_actually_measured[18]] [33] [2_what_the_competition_actually_measured[18]] [33] [2_what_the_competition_actually_measured[8]] [18]

## 3. Implementable Mechanisms In The Public Code

### 3.1 MoE: Operand Orientation, Decode Instructions, And Job Geometry

The most relevant files are:

- operatorstack MoE submission
- keell0renz MoE kernel
- alygg77 measured facts

**Register-A weights.** The Gluon implementation loads weight words directly into the MMA A-fragment register layout. The CUDA implementation has an RS-WGMMA path: decoded weight values are register A, and activations are shared-memory B. Its WGMMA variants use narrow token dimensions, including N=8/16/24, instead of forcing every expert through one large tile. [3_implementable_mechanisms_in_the_public_code[0]] [20] [3_implementable_mechanisms_in_the_public_code[1]] [25]

**Pre-permuted bit layout.** Offline preparation permutes bits within packed E2M1 words so simple rotate/mask operations place pairs of codes into BF16 bit positions. One source preparation expression is:

```python
out |= ((words >> (4 * c + bit)) & 1) << _src_bit(j, tgt + 16 * h)
```

This is a reversible encoding transformation, not quantization. The source then combines the reconstructed values with the E4M3 scale and compensating powers of two. The value of the trick is fewer runtime instructions and fewer layout shuffles, not fewer original four-bit codes. [3_implementable_mechanisms_in_the_public_code[0]] [20] [3_implementable_mechanisms_in_the_public_code[0]] [20]

**KPERM3.** Permuting K within a 256-K stage lets lanes reuse scale information across multiple MMA steps. The measured loop fell from **20.12 to 18.44 instructions per weight word**. An earlier version incurred a 32-byte spill, demonstrating that instruction-count improvements can be defeated by register allocation. [3_implementable_mechanisms_in_the_public_code[2]] [31] [3_implementable_mechanisms_in_the_public_code[2]] [31]

**Mixed job sizes and cost partitioning.** Public implementations distinguish small expert token lists from larger jobs, sort heavier jobs first, and distribute work by estimated cost rather than merely by job count. The Gluon implementation uses 8/16/32-row W13 items where appropriate. One CUDA implementation reports that a **12.5% job-cost error costs 7-9% performance**. This concerns scheduling within a rank; it is not another proposal to statically rebalance experts across GPUs. [3_implementable_mechanisms_in_the_public_code[0]] [20] [3_implementable_mechanisms_in_the_public_code[1]] [25] [3_implementable_mechanisms_in_the_public_code[1]] [25] [3_implementable_mechanisms_in_the_public_code[3]] [21]

**Preserve the numerical boundaries.** The Gluon source explicitly rounds the first projection to BF16 before SiLU, rounds SiLU and its product to BF16, and rounds W2 outputs to BF16. Removing these boundaries is not a permissible optimization for your setup. [3_implementable_mechanisms_in_the_public_code[0]] [20]

**Do not import the host wrapper blindly.** The keell0renz wrapper caps chunks at `CHUNK_TOKENS = 384`. Applied to 2,048 local prefill rows, that becomes six chunks; a 16,384-row caller becomes 43. That wrapper is appropriate to its intended problem bounds, not automatically to your prefill path. [3_implementable_mechanisms_in_the_public_code[1]] [25] [3_implementable_mechanisms_in_the_public_code[1]] [25]

### 3.2 Projections: Twelve-Bit Encoding And Its Limits

Exact file: keell0renz projection kernel.

The format stores the low BF16 byte, plus four bits covering the sign and an eight-exponent window chosen per matrix. Rare out-of-window weights go into escape metadata. The preparation includes an exact reconstruction check:

```python
code = ((hi >> 7) << 3) | o
if not bool(((wdec + delta) == wtrue).all()):
    return None
```

Packing is rejected if escapes exceed approximately **1/200** of weights. Small-M kernels reconstruct values in registers; swap-operand skinny paths avoid a cross-CTA reduction. [3_implementable_mechanisms_in_the_public_code[4]] [32] [3_implementable_mechanisms_in_the_public_code[4]] [32] [3_implementable_mechanisms_in_the_public_code[4]] [32] [3_implementable_mechanisms_in_the_public_code[4]] [32] [3_implementable_mechanisms_in_the_public_code[4]] [32]

Two constraints prevent a direct recommendation:

1. **Arithmetic:** the source describes correcting escaped values using `x[:, k] * (w - w_decoded)`. Exact weight recovery is established, but a separate product correction can change the multiplication/accumulation path. For your stricter requirement, reconstruct the exact escaped operand before MMA, or establish that the adopted path satisfies the stock arithmetic contract. The speed of that modified design is unmeasured. [3_implementable_mechanisms_in_the_public_code[4]] [32]
2. **Memory:** a 4,096-by-8,192 pooler has 33,554,432 weights. Its 12-bit copy occupies 48 MiB. Keeping originals for prefill means **16 copies add 0.75 GiB; 62 add 2.90625 GiB**, excluding escapes and workspaces. A compressed copy is not a memory saving if the original remains resident.

The same source uses per-shape dispatch and pinned cuBLASLt plans. Those are usable without rebuilding a precompiled wheel if the existing API is available, but the reported large-M tuning headroom is small. [3_implementable_mechanisms_in_the_public_code[4]] [32] [3_implementable_mechanisms_in_the_public_code[4]] [32] [3_implementable_mechanisms_in_the_public_code[2]] [31]

### 3.3 Decoder Layer: PDL As A Small Scheduling Patch

Exact file: keell0renz decoder layer.

The useful pattern is to issue independent constant-weight traffic early, then wait immediately before reading producer-dependent activations:

```cpp
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
```

Its dispatch explicitly limits the PDL path:

```python
def _pdl(T):
    return PDL and T <= PDL_MAX_T
```

The source uses `PDL_MAX_T = 128`; T=256 was about 1% worse. The gain from moving the trigger after the last weight issue was approximately 0.9% for the layer. [3_implementable_mechanisms_in_the_public_code[5]] [33] [3_implementable_mechanisms_in_the_public_code[5]] [33] [3_implementable_mechanisms_in_the_public_code[5]] [33] [3_implementable_mechanisms_in_the_public_code[3]] [21]

This is compatible with your rejection of a whole-layer megakernel. It does not require a new precision format or another resident weight copy. However, source reports show the compiler hoisting loads above the wait; an apparently correct source-level dependency is insufficient without inspecting generated SASS. [3_implementable_mechanisms_in_the_public_code[6]] [42] [3_implementable_mechanisms_in_the_public_code[6]] [42]

### 3.4 Attention: Borrow Scheduling, Not Its FP8 Numerical Path

Exact file: keell0renz attention kernel.

Its unit of work is a request, a pair of KV heads, and a KV split. A pair covers 16 query heads under GQA8. It builds the block's new K/V, processes a paged cache with lookahead, and merges split results. Its split helper is deliberately simple:

```python
return max(1, min(tiles, quota))
```

Measured shape overrides choose the quota and other launch fields. [3_implementable_mechanisms_in_the_public_code[7]] [24] [3_implementable_mechanisms_in_the_public_code[7]] [24] [3_implementable_mechanisms_in_the_public_code[7]] [24] [3_implementable_mechanisms_in_the_public_code[7]] [24]

The direct port is ineligible: the implementation includes FP8 QK arithmetic, FP8 cache storage, and specialized merge assumptions. A suitable adaptation would retain your BF16 values and approved softmax path while testing only grouping, prefetch distance, page-index reuse, and split allocation.

For perspective, at 74,160 context tokens, your per-rank BF16 KV read is approximately **37.97 MB per full-attention layer per request**, versus **1 MiB** for a 2,048-token sliding layer. Across 16 full and 46 sliding layers, full attention represents approximately **92.6% of one-pass KV bytes**. That is a byte model, not a claim that 92.6% of attention latency lies there; batch-one latency and repeated reads can change the balance.

### 3.5 Communication: A Concrete No-Environment-Variable Route

NCCL documents this communicator configuration:

```cpp
ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
CHECK(ncclCommInitRankConfig(&comm, nranks, id, &config));
```

It also documents symmetric window registration and suitable allocation requirements. The current documentation places zero-CTA NVLink support at NCCL 2.28 and network support at 2.30.6; the relevant NVLink collective support includes all-gather/all-to-all/scatter/gather, not a universal zero-SM all-reduce/reduce-scatter path. [3_implementable_mechanisms_in_the_public_code[8]] [36] [3_implementable_mechanisms_in_the_public_code[8]] [36] [3_implementable_mechanisms_in_the_public_code[8]] [36]

This avoids relying on an environment variable. In your deployment, a small JIT C++ bridge or an exposed ProcessGroup configuration could potentially use the installed NCCL library without rebuilding wheels. **That exact PyTorch 2.14 binding was not verified**, so this remains a feasibility-gated candidate, not a ready-to-run Python flag. PyTorch's public source documents NCCL configuration and experimental symmetric-memory facilities, but that does not prove the precise field is exposed in your wheel. [3_implementable_mechanisms_in_the_public_code[9]] [39] [3_implementable_mechanisms_in_the_public_code[9]] [39]

The concrete overlap opportunity is an eligible, row-tiled collective with correctly ordered completion events and GEMMs consuming only completed rows. There is no benefit from merely launching a dependent full GEMM earlier. CE traffic still consumes NVLink, HBM, and power, and can interfere with your existing CE expert lending.

## 4. Raw Measurements And Conditions

### 4.1 Per-Shape Decoder And Attention Measurements

The following are **M**, copied from alygg77's `RESULTS.md`: H200, challenge environment, CUDA graphs/cold-L2 protocol, approximately 80K context, page size one, FP8 KV, TP8-shaped rank-local computation. Communication is not a measured eight-GPU operation. Entries are **SGLang / submission, us**. The attention file was vjeux's public file submitted unchanged apart from attribution. [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48]

| Load | Layer | Decoder layer, us | Attention, us |
|---|---|---:|---:|
| Decode B=1 | Sliding | 173.09 / [removed] | 20.75 / [removed] |
| Decode B=1 | Full | 181.94 / [removed] | 31.65 / [removed] |
| Decode B=16 | Sliding | 266.50 / [removed] | 27.15 / [removed] |
| Decode B=16 | Full | 432.26 / [removed] | 202.02 / [removed] |
| Decode B=32 | Sliding | 261.04 / [removed] | 31.81 / [removed] |
| Decode B=32 | Full | 616.21 / [removed] | 387.33 / [removed] |
| Verify B=1, L=8 | Sliding | 268.99 / [removed] | 23.23 / [removed] |
| Verify B=1, L=8 | Full | 281.22 / [removed] | 36.58 / [removed] |
| Verify B=16, L=8 | Sliding | 527.47 / [removed] | 29.90 / [removed] |
| Verify B=16, L=8 | Full | 693.57 / [removed] | 206.98 / [removed] |
| Verify B=32, L=8 | Sliding | 704.72 / [removed] | 29.90 / [removed] is not used here; the reported pair is **31.81 / [removed] for decode**, and **34.94 / [removed] for this verify shape**. |
| Verify B=32, L=8 | Full | 1040.11 / [removed] | 392.46 / [removed] |

The verify-B32 sliding attention entry is **34.94 / [removed] us**; it is distinct from both B16 verify and B32 decode. Sources for the full table: [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48]

### 4.2 Per-Shape MoE Measurements

Same source and protocol. The second pair is a separate local diagnostic from gonzalezerik comparing its production MoE against an empty-ring skeleton; it is not an identical implementation or an attainable lower bound. [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[1]] [54]

| Tokens M | SGLang / submission, us | Separate production / empty-ring diagnostic, us |
|---:|---:|---:|
| 1 | 77.90 / [removed] | [times removed; empty-ring / production = 1.32] |
| 8 | 142.38 / [removed] | [times removed; empty-ring / production = 1.41] |
| 16 | 188.88 / [removed] | [times removed; empty-ring / production = 1.04] |
| 32 | 206.99 / [removed] | [times removed; empty-ring / production = 1.28] |
| 128 | 468.96 / [removed] | [times removed; empty-ring / production = 0.96] |
| 256 | 615.50 / [removed] | [times removed; empty-ring / production = 0.89] |

The diagnostic source reports phase A at **3.75 TB/s**, versus a **4.44-TB/s** wall, and phase B at **2.4 TB/s**. Its approximately 153-us byte-ceiling scenario at M=256 assumes sustaining 4.45 TB/s; it is not a measured replacement kernel. [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[1]] [54] [4_raw_measurements_and_conditions[1]] [54] [4_raw_measurements_and_conditions[1]] [54] [4_raw_measurements_and_conditions[1]] [54] [4_raw_measurements_and_conditions[1]] [54] [4_raw_measurements_and_conditions[1]] [54] [4_raw_measurements_and_conditions[1]] [54]

### 4.3 Per-Shape Projection Measurements

Same `RESULTS.md`; all entries are **SGLang / submission, us**. The small-M unpooler shape differs from the large-M shape, so differences across M are not a pure batch-size experiment. [4_raw_measurements_and_conditions[2]] [4]

| M | QKV gate | O | Pooler | Unpooler | FP32 router |
|---:|---:|---:|---:|---:|---:|
| 1 | 13.82 / [removed] | 7.04 / [removed] | 21.25 / [removed] | 7.01 / [removed] | 10.50 / [removed] |
| 8 | 14.18 / [removed] | 6.94 / [removed] | 21.20 / [removed] | 6.96 / [removed] | 26.54 / [removed] |
| 16 | 13.82 / [removed] | 6.72 / [removed] | 20.94 / [removed] | 18.56 / [removed] | 14.82 / [removed] |
| 32 | 14.24 / [removed] | 6.72 / [removed] is not used here; the reported O pair is **7.07 / [removed]**. | 21.82 / [removed] | 18.62 / [removed] | 15.14 / [removed] |
| 128 | 16.86 / [removed] | 7.36 / [removed] | 25.65 / [removed] | 20.00 / [removed] | 16.16 / [removed] |
| 256 | 20.02 / [removed] | 9.50 / [removed] | 31.58 / [removed] | 24.26 / [removed] | 17.76 / [removed] |

Sources: [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48] [4_raw_measurements_and_conditions[0]] [48]

### 4.4 Additional Aggregate And Incremental Measurements

| Source and conditions | Raw reported result | Meaning for this assessment |
|---|---|---|
| operatorstack, H200 judge | [judge aggregate results removed] | Full submission comparisons, not isolated register-decode gains. [4_raw_measurements_and_conditions[3]] [15] [4_raw_measurements_and_conditions[3]] [15] [4_raw_measurements_and_conditions[3]] [15] [4_raw_measurements_and_conditions[3]] [15] |
| ruwwww, H200 judge | [judge aggregate results removed] | Different aggregate workload from your serving trace. [4_raw_measurements_and_conditions[4]] [30] [4_raw_measurements_and_conditions[4]] [30] [4_raw_measurements_and_conditions[4]] [30] [4_raw_measurements_and_conditions[4]] [30] [4_raw_measurements_and_conditions[4]] [30] |
| keell0renz, exact checked-in files | [scores removed] | Better artifact-level evidence than taking each best historical board row. [4_raw_measurements_and_conditions[5]] [18] |
| Sapalidis, H200 full-context verify | B16 **154.5 -> 131.6 us**; B32 **306.9 -> 242.9 us**. | Attention-path changes, not a measured BF16-KV port to your kernel. [4_raw_measurements_and_conditions[6]] [27] |
| Sapalidis, H200 sliding decode | **8.96 -> 7.74 us** after load ordering and head/tile changes. | A scheduling mechanism worth separating from precision changes. [4_raw_measurements_and_conditions[6]] [27] |
| Sapalidis, MoE | Down-projection split-K **+2.6% board**; tile-by-tile A-to-B handoff **+1.6% board**, with reported bit-identical replay testing. | Small local changes; whole-layer transfer is not automatic. [4_raw_measurements_and_conditions[6]] [27] |
| Anup Sharma, H200 SXM, October 24 | D1 **77.2 -> 52.8 us**; V1 **143 -> 111.9 us**; D16 **189.3 -> 155.8 us**; aggregate **[removed]**. | Early baseline had unfused small-M work; may already be fixed in your stack. [4_raw_measurements_and_conditions[7]] [52] [4_raw_measurements_and_conditions[7]] [52] |
| Zaur Samadov, H200 judge | Eight-op FP4 unpack: **[aggregate times and score removed; about 4.6% faster]**. | Concrete instruction-count improvement. [4_raw_measurements_and_conditions[8]] [14] |
| Same report, SASS comparison | Own loop **402 instructions** versus public **295**; subsequent phases reached **296** and **342 -> 311**. Decode score **[removed]**, MoE **[removed]**. | Compiler choices and synchronization matter alongside algorithm design. [4_raw_measurements_and_conditions[8]] [14] [4_raw_measurements_and_conditions[8]] [14] [4_raw_measurements_and_conditions[8]] [14] |
| Aditya, H200 projections | **[score removed]**; 12-bit small-M path, different large-M paths and per-shape tuning. | Corroborates the small/large-M split, not a codec-only speedup. [4_raw_measurements_and_conditions[9]] [51] [4_raw_measurements_and_conditions[9]] [51] [4_raw_measurements_and_conditions[9]] [51] [4_raw_measurements_and_conditions[9]] [51] |

### 4.5 Hardware Ceilings And Measurement Noise

| Experiment | Reported measurement | Applicability |
|---|---|---|
| H200, 2-GiB read-only stream | TMA ring **4.60 TB/s**; plain 128-bit loads **4.55 TB/s** with sufficient threads/in-flight loads. | Large steady streams, not small decode reads. [4_raw_measurements_and_conditions[10]] [31] [4_raw_measurements_and_conditions[10]] [31] |
| H200 transfer-size sweep, NCU / event bandwidth | 512 MiB **4.52 / 4.40 TB/s**; 256 MiB **4.33 / 4.17**; 128 MiB **4.19 / 3.88**. | Supports size-matched rather than specification-peak byte floors. [4_raw_measurements_and_conditions[10]] [31] |
| H200 ring startup | First 36-KB unit approximately **4 us**; a 55-MB read averages approximately **3.5 TB/s**; steady unit interval approximately **1.09 us**. | Startup and tail costs matter at decode sizes. [4_raw_measurements_and_conditions[11]] [21] [4_raw_measurements_and_conditions[11]] [21] [4_raw_measurements_and_conditions[11]] [21] |
| H200 L2/DSM writes and reads | Per-SM L2 writes approximately **40-50 GB/s**; a 128-KB FP32 partial store **2.6-4.1 us**; DSM reads approximately **30 GB/s/SM**. | Explains some losing split-K/cluster designs. [4_raw_measurements_and_conditions[10]] [31] [4_raw_measurements_and_conditions[10]] [31] |
| Cross-SM flags under HBM load | 132-CTA hop **1.4 us idle -> 6.3 us** during a 4.3-TB/s background stream. | A substantial obstacle to whole-layer persistent synchronization. [4_raw_measurements_and_conditions[11]] [21] |
| Small-M layer chain | Less than **1.1 us idle gaps**; deleting one glue launch saves only **1.2-2.0 us**. | Launch count is not equivalent to exposed latency. [4_raw_measurements_and_conditions[12]] [28] |
| Prefill dense GEMM | At T=16,384, pooler ran at **1.53 GHz**, **1.16 TB/s**; other memory traffic caused **12-18%** slowdown. | Your approximately 1.35-GHz sustained state is not the same operating point. [4_raw_measurements_and_conditions[10]] [31] |
| Prefill expert kernel, T=3,012 | Tensor pipe **82-85% active** at **1.70 GHz**; N256 items **94.5%** of MMA rate; DRAM only **22-29%** of ceiling. | Large-M experts can be tensor-bound even when decode is byte/issue-bound. [4_raw_measurements_and_conditions[10]] [31] |
| Attention beside GEMM | Verify attention **50-80% slower** beside another GEMM in the reported test. | Overlap must be evaluated in-layer, not inferred from isolated times. [4_raw_measurements_and_conditions[10]] [31] |
| Timing overhead | Empty graph **4.70-4.74 us** in one timer; another judge analysis subtracts approximately **4.1 us** and flushes approximately 1 GiB before each replay. | Different reported overhead definitions; match the actual timer. [4_raw_measurements_and_conditions[10]] [31] [4_raw_measurements_and_conditions[11]] [21] [4_raw_measurements_and_conditions[11]] [21] |
| Repeated identical submissions | erkin attention **[4 scores removed; spread about 1.7%]**; alygg projection **[4 scores removed; spread about 1.6%]**. | Sub-percent differences in single runs are not credible wins. [4_raw_measurements_and_conditions[13]] [6] [4_raw_measurements_and_conditions[14]] [29] |

A further **I** sanity check: your average 196 MB of expert-weight traffic per layer takes at least **42.6 us** at 4.6 TB/s; 308 MB on the busiest rank takes **67.0 us**. Across 60 layers those are approximately **2.56 and 4.02 ms**. These are optimistic HBM-only floors, not complete MoE times, and the size-matched bandwidth can be lower.

## 5. Negative Results, Incorrect Shortcuts, And Hang Risks

| Attempt or hazard | Public result | Consequence for your implementation |
|---|---|---|
| Whole-layer persistent/megakernel | Cross-SM synchronization under load defeated multiple versions. Another whole-front fusion lost **9-14%**. | Your code-size and synchronization objections remain supported. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] |
| Lean QKV-plus-attention fusion | Approximately **9 us faster isolated**, but only **0-1.6 us** in-layer in the report. | Even a successful local fusion may have little exposed benefit. [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] |
| Fused W13/W2 slices | Six variants **5-13% slower**. | Do not assume eliminating the phase handoff wins. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] |
| Persistent large-M MoE from another entry | Verify16 **292.6 vs 237.2 us**; verify32 **380.2 vs 303.5 us**. A fused A/B launch added **9.6 us**. | Retain the best per-shape structure rather than enforcing one persistent design. [5_negative_results_incorrect_shortcuts_and_hang_risks[2]] [14] [5_negative_results_incorrect_shortcuts_and_hang_risks[2]] [14] |
| Deeper weight rings | Four to six slots lost **1-3%** in one implementation; another found three slots sufficient. | More buffering can cost occupancy or synchronization without increasing supply. [5_negative_results_incorrect_shortcuts_and_hang_risks[3]] [28] [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] |
| Wider tiles/two resident CTAs/register donation | Slower with approximately **576 threads x 96 registers** and **226 KiB shared memory** per CTA. | RS conversion must include an occupancy/register audit. [5_negative_results_incorrect_shortcuts_and_hang_risks[3]] [28] |
| Dynamic phase-B tails | A unit costs approximately **18.5-19.4 us**, too coarse for effective tail stealing; variants lost time. | Cost partitioning helps only at suitable work granularity. [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] [5_negative_results_incorrect_shortcuts_and_hang_risks[5]] [34] |
| Dual-lane WGMMA/per-unit barriers | **8-20% slower**. | Additional synchronization can land on the critical consumer lane. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] |
| Expert L2 prefetch/persistence variants | Approximately **0.99-1.00x**; making phase A L2-resident saved only **0.4-0.65 us out of 22** in one test. | Avoid another broad expert-prefetch project without exposed-latency evidence. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] |
| Compression of arbitrary four-bit expert codes | Judge codes had **4.000-bit entropy**, scales approximately **3.71 bits**. | No general code-stream compression gain; scale-alphabet recoding is a separate, tensor-specific opportunity. [5_negative_results_incorrect_shortcuts_and_hang_risks[5]] [34] |
| More aggressive BF16 compression | Approximately 10.9-bit format, entropy 10.46 bits, was **6-11% slower**. Another 12-bit path moved **23% fewer bytes** but lost overall. | Byte savings are not sufficient evidence. [5_negative_results_incorrect_shortcuts_and_hang_risks[3]] [28] [5_negative_results_incorrect_shortcuts_and_hang_risks[2]] [14] |
| Twelve-bit decode at M>=128 | O/unpooler slower by **2.4-4.1 us**; pooler slower by about **12 us**. | Keep large-M fallbacks unless a new result overturns this. [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] |
| Custom dense kernels | Hand TMA/WGMMA variants only **0.45-0.89x** incumbents; another split-K GEMV took **24.6 us vs cuBLAS 13.0 us**. | A compact dispatcher can be more useful than another dense-kernel rewrite. [5_negative_results_incorrect_shortcuts_and_hang_risks[3]] [28] [5_negative_results_incorrect_shortcuts_and_hang_risks[2]] [14] |
| High-utilization split-K | QKV K-loop reached **94%** of clock-corrected peak but still lost **3.3-4.6 us**. | Include partial stores, reductions, and ramp/tail time. [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] |
| Four-CTA cluster QKV | Approximately **0.87x** at decode one; cluster residency was limiting. | DSM/cluster support is not an automatic solution to underfilled grids. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] |
| Router side stream | Pooler/router split added **2.132-3.223 us** on cited verify shapes; graph-root side work started **21-33 us late**. | Earlier positive side-stream reports do not establish a general win. [5_negative_results_incorrect_shortcuts_and_hang_risks[5]] [34] [5_negative_results_incorrect_shortcuts_and_hang_risks[5]] [34] |
| Router precision shortcut | At T<=8 the reference consumes a normalized **FP32 activation**. BF16 rounding changes it; separate exact router launches added **5.5-6.5 us**. | Preserve the exact input path. A hi+lo representation is not a blanket proof of FP32-equivalent arithmetic. [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] [5_negative_results_incorrect_shortcuts_and_hang_risks[4]] [31] |
| Dropping small expert routes | Residual error **0.17-0.7** against a **0.15** bound. | Invalid, besides violating your no-skipped-work requirement. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] |
| Default-stream/eager PDL profiling | A micro-probe showed **0.4 us overlap in a graph** and none on the default stream. | Measure the captured path actually used in serving. [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] |
| Compiler motion across a PDL wait | Loop-invariant loads moved before the wait. | Use the appropriate volatile loads/barriers and inspect SASS; otherwise fresh inputs can race. [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] |
| Persistent state and graph interleaving | Generation counters, parity buffers, and early triggers produced stale-input failures or hangs under fresh inputs/interleaved graphs. | Test multiple captured graphs, repeated calls, and changing routing. [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] |
| Fresh OS thread/context | A public prefill path mis-routed on turn-one full attention when first used from a fresh thread/default stream; TMA context binding also needed a fix. | Thread/context initialization is part of correctness, not just startup plumbing. [5_negative_results_incorrect_shortcuts_and_hang_risks[6]] [18] [5_negative_results_incorrect_shortcuts_and_hang_risks[7]] [33] |
| Capture-time allocations | `torch.zeros` inside capture becomes a replayed node; pooled streams can already be capturing. | Preallocate and retain graph-owned buffers carefully. [5_negative_results_incorrect_shortcuts_and_hang_risks[0]] [21] |
| NCCL registration/RMA | Documented allocation/registration restrictions; all ranks need one-time host-RMA warmup for affected APIs. NCCL 2.30.7 fixed a PXN stream-allocation deadlock. | Check the exact installed 2.30 patch level and API prerequisites. [5_negative_results_incorrect_shortcuts_and_hang_risks[8]] [36] [5_negative_results_incorrect_shortcuts_and_hang_risks[9]] [35] [5_negative_results_incorrect_shortcuts_and_hang_risks[9]] [35] |
| Hardware/power mismatch | A 630-W pod dropped from **1.74 to 0.58 GHz**; a design favorable on a 4090 was **2.4x slower on H200**. | H100 local tests are useful for correctness and code generation, not a substitute for H200/NVLink measurements at your power state. [5_negative_results_incorrect_shortcuts_and_hang_risks[1]] [42] [5_negative_results_incorrect_shortcuts_and_hang_risks[2]] [14] |

The public GB300 code's bounded waits are a useful robustness pattern: general waits trap after a bounded interval rather than hanging every rank, with separately bounded MoE waits. That can be borrowed as a debugging safeguard without adopting its megakernel. [5_negative_results_incorrect_shortcuts_and_hang_risks[10]] [50] [5_negative_results_incorrect_shortcuts_and_hang_risks[10]] [50] [5_negative_results_incorrect_shortcuts_and_hang_risks[10]] [50]

## 6. Serving Results, Agent Systems, And Adjacent Competitions

### GB300 Muse Megakernels: Valuable Architecture, Wrong Deployment Target

facebookresearch/sgl-muse-mega reports up to **1,109 tokens/s**, approximately **2.1x SGLang**, on eight GB300 GPUs, batch-one greedy GSM8K with a DFlash2 token tree. The README specifies the faster of two runs and the same draft/acceptance length baseline. LMSYS reports **517 -> 1,109 tokens/s** and **1,450 -> 97 launches per decode step**. [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[1]] [53] [6_serving_results_agent_systems_and_adjacent_competitions[1]] [53]

The implementation uses early weights, specialized loader/compute/math warps, data polling, and PDL between layers. It requires SM103/GB300 and CUDA 13.1; its layer images contain approximately **200-320 KB of text**, with only about the first 64 KB arriving with launch, motivating code prefetch. [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[0]] [19] [6_serving_results_agent_systems_and_adjacent_competitions[2]] [50] [6_serving_results_agent_systems_and_adjacent_competitions[2]] [50]

This does not overcome your H200, patch-size, token-tree, and megakernel objections. The portable lessons are narrower: move independent weight traffic earlier, specialize only where resource use permits it, and bound persistent waits.

### AMD Extend-Kernel PR: Exact Address Reorganization, Not An H200 Port

SGLang PR 50050 changes `python/sglang/kernels/ops/attention/muse_extend_gluon.py`: constexpr KV strides, hoisted lane addressing, and related address-generation work, with unchanged tiling/softmax/numerics. It reports bit-identical output on 15 shapes. [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37] [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37] [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37] [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37]

Measurements use MI355X, TP4, FP8 Q/KV, not your BF16 FA3 H200 path:

| Measurement | Before -> after |
|---|---:|
| One MI355X, 8,192 new tokens : 250K context | 15,334 -> 14,016 us |
| One MI355X, 8,192 : 128K | 8,010 -> 7,306 us |
| Four MI355X, 32,768-token TTFT | 1.091 -> 1.075 s |
| Four MI355X, 65,536-token TTFT | 2.309 -> 2.258 s |
| Four MI355X, 131,072-token TTFT | 5.176 -> 5.074 s |

Sources: [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37] [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37] [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37]. Failed CI was visible; merge status was not established. This is evidence that address arithmetic can matter, not a ready patch for your unrebuildable FA3 wheel. [6_serving_results_agent_systems_and_adjacent_competitions[3]] [37]

### Agent Optimization Reports

- **Databricks:** Yuchen Jin's November 13 post reports [placing removed] out of 300K-plus submissions, average **[removed]** over SGLang, an autonomous Kernel Factory, and production deployment. No per-problem implementation or matching node-level benchmark was verified from that post. [6_serving_results_agent_systems_and_adjacent_competitions[4]] [1] [6_serving_results_agent_systems_and_adjacent_competitions[4]] [1] [6_serving_results_agent_systems_and_adjacent_competitions[4]] [1]
- **Aleksey Smolenchuk:** Muse Swarm reports **[scores removed]**, [placing removed], a supervisor plus fresh worker agents, and roughly 110 retained changes, mostly **0.3-0.6%** each. It explicitly describes rebasing onto vjeux and then alygg77. [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13]
- **Zaur Samadov:** reports 633 judge jobs, [placings removed]. Four useful local fusions reduced batch-one launches **11 -> 7**; a persistent whole-MoE replacement lost. [6_serving_results_agent_systems_and_adjacent_competitions[6]] [14] [6_serving_results_agent_systems_and_adjacent_competitions[6]] [14] [6_serving_results_agent_systems_and_adjacent_competitions[6]] [14] [6_serving_results_agent_systems_and_adjacent_competitions[6]] [14]
- **Rohan Arun:** reports a genetic search with a 0.05% advance threshold, three H200 tests per advance, and a predictor; another post cites approximately 2,000 experiments and roughly 5% search gains. These are self-reported optimization-process results, not an eight-H200 serving multiplier. [6_serving_results_agent_systems_and_adjacent_competitions[7]] [44] [6_serving_results_agent_systems_and_adjacent_competitions[7]] [44] [6_serving_results_agent_systems_and_adjacent_competitions[7]] [44] [6_serving_results_agent_systems_and_adjacent_competitions[8]] [45] [6_serving_results_agent_systems_and_adjacent_competitions[8]] [45]
- **Harnesses:** references include EAT, oh-my-pi, and Auto-research-agent. The latter explicitly distinguishes local single-trial checks from official scores and does not establish general superiority. [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13] [6_serving_results_agent_systems_and_adjacent_competitions[9]] [17] [6_serving_results_agent_systems_and_adjacent_competitions[10]] [49] [6_serving_results_agent_systems_and_adjacent_competitions[10]] [49] [6_serving_results_agent_systems_and_adjacent_competitions[10]] [49]

The reproducible lesson is the evaluation loop, provenance, and control of noise, not a demonstrated benefit from adding more agents. One report found eight simultaneous agents counterproductive; another notes that unchanged files vary around 1% across official runs. [6_serving_results_agent_systems_and_adjacent_competitions[6]] [14] [6_serving_results_agent_systems_and_adjacent_competitions[5]] [13]

### KernelArena, ThunderKittens, And Lossless ANS

KernelArena's WaferBench NVFP4 evaluates six fused NVFP4 operations on B200/CUDA 12.8 against FlashInfer. Its other launch suite, KernelBench HIP, targets MI300X. These are different tasks and hardware from Muse/H200. [6_serving_results_agent_systems_and_adjacent_competitions[11]] [38] [6_serving_results_agent_systems_and_adjacent_competitions[12]] [40]

The methodology cites **ThunderKittens 2.0 timing conventions**, including warmups and timed repetitions. That does **not** establish that the submitted implementations use ThunderKittens, or that a specific OKC entrant or kernel overlaps with that project. No such implementation/person overlap was verified. [6_serving_results_agent_systems_and_adjacent_competitions[12]] [40]

The previously supplied ANS paper reports tile-level lossless decode integrated with GEMM and up to 1.6x serving throughput, primarily through memory-capacity/batching benefits. It also identifies a decoder-bound small-batch regime. That is not evidence for a gain in your fixed workload, small additional-memory budget, or already optimized NVFP4 path, so it is not ranked as a deployment candidate. [6_serving_results_agent_systems_and_adjacent_competitions[13]] [55] [6_serving_results_agent_systems_and_adjacent_competitions[13]] [55] [6_serving_results_agent_systems_and_adjacent_competitions[13]] [55]

FlashInfer's documented `tinygemm_bf16` is a lower-cost comparison candidate if present in your installed wheel: it targets roughly 1-8 rows using TMA and HMMA, with BF16 operands and FP32 accumulation. Availability and speed in your wheel were not verified, so no gain is assigned. [6_serving_results_agent_systems_and_adjacent_competitions[14]] [56] [6_serving_results_agent_systems_and_adjacent_competitions[14]] [56] [6_serving_results_agent_systems_and_adjacent_competitions[14]] [56]

## 7. Synthesis: What Survives Your Constraints

### Performance Leverage

The public evidence separates into three classes:

1. **Large gains against an older, less fused baseline.** These explain the 2-3x headlines, but substantially overlap work you have already done.
2. **Small measured improvements to strong public kernels.** KPERM3, scale metadata recoding, PDL trigger placement, and particular fusions are the strongest implementable evidence. Most translate to **tenths of a percent to low single-digit percentages** at whole-service level under your shares.
3. **Larger but unmeasured integration opportunities.** Register-A conversion of your expert path and zero-SM eligible collectives have meaningful prefill leverage, but their benefit in your exact system is unknown.

For scale, even a **2x decode-only improvement** gives only:

`1 / (1 - 0.22*0.5) = 1.124x` at concurrency 32.

A **2x prefill-only improvement** would give:

`1 / (1 - 0.74*0.5) = 1.587x`.

This is why the prefill opportunities rank above another small decode launch reduction. At lower concurrency, the same 2x decode improvement would give **1.25-1.38x**, using your 40-55% decode shares.

A combined illustrative scenario of **0.7 ms expert saving + 0.4375 ms eligible communication saving per prefill chunk**, and **0.31 ms verify saving**, gives:

`1 / [1 - 0.74*(1.1375/9.30) - 0.22*(0.31/12)] = 1.106x`.

That **10.6% is a conditional scenario, not a forecast**. It requires all three savings to be real and non-overlapping. No located public source demonstrates that combination on your system.

### Memory And Code Budget

- KPERM and bit-permuted NVFP4 layouts are attractive only when composed into the representation you already keep resident. A second full expert copy would violate the budget.
- Six-bit scale metadata could save about **1.406 GiB/GPU**, but only after validating the actual scale alphabets and replacing the original representation.
- Selective BF16 copies and CE buffers must share the same **+2 GB** allowance. Savings cannot be counted before old allocations are actually released, and peak preparation memory matters.
- The public production files are often **hundreds of kilobytes**, far beyond your comfortable 10-KB idea size. The transferable unit is a small inner-loop, layout, trigger, or dispatch change, not the full submission. [7_synthesis_what_survives_your_constraints[0]] [23] [7_synthesis_what_survives_your_constraints[1]] [22]

### Numerical And Operational Risk

- Keep BF16 rounding around SwiGLU and the correct FP32 router activation.
- Keep your BF16 KV and approved attention arithmetic; do not inherit kernel-track FP8 or approximate-exp shortcuts.
- Do not count fewer launches as a gain without an exposed critical-path reduction.
- Evaluate under the real captured graph, changing inputs and routing, fresh threads, and interleaved graphs. Public failures show that a steady replay of one graph is insufficient.
- H100 local results can reject bad ideas and inspect SASS, but your few daily H200-node runs are the evidence for the final integrated gain. Power state, CE contention, and NCCL dependencies are material parts of that result.

**Bottom line:** the best supported direction is **small, source-auditable changes to your existing kernels**, especially register/scale instruction work and PDL correctness, together with a feasibility check for zero-SM eligible collectives. The public record does not support promising another 2x over your current system, nor does it overturn your exclusions of lower precision, whole-layer megakernels, longer speculative trees, or memory-heavy replication.

## 8. Coverage, Unverified Material, And Primary References

The research covered official problem/rule/update pages; public GitHub submissions and engineering logs; source-linked attribution chains; public X reports; participant blogs and a secondary survey; HN; and searches for Reddit, Discord/forum, YouTube, and non-English reports.

Important limits:

- **No matching verified eight-H200, BF16-KV, SGLang-v0.5.23 serving result** was found for your full workload and already-applied optimizations.
- The official final-top-100 update does not make historical repository ranks final, nor does it disclose every winning source file.
- Databricks' detailed per-problem code and a measured eight-H200 deployment comparison were not established by its public post.
- The organizer mentions an **unofficial `#muse-open-kernel-channel` in SGLang Slack**. It is not a verified public Discord archive; private messages were not inspected. [8_coverage_unverified_material_and_primary_references[0]] [3]
- `agents.kernarc.com` appears in code attributions, but the original authenticated discussion and every attributed fragment were not independently available.
- No relevant public gist/fork/issue, Chinese-language report, Reddit thread, or YouTube demonstration with a matching measured deployment was verified. This is a search limit, not a claim that none exists.
- The HN announcement was located, but it supplied no concrete measured implementation used in the recommendations. [8_coverage_unverified_material_and_primary_references[1]] [43] [8_coverage_unverified_material_and_primary_references[1]] [43]
- KernelArena methodology and FlashInfer documentation were inspected as adjacent references; neither establishes an OKC H200 speedup for your configuration.

### Core Reference Index

**Official:** challenge · rules · updates · leaderboard · MoE · decoder · attention · projections.

**Most useful implementation and measurement documents:** keell0renz LESSONS.md · alygg77 RESULTS.md · H200 measured facts · negative results · gonzalezerik expert analysis · razramon lessons.

**Communication and adjacent serving:** NCCL buffer registration/zero-CTA requirements · NCCL 2.30.7 release notes · GB300 Muse megakernels · their kernel map · AMD extend-kernel PR.

**Secondary cross-check:** Quesma participant survey is useful for locating reports and comparing harnesses, but its historical rankings and authors' self-reports are not substituted for organizer-final or artifact-level evidence.

## References

1. [Yuchen Jin on X: "Databricks just took [placing removed] in Meta's Muse Spark Open Kernel Challenge, out of 300K+ submissions!

Our kernels achieved an average [removed] speedup over SGLang kernels.

We built a Kernel Factory where AI agents autonomously hill-climb their way to better kernels. We found Opus 5.5… / X](https://x.com/Yuchenj_UW/status/2121307422421827791)
2. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/problems/muse_moe_w4a16
3. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/updates
4. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/problems/muse_bf16_proj
5. *GitHub - vjeux/okc-2026: Open Kernel Challenge 2026 - Muse Spark kernel entries (team vjeux) · GitHub*. https://github.com/vjeux/okc-2026
6. *GitHub - erkin98/muse-open-kernel-challenge · GitHub*. https://github.com/erkin98/muse-open-kernel-challenge
7. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/rules
8. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/problems/muse_attention_decode
9. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/writeups
10. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/problems/muse_decode_layer
11. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/
12. *Muse Spark Open Kernel Challenge*. https://openkernelchallenge.dev/docs
13. *Operating a long-horizon agentic optimization swarm · Muse Spark Challenge*. https://lxe.co/muse-swarm
14. *My Open Kernel Challenge/Muse: 13 days, 633 judge jobs*. https://zaursamadov.substack.com/p/my-open-kernel-challengemuse-13-days
15. *GitHub - operatorstack/open-kernel-challenge-solutions: Final scored solutions from the Open Kernel Challenge (H200), team bigboateng · GitHub*. https://github.com/operatorstack/open-kernel-challenge-solutions
16. *GitHub - gonzalezerik/muse-open-kernel-log: Engineering log of a Muse Spark Open Kernel Challenge entry: kernels, H200 lab, data, dead ends · GitHub*. https://github.com/gonzalezerik/muse-open-kernel-log
17. *Open Kernel Challenge: reports from the top 50 - Quesma Blog*. https://quesma.com/blog/open-kernel-challenge-top-50-reports/
18. *GitHub - keell0renz/muse-open-kernel-challenge: Team keell0renz's fair H200 kernels for the OKC Muse Spark Open Kernel Challenge: [scores and placings removed]. Apache-2.0, with lessons from ~460 experiments. · GitHub*. https://github.com/keell0renz/muse-open-kernel-challenge
19. *GitHub - facebookresearch/sgl-muse-mega: Ultrafast low latency megakernel for Muse Spark Open - 1000+ tok/s · GitHub*. https://github.com/facebookresearch/sgl-muse-mega
20. *open-kernel-challenge-solutions/muse_moe_w4a16/submission.py at main · operatorstack/open-kernel-challenge-solutions · GitHub*. https://github.com/operatorstack/open-kernel-challenge-solutions/blob/main/muse_moe_w4a16/submission.py
21. *Muse Open Kernel Challenge*. https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/main/LESSONS.md
22. *muse-open-kernel-challenge/kernels/muse_decode_layer.py at main · keell0renz/muse-open-kernel-challenge · GitHub*. https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/kernels/muse_decode_layer.py
23. *muse-open-kernel-challenge/kernels/muse_bf16_proj.py at main · keell0renz/muse-open-kernel-challenge · GitHub*. https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/kernels/muse_bf16_proj.py
24. *muse-open-kernel-challenge/kernels/muse_attention_decode.py at main · keell0renz/muse-open-kernel-challenge · GitHub*. https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/kernels/muse_attention_decode.py
25. *muse-open-kernel-challenge/kernels/muse_moe_w4a16.py at main · keell0renz/muse-open-kernel-challenge · GitHub*. https://github.com/keell0renz/muse-open-kernel-challenge/blob/main/kernels/muse_moe_w4a16.py
26. *Muse Spark Kernel Challenge | Srijan Bhushan*. https://www.srijanbhushan.com/blog/muse-spark-kernels/
27. *[placing removed] in a GPU kernel challenge, on $12.68 of compute*. https://www.nikolassapalidis.tech/writing/gpu-kernel-challenge
28. *GitHub - trxphxle/okc-2026-muse-kernels: Muse Spark Open Kernel Challenge 2026 (team trxphxle): H200 kernels, results, and every experiment we ran. [placing removed]. · GitHub*. https://github.com/trxphxle/okc-2026-muse-kernels
29. *GitHub - alygg77/okc-muse-spark-kernels: Open-source H200 CUDA kernels for the Muse Spark Open Kernel Challenge (OKC): [reported speedups removed]; judge results, measured H200 facts, negative results · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels
30. *GitHub - ruwwww/open-kernel-challenge: High-performance GPU kernels on NVIDIA H200 (SM90a) for Meta's Muse Spark Open 816B NVFP4 MoE model (Open Kernel Challenge) · GitHub*. https://github.com/ruwwww/open-kernel-challenge
31. *okc-muse-spark-kernels/docs/H200_MEASURED_FACTS.md at main · alygg77/okc-muse-spark-kernels · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/H200_MEASURED_FACTS.md
32. *Muse Bf16 Proj*. https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/main/kernels/muse_bf16_proj.py
33. *Muse Decode Layer*. https://raw.githubusercontent.com/keell0renz/muse-open-kernel-challenge/main/kernels/muse_decode_layer.py
34. *okc-muse-spark-kernels/docs/NEGATIVE_RESULTS.md at main · alygg77/okc-muse-spark-kernels · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md
35. *Release Notes :: NVIDIA Deep Learning NCCL Documentation*. https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2312/release-notes/rel_2-30-7.html
36. *User Buffer Registration — NCCL 2.32.3 documentation*. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html
37. [[Perf] [AMD] muse-spark: Optimize prefill performance by amd-wsung102 · Pull Request #50050 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50050)
38. *Introducing KernelArena | Wafer*. https://www.wafer.ai/blog/introducing-kernelarena
39. *pytorch/docs/source/distributed.md at main · pytorch/pytorch · GitHub*. https://github.com/pytorch/pytorch/blob/main/docs/source/distributed.md
40. *KernelArena*. https://www.kernelarena.ai/eval
41. *GitHub - lee101/openkernels: kernels · GitHub*. https://github.com/lee101/openkernels
42. *openkernelchallenge-submission/docs/LESSONS.md at main · razramon/openkernelchallenge-submission · GitHub*. https://github.com/razramon/openkernelchallenge-submission/blob/main/docs/LESSONS.md
43. *Muse Spark Open Kernel Challenge – $100k in Prizes | Hacker News*. https://news.ycombinator.com/item?id=50200683
44. [Rohan Arun on X: "Exciting! With less than 8 hours to spare before the deadline, we climbed up into [placing removed] overall for the Open Kernel Challenge!  😅 😂 

Some best practices and interesting observations:

The playing field is basically level now. I have granted US and internat… / X](https://x.com/RohanArun/status/2118165115900150148)
45. [Rohan Arun on X: "Exciting! I just climbed back up to [placing removed] in the BF16 leaderboard for the Open Kernel Challenge!

This one was fun since I've been collecting CUDA tricks since 2009, and I learned several new tricks:

1) I built a genetic algorithm dashboard controlled by Claude/Astra/Gemini and mys… / X](https://x.com/RohanArun/status/2117446433716478226)
46. [Bohdan Agarkov on X: "https://t.co/o4upuncm3k I got to [placing removed] with less than 300 EUR expenses, the competition is boring, people just spend money n stuff, so get my stuff, let more people make the board more competitive at the top!

Meta Muse Spark Open Kernel Challenge [placing removed] kernels

#OpenKern… / X](https://x.com/vanderseele/status/2116790531049001215)
47. *Seems like the kernel portion of that competition is closed. I can probably comp... | Hacker News*. https://news.ycombinator.com/item?id=50449310
48. *okc-muse-spark-kernels/RESULTS.md at main · alygg77/okc-muse-spark-kernels · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels/blob/main/RESULTS.md
49. *GitHub - rohanarun/Auto-research-agent: A native macOS auto-research harness for Codex and Claude Code. Pick an open research project and press Play. · GitHub*. https://github.com/rohanarun/Auto-research-agent
50. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/README.md at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/README.md
51. [Aditya on X: "Got [score removed] vs SGLang on the Muse Spark Open Kernel Challenge (bf16 projections, H200). Here’s what worked 

1. At batch sizes of 1–32, the GPU mostly waits on memory, not maths. So the goal is reading fewer bytes.

2. BF16 weights are compressible: the exponents cluster. We store them… / X](https://x.com/AdiverseK/status/2116519029494149293)
52. [Anup Sharma on X: "1/4 🚀 1.463× faster on single-token decode: Optimizing MoE kernels on NVIDIA H200 SXM for
Meta's Muse Spark Open in the @OpenKernelChallenge.

Overall speedup: [score removed].

Here is the breakdown of the  bottleneck and how I fixed it 🧵👇" / X](https://x.com/AnupSha78798485/status/2113849426120995055)
53. [LMSYS Org on X: "Muse Spark Open: 517 → 1,109 tokens/s on 8× GB300 with SGLang megakernels.
One kernel launch per layer, overlapping compute, memory loads and communication. Total launches per decode step drop from 1,450 to 97.

https://t.co/YXb3pGDKH3

In our new technical post, Pranjal Shankhdhar… / X](https://x.com/lmsysorg/status/2120566740560261237)
54. *muse-open-kernel-log/docs/experts.md at main · gonzalezerik/muse-open-kernel-log · GitHub*. https://github.com/gonzalezerik/muse-open-kernel-log/blob/main/docs/experts.md
55. *Approaching Shannon Bound with Lossless LLM Weight Compression*. https://arxiv.org/pdf/2606.15789v1
56. *flashinfer.gemm.tinygemm_bf16 - FlashInfer 0.7.2.post1 documentation*. https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html
