# Exact Hopper Kernel Gains for Muse Spark Serving

## Executive Summary

- **Optimize The Existing Kernel, Not The Backend Name.** Your implementation already contains the largest obvious improvement: fused, on-the-fly dequantization feeding WGMMA. The strongest remaining candidates are bounded WGMMA pipelining, occupancy-aware buffering, cheaper packed-scale decoding, and separate small-token schedules. Replacing it wholesale with CUTLASS, SonicMoE, or TensorRT-LLM is not supported by the evidence.
- **Start With One WGMMA Group In Flight.** Chord reports H200 improvements of 3-6% for gate/up and 1-5% for down from overlapping the next load/dequantization with the preceding WGMMA group. That is unusually relevant evidence for a small patch, although its weights are INT4/group-32, not Muse's NVFP4/group-16. [executive_summary[0]] [46]
- **Separate Decode From Large Prefill.** The same Muse/H200 challenge has a register-weight `mma.sync` implementation whose WGMMA alternative was slower. Conversely, current Chord measurements show that large, balanced grouped prefill can already be close between competing implementations. Neither instruction family wins universally. [executive_summary[1]] [17] [executive_summary[2]] [50]
- **Treat Register-A WGMMA As A Conditional Experiment.** Hopper supports register-sourced A but shared-memory-sourced B. QuACK demonstrates the relevant exact NVFP4-to-BF16 register path. This can remove a decoded-weight shared-memory round trip, but can also move dequantization onto an already saturated consumer and increase register pressure. There is no retrieved, directly comparable H200 throughput result proving an incremental gain over your kernel. [executive_summary[3]] [40] [executive_summary[4]] [35]
- **Do Not Budget A 90% Dequantized-Bandwidth Result.** The strongest retrieved H200 W4A16 decode figures reach about 3.61 TB/s. A separate raw-copy benchmark reaches 4.60 TB/s, but uses a trivial consumer and different operating conditions. The latter is not evidence that a full NVFP4 expert kernel can sustain that bandwidth at 1.35 GHz. [executive_summary[2]] [50] [executive_summary[5]] [36]
- **Prefer Instruction Savings To Further NVFP4 Compression.** Same-model measurements found full 4-bit entropy in the E2M1 codes and little practical compression headroom overall. KPERM3 instead reduced decode instructions without changing the represented weights, producing small measured improvements at selected sizes and regressions at the largest size. [executive_summary[5]] [36] [executive_summary[6]] [33]
- **Port Scheduling Ideas From FA4, Not Its Approximate Math.** Head-locality/LPT scheduling is compatible with your numerical constraints, but related scheduling already exists in FA3. Polynomial exponentials, slack-based rescaling, Blackwell TMEM, and `tcgen05` are not applicable improvements for this deployment. [executive_summary[7]] [10] [executive_summary[7]] [10] [executive_summary[8]] [51]
- **Expect Low-Single-Digit Serving Gains Unless Profiling Finds A Defect.** Under the workload-share approximation below, a 5-10% prefill-expert speedup plus a hypothetical improvement from 80% to 90% of specified decode bandwidth yields roughly 2.4-3.7% more total tokens/s/GPU. This is a conditional budget calculation, not a measured forecast. A 2x kernel headline against stock SGLang does not imply anything close to 2x over your current implementation.

**Evidence labels:** **M** = measurement reported by a source; **S** = source-described mechanism or capability; **I** = inference for your deployment; **U** = not established. All code-size estimates, incremental memory estimates, and prospective gains below are **I**, not measurements on your system. Your supplied profile is treated as the deployment baseline.

## Ranked Small Patches And Their Serving-Level Value

### Translate component improvements before prioritizing them

The midpoint of your first-prefill layer profile is approximately:

`3.6 + 1.1 + 1.35 + 0.6 + 1.75 + 0.9 = 9.3 ms`.

At concurrency 32, first prefill alone therefore accounts for an expert-time fraction of approximately:

`0.60 x 3.6 / 9.3 = 0.2323`.

If later prefill has the same component proportions, the combined prefill-expert fraction becomes:

`f_expert = (0.60 + 0.14) x 3.6 / 9.3 = 0.2865`.

That second number is only a planning proxy: the later-turn routing sizes differ substantially. Restricting it to the 60 NVFP4 layers using a uniform-cost `60/62` approximation gives `0.2772`; the two BF16 layers should ultimately be measured separately.

For a component speedup `s`, serving speedup is:

`S = 1 / (1 - f + f/s)`.

Using the generous `f = 0.2865` proxy:

| Expert speedup | Total tokens/s/GPU increase |
|---:|---:|
| 1.02x | 0.57% |
| 1.05x | 1.38% |
| 1.10x | 2.67% |
| 1.20x | 5.01% |

Your mean expert time of 2.9 ms against a 2.4 ms floor leaves only about `2.9/2.4 = 1.208x` local headroom, **if that floor is valid for identical work**. Do not count the slowest GPU's 3.6-to-2.9 ms difference as freely recoverable kernel inefficiency: routed work differs, and expert lending is already implemented.

### Implementation ranking

The ranges below are experiment budgets, including the possibility of no gain. They are not independent and must not be added together. Reference keys identify full URLs in the final section.

| Rank / patch | Implementable mechanism | Evidence and hardware conditions | Target component | Plausible incremental value in this setup | Lossless conditions | Extra memory | New code estimate | URLs / paths |
|---|---|---|---|---|---|---|---|---|
| **1. Bounded WGMMA pipelining** | Commit one warp-K iteration per group; use `wait_group<1>` where safe; load/dequantize the next fragment while one group remains in flight. Retain final waits and stage-lifetime protection. | **M:** Chord H200: gate/up +3-6%, down +1-5%; INT4/group-32, not NVFP4. [ranked_small_patches_and_their_serving_level_value[0]] [46] | Existing expert mainloop | **I:** 0-5.7% expert speedup; about 0-1.6% whole-workload improvement using the proxy above. | Same arithmetic and completed dependencies; never recycle registers/SMEM still read asynchronously. | Usually none; possibly a few registers | 0.5-1.5 KB | R1 `docs/design.md`; existing WGMMA loop |
| **2. Occupancy-aware stage budget** | Sweep stage count and consumer register budget together. Preserve two CTAs/SM where useful instead of maximizing ring depth. Tune prefill and small-token paths separately. | **M:** Chord reports 1-5% from its deepest *resident* ring; small masked tiles use two CTAs/SM and a smaller ring. Same-model deeper-ring experiments also failed. [ranked_small_patches_and_their_serving_level_value[0]] [46] [ranked_small_patches_and_their_serving_level_value[0]] [46] [ranked_small_patches_and_their_serving_level_value[1]] [33] | Expert mainloop / local tail | **I:** 0-5% expert, 0-1.4% serving; reject if spills or lower residency appear. | Scheduling/storage only | No necessary persistent allocation | 1-3 KB | R1 `grouped/heuristics.py`, `operator/tuning.py` |
| **3. Scale reuse / KPERM3-style packing** | Repack losslessly so one scale pair serves several fragment operations; first remove redundant scale work, then consider a full K permutation with matching activation indexing. Disable outside winning shapes. | **M:** Same Muse/H200 work: 20.12 to 18.44 instructions per weight word, about +1.25% aggregate MoE score; largest-token case regressed. [ranked_small_patches_and_their_serving_level_value[2]] [36] [ranked_small_patches_and_their_serving_level_value[1]] [33] | Small/moderate expert decode and verify | **I:** 0-4% on affected expert shapes; whole-serving value depends on their measured share. Do not assign this to the 16K prefill path. | Bit/byte permutations only; apply a consistent K mapping to both operands; preserve scale locations. | One-expert repack scratch about 28.3 MB; no second persistent layout | 2-5 KB if existing packing supports it | R3 `kernels/muse_moe_w4a16.py`; R4 measured facts |
| **4. Small-token register-weight path** | For low tokens/expert, compute the transposed product using weights as register A and a skinny activation operand; test `mma.sync`/GEMV rather than forcing every case through an m64 schedule. | **M:** Same Muse/H200 solution preferred register `mma_v2` to its WGMMA alternative. Chord uses swapped-operand m16n8k16 for small routed batches. [ranked_small_patches_and_their_serving_level_value[3]] [17] [ranked_small_patches_and_their_serving_level_value[4]] [23] | Decode / 8-token verify | **I:** 0-15% on eligible expert work is a reasonable test range, not an established result. The bandwidth scenario below translates to about +1.0% overall at concurrency 32. | Exact NVFP4 decode, BF16 operands, FP32 accumulation; preserve nonlinear/rounding boundaries. | Scratch/metadata target below 16 MB; reuse canonical weights | 5-10 KB | R5 `submission.py`; R1 decode schedule |
| **5. Register-A WGMMA** | Decode packed weights into the consumer's A registers; stage activations as B; transpose output mapping if needed. Remove the decoded-weight SMEM write/read, not the packed-weight load. | **S:** QuACK implements this exact structural path on SM90. **U:** no directly comparable measured incremental H200 gain. [ranked_small_patches_and_their_serving_level_value[5]] [35] [ranked_small_patches_and_their_serving_level_value[6]] [43] | Prefill/verify expert GEMM | **I:** 0-10% expert, 0-2.7% serving as a reject-fast budget. Negative results are entirely plausible. | Exact dequantization and original tensor-scale/epilogue semantics; correct register-fragment mapping. | No persistent duplication; higher registers, potentially less SMEM | 6-12 KB; borderline for your budget | R6 `blockscaled/nvfp4_utils.py`, `gemm_w4.py` |
| **6. Local tail flattening / heavy-epilogue ping-pong** | Improve only intra-GPU work issuance or alternate consumers around expensive epilogues. Keep existing cross-GPU lending unchanged. Avoid introducing scatter atomics. | **M/S:** SonicMoE overlaps heavy epilogues and uses persistent scheduling; Hopper static scheduling has no queue-atomic overhead. [ranked_small_patches_and_their_serving_level_value[7]] [12] [ranked_small_patches_and_their_serving_level_value[8]] [11] | End-of-layer tail / down-projection | **I:** 0-5% expert; zero if current kernel already has equivalent overlap and the remaining tail is genuine extra routed work. | Preserve SwiGLU and accumulation semantics; reorder work, not drop padding-valid tokens. | Small queues/counters, normally below a few MB | 2-6 KB | R7 SonicMoE; R8 scheduler |
| **7. Select existing exact FA3 scheduling** | Confirm whether the installed forward path already uses LPT/reverse-M and head-locality scheduling. Select an existing compiled variant if available. | **S:** Those mechanisms already appear in FA3's Hopper scheduler. FA4 reports gains at D128, not this D64 case. [ranked_small_patches_and_their_serving_level_value[9]] [51] [ranked_small_patches_and_their_serving_level_value[10]] [10] | Long-context prefill attention only | **I:** 0-5% attention, about 0-0.5% serving under the shared-prefill proxy; likely zero if already selected. | Work ordering only; unchanged masking and softmax. | None required | Below 1 KB for selection; a new kernel is not a small patch | R9 `hopper/tile_scheduler.hpp` |
| **8. Cache-policy audit** | Test weight `evict_first` and activation/intermediate retention separately. Do not add next-kernel prefetch as a default optimization. | **S:** Marlin and same-model kernels use streaming-weight policies. **M:** same-model proactive prefetch lost time. [ranked_small_patches_and_their_serving_level_value[11]] [8] [ranked_small_patches_and_their_serving_level_value[12]] [38] [ranked_small_patches_and_their_serving_level_value[1]] [33] | Memory-bound decode | **I:** 0-2% on an affected component; may regress. | Hints only; no reliance on them for synchronization. | None | 0.3-1 KB | R3 cache helpers; R10 Marlin |

For rank 1, a rough 2:1 gate/up-to-down weighting turns Chord's reported ranges into:

`1 / [(2/3)/1.03 + (1/3)/1.01] = 1.023x`

to

`1 / [(2/3)/1.06 + (1/3)/1.05] = 1.057x`.

That is approximately 0.65-1.56% serving improvement under the proxy, before accounting for differences between Chord's INT4 path and your existing NVFP4 pipeline.

## Mixed-Input GEMM: What Actually Transfers To Hopper

### Machete and QuACK solve related, but different, problems

Machete is useful because it explains why a Hopper implementation should not simply inherit an Ampere layout. It reorganizes narrow weights for wider shared-memory loads, interleaves data for multiple tensor operations, and uses Hopper's WGMMA/TMA/warp-specialized pipeline. Its published H100 serving results include 29% higher input and 32% higher output throughput for a 4-bit Llama 3.1 70B model at higher request rates. Those are comparisons against other serving kernels, not against your custom producer/dequantizer. [mixed_input_gemm_what_actually_transfers_to_hopper[0]] [14]

QuACK is the closer structural reference for your requested **register-sourced A** experiment. Its SM90 NVFP4 utilities stage packed codes, decode them to BF16 registers, and feed weights as WGMMA A while activations reside in shared-memory B. Its repack arranges each thread's 16-byte shared-memory load to land directly in the required A-fragment layout. This is materially different from decoding an entire BF16 weight tile back into shared memory. [mixed_input_gemm_what_actually_transfers_to_hopper[1]] [35] [mixed_input_gemm_what_actually_transfers_to_hopper[1]] [35] [mixed_input_gemm_what_actually_transfers_to_hopper[2]] [43]

But register-A is not automatically better. Your producer currently performs useful work concurrently with the consumer. Moving decode into consumer registers may shorten the shared-memory path while lengthening the consumer instruction stream. Same-model measurements identify an instruction-bound expert case where removing twelve instructions per K block gained 5.8%, illustrating how important that tradeoff is. [mixed_input_gemm_what_actually_transfers_to_hopper[3]] [36] The experiment should therefore measure consumer issue pressure, registers, spills, residency, and mainloop time, not just bytes removed.

### Applicability matrix

| Reference | Actual scope | Transferable mechanism | What must not be inferred |
|---|---|---|---|
| **CUTLASS example 55** | Hopper mixed-type GEMM; narrow operand passes through registers | Operand swapping, fragment layout, TMA producer/consumer structure | Its documented scale types/grouping are not a drop-in match for E4M3 per-16 NVFP4 scales. [mixed_input_gemm_what_actually_transfers_to_hopper[4]] [6] [mixed_input_gemm_what_actually_transfers_to_hopper[4]] [6] |
| **CUTLASS example 69** | Mixed-input grouped GEMM | Group problem descriptors and persistent grouped execution | Documented scaling restrictions do not establish support for Muse's exact format. [mixed_input_gemm_what_actually_transfers_to_hopper[5]] [41] |
| **Marlin** | Primarily Ampere/Ada FP16 x INT4, group-128 | Vectorized packed loads, offline weight/scale layout, streaming weights, activation reuse, instruction interleaving | Its near-3.87x result is versus FP16 weights on A10-class tests, not versus an existing W4A16 Hopper kernel. [mixed_input_gemm_what_actually_transfers_to_hopper[6]] [8] [mixed_input_gemm_what_actually_transfers_to_hopper[6]] [8] |
| **Machete** | Hopper mixed-input serving kernels | WGMMA-compatible layout and wide register loads | H100 Llama serving gains are not incremental Muse gains. [mixed_input_gemm_what_actually_transfers_to_hopper[0]] [14] [mixed_input_gemm_what_actually_transfers_to_hopper[0]] [14] |
| **Google mixed-input work** | A100; example compute-bound shape M3456/N4096/K2048 | Packed conversion and register-layout conformance | Its roughly six-operation U8-to-F16 converter is not an NVFP4 decoder or an H200 measurement. [mixed_input_gemm_what_actually_transfers_to_hopper[7]] [20] [mixed_input_gemm_what_actually_transfers_to_hopper[7]] [20] |
| **QuACK NVFP4** | SM90 exact NVFP4-to-BF16 register transformation | The most direct register-A layout/decode reference | No retrieved same-baseline H200 TFLOP/s or bandwidth proof. [mixed_input_gemm_what_actually_transfers_to_hopper[1]] [35] [mixed_input_gemm_what_actually_transfers_to_hopper[2]] [43] |
| **TensorRT-LLM AWQ** | INT4 weights with FP8 computation on H200 | Some packing/conversion concepts | Published 798 and 664 tokens/s Falcon-180B results use FP8 compute and do not satisfy your unchanged-BF16 requirement. [mixed_input_gemm_what_actually_transfers_to_hopper[8]] [4] |

The Chinese Machete walkthrough provides a useful second implementation explanation: `load_A_to_registers`, 16-byte LDS loads, and the interleaved numeric converter. Its general utilization claims should be treated as stated explanations, not measurements for this workload. [mixed_input_gemm_what_actually_transfers_to_hopper[9]] [32] [mixed_input_gemm_what_actually_transfers_to_hopper[9]] [32]

### Numerical and implementation boundaries

- E2M1 times E4M3 block scale fits within BF16's significand for the supported finite format values; QuACK explicitly exploits this. That does **not** establish that an arbitrary global tensor scale can be moved across a BF16 rounding point or across SwiGLU. [mixed_input_gemm_what_actually_transfers_to_hopper[1]] [35]
- Preserve the reference location of tensor-scale multiplication. QuACK's use of epilogue alpha is an implementation choice, not permission to change your reference's scaling order. [mixed_input_gemm_what_actually_transfers_to_hopper[2]] [43]
- The native packed FP4-to-BF16 conversion path in the cited utilities is Blackwell-specific. SM90 needs the software decode path; do not copy a newer PTX conversion instruction merely because the installed toolkit recognizes it. [mixed_input_gemm_what_actually_transfers_to_hopper[1]] [35]
- CUTLASS's INT4 shuffle and conversion code cannot be copied blindly for E2M1. The example distinguishes the conversion layouts and has format-specific limitations. [mixed_input_gemm_what_actually_transfers_to_hopper[10]] [7] [mixed_input_gemm_what_actually_transfers_to_hopper[10]] [7]
- Importing an entire new GEMM framework is not a 10 KB patch. Borrow the small transformation or scheduling mechanism into your existing JIT CUDA path; do not hide a large backend replacement behind an include or new dependency.

## Grouped GEMM: Relevant Gains, Misleading Headlines, And Tail Work

### SonicMoE: compare complete operations, not only GEMM TFLOP/s

On H100, SonicMoE reports 2.7% higher up-projection and 10.0% higher down-projection TFLOP/s than DeepGEMM for contiguously packed BF16 inputs. A separate breakdown shows why fusion accounting matters: SonicMoE's fused up-projection plus SwiGLU takes 0.55 ms at 559 TFLOP/s, while DeepGEMM++ takes 0.49 ms for GEMM at 629 TFLOP/s plus 0.11 ms for SwiGLU. Thus the fused operation is faster despite lower reported GEMM TFLOP/s. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[0]] [12] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[0]] [12]

Your implementation already fuses the expert work, so that 0.60-to-0.55 ms opportunity is not automatically available. The transferable remainder is overlap around heavy down-projection epilogues, efficient gather/load mapping, and local persistent scheduling. SonicMoE explicitly avoids a scatter fusion on Hopper that costs roughly 20% in GEMM throughput. Its Blackwell dynamic scheduling machinery should not be confused with a Hopper instruction feature. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[0]] [12] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[1]] [11] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[1]] [11]

### Chord: current H200 numbers are more useful than the launch headline

Chord's initial post advertised larger gains over its then-baseline, including 701.4 to 587.9 us for an EP8 prefill case. Its current documentation compares against Humming commit `7ec54ed`, dated 2026-10-20, using two-run means with reported spread below 2%. These newer results are far less uniform. They use Kimi shapes, 48 local EP8 experts, INT4/group-32 weights, and BF16 scales, not Muse's 32 local experts and NVFP4 format. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[2]] [23] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[2]] [23] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[3]] [50]

**Current H200 indexed prefill; raw gate/up and down times, us:** [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[3]] [50]

| Total tokens | Gate/up Humming | Gate/up Chord | Down Humming | Down Chord | Combined speedup, calculated |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 299.9 | 296.8 | 154.5 | 153.3 | 1.010x |
| 2,048 | 364.7 | 367.0 | 193.9 | 195.9 | 0.992x |
| 4,096 | 563.1 | 545.9 | 296.6 | 293.9 | 1.024x |
| 8,192 | 1,032.3 | 999.0 | 525.3 | 542.1 | 1.011x |
| 16,384 | 1,939.1 | 1,698.2 | 1,003.0 | 962.5 | 1.106x |

**Current H200 indexed decode:** [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[3]] [50]

| Tokens/GPU | Gate/up Humming -> Chord, us | Chord gate/up GB/s | Down Humming -> Chord, us | Chord down GB/s |
|---:|---:|---:|---:|---:|
| 20 | 215.6 -> 210.7 | 3,613 | 116.2 -> 112.4 | 3,404 |
| 30 | 246.8 -> 236.8 | 3,360 | 132.1 -> 118.6 | 3,379 |
| 40 | 253.8 -> 239.6 | 3,322 | 134.4 -> 122.5 | 3,281 |
| 50 | 256.0 -> 248.8 | 3,202 | 135.1 -> 127.0 | 3,180 |

**Current H200 balanced grouped cases; combined speedups:** [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[3]] [50]

| Layout | Rows or tokens/expert | Gate/up Humming -> Chord, us | Down Humming -> Chord, us | Combined |
|---|---:|---:|---:|---:|
| Contiguous | 128 | 750.5 -> 596.5 | 384.2 -> 322.8 | 1.23x |
| Contiguous | 256 | 1,338.2 -> 1,137.3 | 673.1 -> 581.5 | 1.17x |
| Contiguous | 512 | 2,251.0 -> 2,238.8 | 1,178.5 -> 1,122.7 | 1.02x |
| Masked | 8 | 253.0 -> 241.6 | 132.0 -> 124.5 | 1.05x |
| Masked | 16 | 287.3 -> 261.1 | 147.2 -> 134.3 | 1.10x |
| Masked | 32 | 353.7 -> 338.1 | 171.9 -> 169.6 | 1.04x |
| Masked | 64 | 531.0 -> 464.4 | 267.8 -> 229.4 | 1.15x |

Your 16,384-token global prefill has a nominal mean of `16384 x 8 / 256 = 512` routed rows/expert. That makes the approximately 1.02x balanced 512-row result a more sobering comparison than the 1.23x 128-row result. It is still not a prediction because dimensions, routing imbalance, and formats differ.

Chord's measured small-batch crossover is also informative, but not portable as a constant: on its H200/48-expert shapes the swapped-operand decode path wins through 888 routed rows, ties around 904-936, and the prefill path wins clearly from 1,120. Select using **tokens per local expert and actual matrix shape**, not a copied global-token threshold. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[4]] [46]

### DeepGEMM and TensorRT-LLM

DeepGEMM's contiguous M-grouped layout matches known-size prefill, while its masked layout accommodates CUDA-graph decode with GPU-resident expert counts. Those are relevant layout ideas, but its FP8 throughput headlines and FP8-based MegaMoE path are not unchanged-BF16 results. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[5]] [5] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[5]] [5] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[5]] [5]

Scheduling heuristics deserve scrutiny before a rewrite. One DeepGEMM issue traced large performance differences to `get_num_1d_blocks_per_group()`. Another apparent grouped regression disappeared when random seeds and generators were matched; masked GEMMs had shown up to 20% routing-dependent fluctuation. These are strong reasons to benchmark identical routes. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[6]] [15] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[7]] [3]

TensorRT-LLM's DENSEGEMM is **not** the answer here. Its published sweet spot is 64-208 tokens on a B200 using native Blackwell NVFP4 machinery. At 128 tokens it reports 144.50 us versus 161.87 us for TRTLLM-Gen and 335.65 us for CUTLASS. It loses at 32 tokens or fewer partly because it loads all 256 experts. That is the wrong hardware and the wrong sparse-weight-access behavior for your small decode batches. [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[8]] [1] [grouped_gemm_relevant_gains_misleading_headlines_and_tail_work[8]] [1]

## Small-M Bandwidth, Cache Policy, And Exact Weight Bytes

### Establish the correct denominator

For one expert's three 4096 x 4096 matrices, ignoring tiny tensor-scale metadata:

`3 x 4096^2 x (0.5 + 1/16) = 28,311,552 bytes = 27 MiB`.

This includes 4-bit codes and one byte of block scale per sixteen weights. It is not a 16-bit-weight baseline.

Across 60 NVFP4 layers, using your rounded 28 MB/expert and 11 touched experts on the busiest GPU gives an idealized weight-read floor of:

`60 x 11 x 28 MB / 4.8 TB/s = 3.85 ms`.

Using seven experts gives 2.45 ms, but the average GPU does not determine synchronous critical-path latency. These are weight-only floors, not full verify floors: they omit activations, routing, intermediate writes, epilogues, collectives, launch overhead, and repeated reads.

The retrieved raw H200 copy results show why “90% bandwidth” needs a size and a clock attached: [small_m_bandwidth_cache_policy_and_exact_weight_bytes[0]] [36]

| Read size | Reported NCU bandwidth | CUDA-event effective bandwidth |
|---:|---:|---:|
| 2 GiB | 4.60 TB/s | Not supplied in the cited excerpt |
| 512 MiB | 4.52 TB/s | 4.40 TB/s |
| 256 MiB | 4.33 TB/s | 4.17 TB/s |
| 128 MiB | 4.19 TB/s | 3.88 TB/s |

The 2 GiB case is a four-stage TMA ring with a trivial consumer, measured at approximately 1.98 GHz. It is not your 1.35 GHz dequantizing GEMM. Current Chord's 3.613 TB/s is about 75% of 4.8 TB/s, not a demonstrated >90% full-kernel result. [small_m_bandwidth_cache_policy_and_exact_weight_bytes[0]] [36] [small_m_bandwidth_cache_policy_and_exact_weight_bytes[1]] [50]

### What a bandwidth improvement would actually buy

If, hypothetically, the busiest-GPU weight stream currently runs at 80% of specified bandwidth and reaches 90%, the saved verify time is:

`3.85 x (1/0.80 - 1/0.90) = 0.535 ms`.

That changes a 12 ms verify to about 11.465 ms, or **1.047x decode**. With decode occupying 22% of the concurrency-32 workload, the serving improvement is about **0.99%**. At a 40-55% decode share, it is approximately **1.8-2.5%**.

A more optimistic 70%-to-90% transition saves about 1.22 ms/verify: approximately +2.3% overall at concurrency 32 or +4.2-5.9% at a 40-55% decode share. Neither starting efficiency nor the achievable endpoint is established for your kernel.

### Cache and compression recommendations

**Keep streaming policies modest.** Weight `evict_first` and intermediate retention are plausible because weights are streamed while activations are reused. They are hints, not cache residency guarantees. NVIDIA explicitly documents eviction and prefetch policies as performance hints, not synchronization or consistency mechanisms. [small_m_bandwidth_cache_policy_and_exact_weight_bytes[2]] [8] [small_m_bandwidth_cache_policy_and_exact_weight_bytes[3]] [42] [small_m_bandwidth_cache_policy_and_exact_weight_bytes[3]] [42]

**Do not add speculative future-weight prefetch by default.** Same-model H200 experiments lost 2.6-5.1 us from next-kernel weight prefetch. This agrees with your already constrained power/memory system: early traffic can interfere rather than hide latency. [small_m_bandwidth_cache_policy_and_exact_weight_bytes[4]] [33]

**Do not fund another full weight copy.** A second packed representation for all 32 local experts in 60 layers would require approximately:

`28,311,552 x 32 x 60 = 54.36 GB/GPU`.

That is incompatible with the 2 GB budget. A viable repack must replace the canonical representation, work for both prefill and decode, and update lending/IPC metadata safely. One-expert-at-a-time preparation needs only tens of MB of temporary storage; retaining both layouts permanently does not.

**Further NVFP4 byte compression is low priority.** Same-model measurements found 4.000 bits of entropy in E2M1 codes and 3.71 bits per E4M3 scale. Even ideal independent scale coding would reduce 4.5 bits/weight to about 4.232 bits/weight, under 6% before indexing and decode overhead. The source estimates practical headroom around 5%. [small_m_bandwidth_cache_policy_and_exact_weight_bytes[0]] [36]

Lossless BF16 compression results do not contradict that. Unweight reports H100 end-to-end throughput falling from 168 to 100 tokens/s at batch 1 and from 21,685 to 14,406 at batch 512. ZipServ's reported kernel gains are on RTX 4090 and L40S, not Hopper. Neither proves that compressing already compact Muse NVFP4 weights helps. [small_m_bandwidth_cache_policy_and_exact_weight_bytes[5]] [55] [small_m_bandwidth_cache_policy_and_exact_weight_bytes[6]] [56]

## Power, Active SM Count, And Thermal Evidence

**There is no retrieved measurement establishing that fewer active H200 SMs preserve your BF16 expert throughput at a sustained 700 W cap.** Assign zero production gain to that idea until measured.

A Hopper power-capping study did establish that memory frequency remained fixed across its 200-700 W sweep, while SM clocks and performance changed. It found that H200's higher memory-power demand can reduce the power available to compute, and that maximum effective memory bandwidth required a substantially higher cap than on H100. But its microbenchmarks were FP64 DGEMM and memory loops, not this BF16/NVFP4 expert pipeline. [power_active_sm_count_and_thermal_evidence[0]] [13] [power_active_sm_count_and_thermal_evidence[0]] [13]

Blackwell “1sm versus 2sm” results are particularly easy to misuse. They refer to tensor-core kernel modes, not running a workload on half the GPU. The reported ranking reversal with power cap is evidence that power can change kernel rankings; it is not evidence for a Hopper active-SM reduction strategy. [power_active_sm_count_and_thermal_evidence[1]] [9]

A simple necessary-condition calculation is useful. If reducing active compute capacity by 10% is to preserve a compute-bound kernel's throughput at unchanged utilization, clock must rise from 1.35 GHz to at least:

`1.35 / 0.90 = 1.50 GHz`.

The required 11.1% clock increase is not assured, and simultaneous NCCL activity can consume the recovered power budget. Your rejected NCCL/GEMM-overlap experiment should not be proposed again under a new label.

### A bounded power experiment

1. Measure the existing kernel and candidates after sustained thermal equilibrium, not just short CUDA-graph bursts.
2. Record observed SM clock, memory clock, power, temperature, and throttle reasons alongside latency. If available, use the existing Python/NVML tooling without environment-variable changes.
3. Sweep persistent-grid size and tile/register configurations independently. Fewer CTAs do not by themselves guarantee a fixed physical SM partition.
4. Compare identical real data and routes. A Blackwell study found substantially different GEMM throughput for all-zero versus random inputs under the same power cap; a fake-math or zero-data stand-in is unsafe for power-sensitive conclusions. [power_active_sm_count_and_thermal_evidence[1]] [9]
5. Only then test coexistence if it is still relevant. Green contexts can partition SM resources, but NVIDIA explicitly does not guarantee concurrent execution even with separate resource allocations. [power_active_sm_count_and_thermal_evidence[2]] [44] [power_active_sm_count_and_thermal_evidence[2]] [44]

Same-model measurements strengthen the caution: a large prefill pooler ran power-capped at 1.53 GHz, and overlapping memory-bound boundary work harmed other cases. [power_active_sm_count_and_thermal_evidence[3]] [36] [power_active_sm_count_and_thermal_evidence[4]] [33] A separate eight-H200 report observed 52-61 C and 575-600 W, but that is not proof of thermal behavior for your sustained 700 W SXM workload. [power_active_sm_count_and_thermal_evidence[5]] [34]

No retrieved source provides a reliable SM90 instruction-level pJ/FLOP comparison for these exact schedules. Board watts divided by throughput measures whole-board efficiency, not the isolated energy cost of WGMMA versus dequantization instructions.

## Exact D64 GQA Attention: What Is Still Available

### FA3 and Character.AI do not establish a new precision-preserving shortcut

FA3's producer/consumer overlap and ping-pong scheduling are relevant foundations, but they are already part of the implementation family you use. The final paper reports a D128 FP16 example improving from about 570 to 620-640 TFLOP/s with ping-pong scheduling. That is not a D64/GQA/74K measurement and should not be used to predict your 1.35 ms attention component. [exact_d64_gqa_attention_what_is_still_available[0]] [39]

Character.AI's work is useful for understanding head packing and in-kernel preprocessing. Its H100 SXM5/CUDA 12.4 prefill measurements, however, use D128 and compare BF16 with half-INT8/FP8 variants. For example, its noncausal sequence-length-32,768 case reports 632 TFLOP/s for BF16 and 742 for half-INT8. At short causal cases, half-INT8 can be slower: 430 versus 460 TFLOP/s at sequence length 1,024. These are not permission to change your BF16 computation. [exact_d64_gqa_attention_what_is_still_available[1]] [18]

Its decode bandwidth figures use an INT8 KV setup and query length three. They do not establish the performance of your BF16 KV cache, query-length-eight verify, or already fused decode-attention path. [exact_d64_gqa_attention_what_is_still_available[1]] [18]

### FA4 portability assessment

| FA4 technique | Valid under your numerical rules? | SM90 / implementation assessment |
|---|---|---|
| Reverse/LPT query-tile ordering | Yes, if arithmetic within tiles is unchanged | Potentially useful, but FA3 already contains related schedulers. [exact_d64_gqa_attention_what_is_still_available[2]] [51] |
| Head-locality ordering and L2-sized head sections | Yes | Source reports 4-8% MHA and 7-14% MQA gains for BF16 D128; not a D64 GQA-8 result. [exact_d64_gqa_attention_what_is_still_available[3]] [10] |
| Polynomial exponential emulation | No | Changes exponential evaluation; reject. [exact_d64_gqa_attention_what_is_still_available[3]] [10] |
| Slack-threshold conditional rescaling | Not acceptable as a drop-in | Changes numerical behavior; reject rather than treating a small error as “lossless.” [exact_d64_gqa_attention_what_is_still_available[3]] [10] |
| TMEM and 2-CTA tensor-core pipeline | Not portable | Blackwell architectural mechanisms, not Hopper replacements. [exact_d64_gqa_attention_what_is_still_available[3]] [10] [exact_d64_gqa_attention_what_is_still_available[3]] [10] |
| Entire CuTe-DSL implementation | Not a small patch | Different backend/dependency and substantial code; not justified by the evidence here. [exact_d64_gqa_attention_what_is_still_available[3]] [10] |

FA4's headline 1,613 TFLOP/s and speedups over cuDNN/Triton were measured on B200. They are not SM90 results. [exact_d64_gqa_attention_what_is_still_available[3]] [10]

For your context length, BF16 K+V storage per local KV head at D64 is:

`74160 x 64 x 2 bytes x 2 = 18.98 MB`.

Two local KV heads would be about 37.97 MB, before other traffic. This makes locality worth checking, but does not prove an entire working set is resident or that an additional scheduling change exists.

The concrete action is therefore to inspect **which compiled FA3 scheduler is actually selected**, including the GQA and variable-length cases. FA3's source already includes reverse-M/LPT and L2-aware head scheduling. Its packed-GQA Q load uses `cp.async`, not TMA; replacing that indiscriminately with TMA is not a supported optimization. [exact_d64_gqa_attention_what_is_still_available[2]] [51] [exact_d64_gqa_attention_what_is_still_available[2]] [51] [exact_d64_gqa_attention_what_is_still_available[4]] [29] [exact_d64_gqa_attention_what_is_still_available[5]] [37]

Under the shared-prefill proxy, attention occupies about `0.74 x 1.35/9.3 = 10.74%` of total time. Even a genuine 5% attention speedup produces only about **0.51%** serving improvement. A new exact attention implementation is unlikely to beat the small-patch ROI unless the installed scheduler is demonstrably wrong for this case.

## Negative Results, Bugs, And A Minimal Validation Plan

### Evidence that should stop unproductive branches

| Tempting direction | Relevant negative evidence | Consequence |
|---|---|---|
| More split-K / more CTAs everywhere | Same-model QKV split-K reached 94% of clock-corrected peak in its K loop but still lost 3.3-4.6 us because of partial-write/fixup costs. Per-SM L2 writes measured only about 40-50 GB/s. [negative_results_bugs_and_a_minimal_validation_plan[0]] [36] [negative_results_bugs_and_a_minimal_validation_plan[0]] [36] | Use only for demonstrated grid starvation; account for partials and reduction. |
| Larger verify tile by default | A same-model 32-token expert tile lost 2.2-3.0 us. [negative_results_bugs_and_a_minimal_validation_plan[1]] [33] | Tune by tokens/expert, not the nominal eight-token speculation block alone. |
| Deeper buffers or tighter register caps | Same-model deeper rings and register-cap variants failed; some variants spilled. [negative_results_bugs_and_a_minimal_validation_plan[1]] [33] | Inspect generated code and residency after each change. |
| In-register lossless BF16 decode at large M | A same-model pooler variant took 32.6 us versus 20-21.4 us; combined decode/MMA scheduling was worse than the separate intuition suggested. [negative_results_bugs_and_a_minimal_validation_plan[1]] [33] | This does not disprove NVFP4 RS-A, but it disproves “decode in registers is always free.” |
| Narrower WGMMA / deeper waits without checking compilation | Same-model variants encountered ptxas C7511/C7512 serialization warnings. [negative_results_bugs_and_a_minimal_validation_plan[1]] [33] | Inspect compiler diagnostics on CUDA 13; do not assume an older schedule survives unchanged. |
| Synthetic fake-math extrapolation | One same-model stand-in predicted about 6.6 times the real gain of an early-trigger change. [negative_results_bugs_and_a_minimal_validation_plan[1]] [33] | Benchmark real decode, scales, nonlinearities, and dependencies. |
| Trusting profiler “verification on” | CUTLASS issue 2176 reported incorrect mixed-input results for an 8x1x1 cluster and profiling without a valid reference check. [negative_results_bugs_and_a_minimal_validation_plan[2]] [49] [negative_results_bugs_and_a_minimal_validation_plan[2]] [49] | Independent correctness tests are mandatory. |

Two historical bugs need careful qualification. CUTLASS issue 1332 concerned fine-grained W4A8 scaling and was reported fixed in v3.5; it is not evidence that current NVFP4 code is broken. The cited FA3 hang concerns a variable-length **backward** path, not inference forward. [negative_results_bugs_and_a_minimal_validation_plan[3]] [48] [negative_results_bugs_and_a_minimal_validation_plan[3]] [48] [negative_results_bugs_and_a_minimal_validation_plan[4]] [26]

TensorRT-LLM's cited Hopper runner also has group-size/build restrictions, and enabling an absent compiled Hopper path requires rebuilding with the relevant support. That conflicts with your no-rebuilt-wheels constraint; borrowing a small JIT conversion helper is a different proposition.

### Validation sequence

**1. Close the baseline accounting gap.** At 175 us/layer, 62 layers account for 10.85 ms of a 12 ms verify. The remaining roughly 1.15 ms is not automatically removable launch overhead. Separately identify graph boundaries, collectives, non-layer work, and measurement differences. Likewise, resolve the 0.7-1.1 ms unexplained prefill component before assigning it to GEMM.

**2. Freeze identical work.** Save representative routing decisions from first prefill, later prefill, and verify at concurrency 1/4/16/32. Benchmark each candidate on the same routes, weights, activations, and cache state. Include the slowest GPU, not only the mean. The DeepGEMM routing-variance report makes this essential. [negative_results_bugs_and_a_minimal_validation_plan[5]] [3]

**3. Validate the actual numerical contract.** Check decoded weights, tensor-scale placement, SwiGLU boundaries, output dtypes, NaN/Inf handling, and routing decisions. Permit the summation reordering you authorized, but do not introduce extra BF16 rounding, approximate exponentials, or relaxed acceptance. If the reference retains an FP32 normalized activation for the router, preserve it; same-model tests found BF16 rounding there materially different. [negative_results_bugs_and_a_minimal_validation_plan[0]] [36]

**4. Use staged acceptance gates.** First test rank 1, then stage/residency tuning, then scale-reuse packing. Attempt small-token or register-A rewrites only if instruction and SMEM measurements identify the expected bottleneck. Compile once during preparation; no per-request compilation, host synchronization, or route readback.

**5. Enforce the operational budget.** Count all new canonical layouts, scratch, graph pools, metadata, and IPC mappings against the 2 GB allowance. Repack in memory without writing new model files. Maintain a safe fallback or startup selection without retaining tens of GB of old weights.

**6. Measure the requested metric.** Run the complete 74,160-token first turn and twelve later turns under the original concurrency distribution and prefix reuse. Keep ALL-token accounting identical to stock, including reused-prefix treatment and accepted versus speculative tokens. Report total tokens/s/GPU, TTFT, acceptance rate, and peak memory. Do not count eight proposed tokens as eight accepted tokens or substitute a challenge weighted geometric mean for server throughput.

The public Muse challenge is strong evidence for mechanisms but not your final metric: its results use cold-L2 graph replays and a different baseline; its attention workload uses FP8 KV rather than your BF16 KV. Reported whole-MoE gains of 1.832x or 2.4015x must not be represented as incremental gains over your existing work. [negative_results_bugs_and_a_minimal_validation_plan[6]] [17] [negative_results_bugs_and_a_minimal_validation_plan[7]] [19] [negative_results_bugs_and_a_minimal_validation_plan[7]] [19]

## Synthesis

The strategies differ on three decisive dimensions:

| Strategy | Evidence proximity | Cost and integration risk | Best opportunity |
|---|---|---|---|
| **Pipeline / residency micro-patches** | Direct H200 W4A16 measurements, different weight format | Lowest; generally within a few KB and no persistent memory | First implementation priority |
| **Packed-scale and small-token specialization** | Same-model H200 mechanisms and measurements | Moderate; requires disciplined shape dispatch and one common layout | Decode-heavy low concurrency and later-turn/verify shapes |
| **Register-A WGMMA** | Exact SM90 mechanism, no same-baseline performance proof | Highest of the plausible small patches; register/epilogue risks | Only when decoded-weight SMEM traffic is demonstrably limiting |
| **FA4 scheduling transfer** | Exact ordering ideas, but D128/Blackwell measurements and existing FA3 overlap | Low if selecting an existing kernel; high if implementing another backend | A discovered scheduler-selection defect |
| **Power/active-SM changes** | General power evidence, no direct throughput-preserving result | Experimental and system-sensitive | Diagnostic, not budgeted production gain |

My implementation order is **bounded WGMMA overlap -> resident stage tuning -> scale-instruction reduction -> separate small-token schedule**. Keep the full register-A rewrite behind a bottleneck check. Do not begin with another global expert-placement scheme, another full backend, native Blackwell FP4 instructions, or a second model-sized weight layout.

A useful conditional ceiling calculation combines disjoint savings:

- prefill experts improve by 5-10%, using the `f = 0.2865` planning proxy;
- decode saves the hypothetical 0.535 ms per 12 ms verify from the 80%-to-90% bandwidth scenario;
- no acceptance, cache-reuse, communication, or token-accounting changes.

Then:

`S = 1 / [1 - 0.2865 x (1 - 1/s_expert) - 0.22 x 0.535/12]`

gives approximately **1.024x to 1.037x** total tokens/s/GPU. This is not a guaranteed range: it assumes both improvements exist and that later-prefill component proportions match first prefill. It does show the appropriate scale of expectations after your already completed work.

The largest unresolved opportunities are not library headlines. They are whether the current consumer stalls at each WGMMA boundary, whether the dequantization layout repeats scale work, whether small-token jobs waste the m64 schedule, and what causes the unexplained prefill time. Those are measurable, bounded questions compatible with your precision, memory, and code-size constraints.

## References

1. *MoE as Dense GEMM: Optimizing Low-Latency MoE Inference on NVIDIA Blackwell — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog24_MoE_as_Dense_GEMM.html
2. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. https://arxiv.org/abs/2407.08608
3. *~5% performance regression for grouped GEMMs on H100 · Issue #136 · deepseek-ai/DeepGEMM · GitHub*. https://github.com/deepseek-ai/DeepGEMM/issues/136
4. *NVIDIA TensorRT-LLM Enhancements Deliver Massive Large Language Model Speedups on NVIDIA H200 | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/nvidia-tensorrt-llm-enhancements-deliver-massive-large-language-model-speedups-on-nvidia-h200
5. *GitHub - deepseek-ai/DeepGEMM: DeepGEMM: clean and efficient BLAS kernel library on GPU · GitHub*. https://github.com/deepseek-ai/DeepGEMM
6. *cutlass/examples/55_hopper_mixed_dtype_gemm/README.md at main · NVIDIA/cutlass · GitHub*. https://github.com/NVIDIA/cutlass/blob/main/examples/55_hopper_mixed_dtype_gemm/README.md
7. *cutlass/examples/55_hopper_mixed_dtype_gemm/55_hopper_int4_bf16_gemm.cu at main · NVIDIA/cutlass · GitHub*. https://github.com/NVIDIA/cutlass/blob/main/examples/55_hopper_mixed_dtype_gemm/55_hopper_int4_bf16_gemm.cu
8. *marlin/README.md at master · IST-DASLab/marlin · GitHub*. https://github.com/IST-DASLab/marlin/blob/master/README.md
9. *Power Roofline*. https://jovans2.github.io/files/Power_Roofline_MICRO.pdf
10. *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*. https://proceedings.mlsys.org/paper_files/paper/2026/file/ae8b0b5838ba510daff1198474e7b984-Paper-Conference.pdf
11. * SonicMoE: A Hardware-Efficient and Software-Extensible Blueprint for Fine-Grained MoEs | Tri Dao *. https://tridao.me/blog/2026/sonicmoe-blackwell
12. *SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations*. https://arxiv.org/html/2512.14080v1
13. *Architectural Trade-offs in the Energy-Efficient Era: A Comparative Study of power-capping NVIDIA H100 and H200*. https://arxiv.org/html/2604.11391v2
14. *Introducing Machete, a mixed-input GEMM kernel optimized for NVIDIA Hopper GPUs | Red Hat Developer*. https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel
15. *v2 seems to be slower than v1 on hopper on some cases · Issue #160 · deepseek-ai/DeepGEMM · GitHub*. https://github.com/deepseek-ai/DeepGEMM/issues/160
16. *FlashAttention-3 for Inference: INT8 Quantization and Query Head Packing for MQA/GQA (External) - Colfax Research*. https://research.colfax-intl.com/flashattention-3-for-inference-int8-quantization-and-query-head-packing-for-mqa-gqa-external/
17. *Muse Moe W4A16*. https://raw.githubusercontent.com/operatorstack/open-kernel-challenge-solutions/main/muse_moe_w4a16/README.md
18. *Optimizing AI Inference at Character.AI (Part Deux)*. https://blog.character.ai/optimizing-ai-inference-at-character-ai-part-deux-2/
19. *GitHub - alygg77/okc-muse-spark-kernels: Open-source H200 CUDA kernels for the Muse Spark Open Kernel Challenge (OKC): [reported speedups removed]; judge results, measured H200 facts, negative results · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels
20. *Mixed-input matrix multiplication performance optimizations*. https://research.google/blog/mixed-input-matrix-multiplication-performance-optimizations
21. *GitHub - Dao-AILab/sonic-moe: Accelerating MoE with IO and Tile-aware Optimizations · GitHub*. https://github.com/Dao-AILab/sonic-moe
22. *vllm/csrc/cutlass_extensions/vllm_numeric_conversion.cuh at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/csrc/cutlass_extensions/vllm_numeric_conversion.cuh
23. *vLLM x Novita AI: Chord, Faster INT4 MoE for Kimi K2.x. Up to 1.3x on H200, 2.15x on Untuned B300 | vLLM Blog*. https://vllm.ai/blog/2026-09-15-novita-chord-w4a16-moe
24. *GitHub - dropbox/gemlite: Fast low-bit matmul kernels in Triton · GitHub*. https://github.com/dropbox/gemlite
25. [[CT] Support Humming for WNA16 MoE by yiliu30 · Pull Request #48918 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/48918)
26. *FA3 varlen_bwd hangs (FA2 works in the same case) · Issue #1254 · Dao-AILab/flash-attention · GitHub*. https://github.com/Dao-AILab/flash-attention/issues/1254
27. [[Performance] W4A8 MoE GEMM significantly slower than W4A16 on H200 · Issue #26 · vllm-project/humming · GitHub](https://github.com/vllm-project/humming/issues/26)
28. *vllm.models.flint.ops.nvfp4_gemv ¶*. https://docs.vllm.ai/en/stable/api/vllm/models/flint/ops/nvfp4_gemv
29. *flash-attention/hopper/pack_gqa.h at main · Dao-AILab/flash-attention · GitHub*. https://github.com/Dao-AILab/flash-attention/blob/main/hopper/pack_gqa.h
30. *DeepGEMM/deep_gemm/include/deep_gemm/scheduler/gemm.cuh at main · deepseek-ai/DeepGEMM · GitHub*. https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/scheduler/gemm.cuh
31. *GitHub - novitalabs/chord: W4A16 MoE GEMM CUDA kernel. Tuned for H200, B200 & B300. · GitHub*. https://github.com/novitalabs/chord
32. *W4A16 Mixed GEMM（二） —— Machete - 知乎*. https://zhuanlan.zhihu.com/p/1955438031642277060
33. *okc-muse-spark-kernels/docs/NEGATIVE_RESULTS.md at main · alygg77/okc-muse-spark-kernels · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md
34. *GitHub - namanadep/h200-cluster-benchmarks: Reproducible FP32 GEMM and HBM bandwidth benchmarks on NVIDIA H200 NVL and SXM, with measured TFLOPS, GB/s, power draw, and thermal data from real production nodes. · GitHub*. https://github.com/namanadep/h200-cluster-benchmarks
35. *Nvfp4 Utils*. https://raw.githubusercontent.com/Dao-AILab/quack/v0.6.5/quack/blockscaled/nvfp4_utils.py
36. *okc-muse-spark-kernels/docs/H200_MEASURED_FACTS.md at main · alygg77/okc-muse-spark-kernels · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/H200_MEASURED_FACTS.md
37. *Mainloop Fwd Sm90 Tma Gmma Ws*. https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp
38. *okc-muse-spark-kernels/kernels/muse_moe_w4a16.py at main · alygg77/okc-muse-spark-kernels · GitHub*. https://github.com/alygg77/okc-muse-spark-kernels/blob/main/kernels/muse_moe_w4a16.py
39. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. https://papers.nips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf
40. *Warpgroup MMA Programming Guide — NVIDIA CUTLASS Documentation*. https://docs.nvidia.com/cutlass/4.6.2/media/docs/pythonDSL/guides/mma/wgmma_programming.html
41. *cutlass/examples/69_hopper_mixed_dtype_grouped_gemm/README.md at main · NVIDIA/cutlass · GitHub*. https://github.com/NVIDIA/cutlass/blob/main/examples/69_hopper_mixed_dtype_grouped_gemm/README.md
42. *1. Introduction — PTX ISA 9.5 documentation*. https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
43. *Dao Ailab*. https://raw.githubusercontent.com/Dao-AILab/quack/v0.6.5/quack/gemm_w4.py
44. *4.7. Green Contexts — CUDA Programming Guide*. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html
45. *Some issues regarding the use of prefetch in the cuda kernel - CUDA Programming and Performance - NVIDIA Developer Forums*. https://forums.developer.nvidia.com/t/some-issues-regarding-the-use-of-prefetch-in-the-cuda-kernel/334568
46. *chord/docs/design.md at main · novitalabs/chord · GitHub*. https://github.com/novitalabs/chord/blob/main/docs/design.md
47. *quack/quack/gemm_sm90.py at main · Dao-AILab/quack · GitHub*. https://github.com/Dao-AILab/quack/blob/main/quack/gemm_sm90.py
48. [[BUG] w4a8 mixed-input gemm for fine-grained quantization · Issue #1332 · NVIDIA/cutlass · GitHub](https://github.com/NVIDIA/cutlass/issues/1332)
49. [[BUG] Incorrect results with Hopper Mixed-input Kernel using 8x1x1 cluster · Issue #2176 · NVIDIA/cutlass · GitHub](https://github.com/NVIDIA/cutlass/issues/2176)
50. *chord/docs/performance.md at main · novitalabs/chord · GitHub*. https://github.com/novitalabs/chord/blob/main/docs/performance.md
51. *flash-attention/hopper/tile_scheduler.hpp at main · Dao-AILab/flash-attention · GitHub*. https://github.com/Dao-AILab/flash-attention/blob/main/hopper/tile_scheduler.hpp
52. *TensorRT-LLM/cpp/tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm_template.h at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm_template.h
53. [[feat] Optimizations on weight-only batched gemv kernel by Njuapp · Pull Request #5420 · NVIDIA/TensorRT-LLM · GitHub](https://github.com/NVIDIA/TensorRT-LLM/pull/5420/files/378e0c1c4acb67445013cd0f0779713bac5ab01b)
54. *MXFP4 x BF16 CUTLASS MoE backend perf and profiling improvement on Hopper by StudyingShao · Pull Request #12451 · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/pull/12451
55. *Unweight: Lossless MLP Weight Compression for LLM Inference*. https://research.cloudflare.com/papers/unweight-2026.pdf
56. *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression*. https://arxiv.org/pdf/2603.17435
