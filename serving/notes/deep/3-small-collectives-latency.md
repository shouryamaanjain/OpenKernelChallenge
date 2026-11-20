# Small-message collectives on 8×H200: the defensible floor and the smallest useful patch

## Bottom line

**There is good evidence that a 2× reduction is attainable relative to an approximately 12–20 µs collective boundary. There is not enough published evidence to promise 2× relative to an already optimized 5–6 µs, 128 KiB H200 collective.**

The most useful findings are:

- **[M] Exact eight-H200 evidence:** SiFAR reports **5.11 → 2.44 µs at 8 KB, TP8**, but these are persistent-kernel measurements **without per-collective launches**. They do **not** establish a 2.44 µs floor at your 64–128 KB sizes. [bottom_line[0]] [25] [bottom_line[0]] [25] [bottom_line[0]] [25]
- **[S] A Hopper-specific implementation already exists:** SGLang’s inspected `CustomAllReduceV2` configuration is explicitly **tuned on H200**. Its TP8 graph selector prefers **one-shot push through 128 KiB**; multicast is a larger-message choice in that configuration. Verify your installed selector before writing another transport. The inspected code is not proof of the exact contents of your v0.5.23 installation. [bottom_line[1]] [43] [bottom_line[1]] [43] [bottom_line[1]] [43]
- **[I] Best small patch:** reuse that communicator and readiness protocol, fuse an **actually present BF16 all-reduce/all-gather boundary with its residual/norm**, and make a modifiable producer write into the communication buffer directly. Do **not** port the whole Muse megakernel or its FP4-activation path.
- **[S] “Fence-free” is narrowly correct:** poll the **data word itself**, using matching-width system-scope operations, and consume the value that was polled. Merely replacing a release flag with a relaxed flag is incorrect. Buffer reuse still requires a protocol.
- **[M] The much-quoted fence timings are GB300 measurements, not Hopper measurements.** The source reports a GPU-wide fence at **0.4 µs idle versus 3.6–4.0 µs with TMA loads in flight**. That must not be presented as a measured H200 system-fence cost. [bottom_line[2]] [9] [bottom_line[2]] [9]
- **[I] Your realistic server multiplier is much smaller than the collective multiplier.** Halving your estimated 2–5 ms communication component gives **1.091–1.263× decode**, and conditionally **1.019–1.048× whole-workload throughput at concurrency 32**.

Notation below: **M** = measured by the cited source; **S** = stated in documentation/source; **I** = inference, engineering estimate, or projection. “NR” means not reported or not established in the accessible material.

---

## 1. Normalize the target before comparing numbers

You have:

\[
4\times62=248\text{ collectives per verify step}.
\]

Your estimated communication contribution implies:

\[
2\text{–}5\text{ ms}/248=8.06\text{–}20.16\ \mu s/\text{call}.
\]

**[I] This can include rank-arrival skew, staging, synchronization and adjacent launch gaps—not just NVLink transport.** An isolated all-reduce benchmark can therefore be substantially faster without yielding the same saving in the serving chain.

Two size conventions also matter:

- **All-reduce:** quote the full input size on each rank, \(S\).
- **All-gather:** quote both the per-rank input, \(s\), and gathered output, \(8s\). A “128 KB all-gather” is ambiguous by 8× otherwise.

**[I] For an unsharded `[verify_rows, 8192]` BF16 activation**, eight verify rows per conversation give the following full-tensor sizes:

| Concurrent conversations in that verify batch | Rows | Full BF16 tensor |
|---:|---:|---:|
| 1 | 8 | 128 KiB |
| 4 | 32 | 512 KiB |
| 16 | 128 | 2 MiB |
| 32 | 256 | 4 MiB |

Your actual sharding may make individual collectives smaller. Nevertheless, **do not force the batch-one one-shot choice at every concurrency**.

### What the gains mean for your workload

| Change | Saving per 12 ms verify step | Decode multiplier | Whole workload at c32, if the same proportional decode saving applies |
|---|---:|---:|---:|
| Save 1 µs on all 248 calls | 0.248 ms | 1.021× | 1.005× |
| 12 → 6 µs on all calls | 1.488 ms | 1.142× | 1.028× |
| 16 → 6 µs on all calls | 2.480 ms | 1.261× | 1.048× |
| Halve the estimated 2–5 ms communication component | 1–2.5 ms | **1.091–1.263×** | **1.019–1.048×** |

These are **[I] Amdahl projections**, using `12/(12−saving)` and `1/(1−0.22×saving/12)`. At a 40–55% decode wall-time share, the last row becomes approximately **1.034–1.129× whole-workload throughput**. If your 12 ms excludes unchanged drafting/acceptance time, that additional time dilutes the decode-step gain. The projections also do not assume that c32 has the same collective latency as c1.

---

## 2. Ranked candidates that fit your constraints

Code sizes are **[I] estimates of new source when reusing existing JIT/workspace infrastructure**, not the sizes of the upstream projects. Gains overlap; do not multiply the rows together.

| Rank / candidate | Implementable mechanism | Evidence and applicability | Component attacked | Expected gain for your setup | Lossless? | Extra GPU memory | New source / paths |
|---|---|---|---|---|---|---|---|
| **1. Select the existing H200-tuned one-shot path correctly** | Inspect actual decode dispatch. For eligible TP8 BF16 tensors at ≤128 KiB, compare v2 `1shot_push` against the currently selected implementation. Keep graph/eager and larger-size choices separate. Change Python selection, not environment variables. | **S:** inspected v2 configuration is H200-tuned; graph TP8 one-shot-push threshold is 128 KiB. **M:** Hopper SiFAR shows synchronization is 32–50% of one-shot latency for small payloads, confirming that protocol choice matters. | Algorithm, barriers, staging | **I:** if current calls average 12 µs and the replacement reaches 6 µs, 1.488 ms saved, **1.142× decode**. **Zero transport gain if this is already your path.** | No lower precision. Preserve existing reduction arithmetic/rounding where required. | Zero if reusing the communicator; otherwise size only the required planes. Do not blindly instantiate large default workspaces. | ~0.5–2 KB Python. `custom_all_reduce_v2.py`, `configs/custom_all_reduce_v2.py`, `kernels/ops/communication/all_reduce.py`. [2_ranked_candidates_that_fit_your_constraints[0]] [43] [2_ranked_candidates_that_fit_your_constraints[1]] [25] |
| **2. Fuse BF16 collective + residual/norm** | Let the receive/reduction CTA immediately execute the existing row norm/residual math, preserving BF16 materialization points. For AG, assemble the row and normalize without a separate read/write pass. Omit all activation quantization. | **M:** NVIDIA’s TP8 H100 Gemma2 example reports ~3× kernel-time speedup and ~27% decode-latency improvement for single-shot AR + neighboring normalization/addition. **M:** PR47174 demonstrates smaller incremental gains over an already-custom baseline, on GB300/Rubin. | Adjacent launches, HBM round trips, boundary synchronization | **I:** if two sites/layer qualify and each saves 1–3 µs: `124×(1–3)` = 0.124–0.372 ms, **1.010–1.032× decode**. Use the actual eligible-site count. | Yes if expression, conversion points, epsilon and reduction behavior are preserved. PR bitwise claims are only against their specified references. | Existing workspace plus at most small row/output scratch | ~6–10 KB total. Reuse `norm_residual_row` and the v2 communicator. **Your replicated output projection means PR47174’s attention AR is not automatically an eligible site.** [2_ranked_candidates_that_fit_your_constraints[2]] [7] [2_ranked_candidates_that_fit_your_constraints[3]] [2] |
| **3. Eliminate producer-to-workspace staging** | First have the producer write its output into the **local symmetric buffer**. For a modifiable JIT GEMM, a later step can emit peer stores directly from its epilogue. These are different optimizations. | **M:** H200 TP4 PR50002 removes a local staging copy: at M128, fused boundary **14.7 → 11.9 µs**; larger shapes save 13–16%. **S:** Muse’s `TileEpiArPush` is a true peer-push GEMM epilogue. | Copy kernel, staging bandwidth, launch boundary | **I:** saving 1 µs at one site/layer saves 62 µs, **1.005× decode**. Two sites saving 1–3 µs give the same 1.010–1.032× range above, not an additional independent multiplier. | Direct local output is bit-preserving. Remote epilogue must preserve the producer’s normal rounding. | Usually zero incremental if the symmetric plane replaces the old output | ~1–3 KB for an output-buffer plumbing patch; ~3–8 KB for a narrow JIT epilogue. Cannot inject into opaque cuBLAS/wheel kernels. [2_ranked_candidates_that_fit_your_constraints[4]] [24] [2_ranked_candidates_that_fit_your_constraints[4]] [24] [2_ranked_candidates_that_fit_your_constraints[5]] [30] |
| **4. Remove out-of-band fence/flag handoffs using in-band readiness** | Prefer the existing tested Lamport/LL implementation. A generic alternative packs two BF16 values plus a sequence tag in one aligned 64-bit word; poll and consume that same word. See protocol below. | **M:** GB300 measurements show fences/polls can become microsecond operations under TMA traffic. **S:** v2 and TensorRT-LLM already implement in-band/sentinel protocols. No equivalent isolated H200 fence-saving measurement was found. | Release/acquire handoff, polling dependency chain | **I:** only useful if those fences are actually on your critical path. Saving 1–3 µs on all calls would give **1.021–1.066× decode**. Tagged encoding doubles traffic and can erase the saving. | Sentinel variant has payload-domain conditions; tagged 64-bit words preserve arbitrary payload bits. | For the generic tagged two-bank design: **2–4 MiB/GPU** at S64–128 KiB, plus output | ~4–8 KB if workspace/launch plumbing exists. `custom_all_reduce.cuh`, Muse `ptx.cuh`/`framework.cuh`, TRT `customAllReduceKernels.cu`. [2_ranked_candidates_that_fit_your_constraints[6]] [9] [2_ranked_candidates_that_fit_your_constraints[7]] [39] [2_ranked_candidates_that_fit_your_constraints[8]] [52] |
| **5. Low-SM multimem reduction + norm** | Use NVSwitch multimem reduction and a small communication grid; fuse row math. Unlike your rejected NCCL overlap, explicitly cap the communication footprint, initially 2–8 SMs. Tune by size. | **M:** TokenWeave uses 2–8 SMs and reports **24.64 → 17.70 µs** for AR+RMSNorm at a 1 MiB activation on 8×H100. **S:** multimem is supported on Hopper. | Larger decode shapes, memory traffic, SM contention | **I:** useful candidate at c4+; not evidence for a 2× B1 128 KiB collective. Whole gain is `eligible_calls×measured_site_saving`, not the paper’s overall throughput figure. | No quantization required. Check multimem accumulation precision explicitly. | Symmetric/multicast mappings and scratch; reuse existing planes | ~6–10 KB if mappings exist; probably outside the comfortable patch budget if they do not. [2_ranked_candidates_that_fit_your_constraints[9]] [36] [2_ranked_candidates_that_fit_your_constraints[9]] [36] [2_ranked_candidates_that_fit_your_constraints[9]] [36] |
| **6. PDL-prefetch the next JIT GEMM’s weights** | Signal launch completion from every collective CTA. Let the dependent GEMM prefetch weights before `cudaGridDependencySynchronize()`, then consume activations only after synchronization. | **M:** TensorRT-LLM’s 8×B200 optimization ladder goes **168 → 173 tok/s** when PDL is enabled after AR/norm fusion. **S:** supported from CC9.0, so Hopper qualifies. | Exposed collective time and next-kernel weight-fetch latency | **I:** a 1 µs overlap at 62 transitions saves at most 62 µs, **1.005× decode**. Benefit may be zero under resource saturation. | Yes with correct dependency handling; do not prefetch routing-dependent expert weights before routing exists. | Often no new allocation; additional live shared memory/registers can reduce occupancy | ~2–5 KB for launch/prologue changes. No wheel rebuild if the consumer is your JIT kernel. [2_ranked_candidates_that_fit_your_constraints[10]] [21] [2_ranked_candidates_that_fit_your_constraints[10]] [21] [2_ranked_candidates_that_fit_your_constraints[11]] [53] [2_ranked_candidates_that_fit_your_constraints[11]] [53] |

### Why one-shot versus two-shot is not just a naming difference

**[S]** A conventional one-shot implementation gathers every peer’s full contribution and reduces locally. Two-shot divides the operation into reduce-scatter and all-gather. The former has fewer communication phases but approximately \(7S\) outgoing payload per rank at TP8 without multicast; the latter moves approximately \(2(7/8)S\), but pays another dependent phase. vLLM and SGLang contain both approaches. [2_ranked_candidates_that_fit_your_constraints[12]] [3] [2_ranked_candidates_that_fit_your_constraints[13]] [27]

**[I]** That is why one-shot is a good small-message candidate, not a universal setting for your larger verify batches.

---

## 3. Raw measurements: what is actually comparable

### 3.1 Hopper evidence closest to the requested regime

| Measurement | Value exactly reported | Hardware / participants | Software / timing conditions | Interpretation |
|---|---:|---|---|---|
| SiFAR versus twoshot, 8 KB | **2.44 versus 5.11 µs** | **8×H200, TP8** | CUDA12.9, default clocks; repeated AR inside persistent/megakernel framework, excluding launches | **M:** strongest exact eight-H200 small-message point; outside requested 16 KB–1 MiB range. [3_raw_measurements_what_is_actually_comparable[0]] [25] [3_raw_measurements_what_is_actually_comparable[0]] [25] |
| Small-payload synchronization fraction | **32–50% oneshot; 49–62% twoshot** | H200, multiple TP configurations | SiFAR ablation | **M:** synchronization, not bulk bandwidth, is a large optimization target. [3_raw_measurements_what_is_actually_comparable[0]] [25] |
| NVSHMEM intra-node bulk put/get | **about 1.8–2.5 µs** | **Two P2P-reachable H200**, on an eight-GPU/node cluster | CUDA13.0.88, NVSHMEM3.3.9; device-initiated RMA | **M:** point-to-point RMA, **not an eight-rank collective**. [3_raw_measurements_what_is_actually_comparable[1]] [38] [3_raw_measurements_what_is_actually_comparable[1]] [38] |
| NVSHMEM intra-node scalar p/g | **1.3–2.2 µs** | Same two-H200 RMA experiment | Same | **M:** control primitive, not AR/AG latency. [3_raw_measurements_what_is_actually_comparable[1]] [38] |
| Small-message intra-node AR, up to64 KiB | **NVSHMEM device 3.8–7.1 µs; NCCL ring 4.7–8.9 µs; NCCL NVLS 5.6–5.9 µs** | H200 cluster; **collective rank count not established as eight in accessible text** | Float sum, graph capture/replay; NVSHMEM3.3.9, CUDA13.0.88; NCCL version NR | **M:** useful implementation comparison, but not a verified TP8 floor. [3_raw_measurements_what_is_actually_comparable[1]] [38] [3_raw_measurements_what_is_actually_comparable[1]] [38] |
| TokenWeave, 64 tokens, hidden8192 BF16: AR / RMSNorm / sequential / fused | **16.32 / 8.32 / 24.64 / 17.70 µs** | **8×H100 DGX**; activation size **1 MiB [I]** | vLLM0.8.5, PyTorch2.6, CUDA12.4, Triton3.2; warm-up, L2 flush, CUDA-event timing | **M:** fused is 1.39× faster than sequential, **not** faster than bare AR. [3_raw_measurements_what_is_actually_comparable[2]] [36] [3_raw_measurements_what_is_actually_comparable[2]] [36] |

**Important:** an eight-GPU node description does not establish that a particular plot used eight collective participants. I have not promoted the NVSHMEM range to an eight-rank result.

### 3.2 NCCL on an H100 NVSwitch host—but only a four-GPU slice

The following source is a transparent personal benchmark with raw artifacts, not a vendor guarantee. It explicitly says that the experiments use a **four-GPU slice of an eight-H100 NVSwitch host**. [3_raw_measurements_what_is_actually_comparable[3]] [4] [3_raw_measurements_what_is_actually_comparable[3]] [4]

| Message | Eager AR, µs | Graph AR, µs |
|---:|---:|---:|
| 16 KB | **35.5** | **19.8** |
| 32 KB | **35.2** | **21.1** |
| 64 KB | **37.8** | **19.8** |
| 128 KB | **34.2** | **20.2** |
| 256 KB | **70.0** | **19.8** |
| 512 KB | **37.2** | **19.8** |
| 1024 KB | **71.3** | **24.1** |

**[M] Conditions:** TP4, BF16, 200 timed iterations; exact NCCL version is not established by this report table. These are exploratory measurements and should not be substituted for the source’s later quiet-box run. [3_raw_measurements_what_is_actually_comparable[4]] [35]

Other measurements from the same repository:

| Conditions | Reported result |
|---|---|
| NCCL2.18.3, TP4 H100 slice | Small-message floors: **AR22.7 µs; AG16.8 µs; RS21.4 µs** |
| Controlled quiet-box rerun, same TP4 slice | Graph AR approximately **12–15 µs at ≤64 KB**, versus approximately22 µs eager |
| Same-hardware version comparison | Small-message floor **23.3 µs, NCCL2.18.3** versus **25.1 µs, NCCL2.29.2**; source notes session caveats |

These are **M**, with conditions and caveats in the source. They show why “NCCL latency” cannot be quoted without graph mode, version and benchmark provenance. They are **not measurements of NCCL2.30 TP8 on H200**. [3_raw_measurements_what_is_actually_comparable[3]] [4] [3_raw_measurements_what_is_actually_comparable[3]] [4]

### 3.3 Blackwell, B200 and GB200 evidence

| Measurement | Reported result | Hardware / software / conditions |
|---|---:|---|
| LLBuffer small-message AR versus NCCL ring | **2.37 versus 11.0 µs** | **4×GB200**, research implementation; not TP8/Hopper. [3_raw_measurements_what_is_actually_comparable[5]] [3] |
| L2 round trip / remote store | **0.306 / 0.792 µs** | **Two GB200**; derived speed-of-light model **1.404 µs**, not a measured eight-rank collective. [3_raw_measurements_what_is_actually_comparable[5]] [3] |
| LLBuffer LLM ITL improvement | **9–11% TP8**, **7–13% TP4** | GB200 NVL72 evaluation; not the requested Hopper MoE per-layer breakdown. [3_raw_measurements_what_is_actually_comparable[5]] [3] |
| TensorRT-LLM fusion → PDL throughput ladder | **168 → 173 tok/s** | **8×B200, TP8EP2**, DeepSeek-R1 latency optimization. Does not isolate bare AR latency. [3_raw_measurements_what_is_actually_comparable[6]] [21] [3_raw_measurements_what_is_actually_comparable[6]] [21] |
| TensorRT-LLM MultiShot versus ring | **“up to3x”** | Vendor statement: two communication steps rather than `2N−2`, using NVSwitch multicast. No exact eight-H200 64/128 KB point in accessible text. [3_raw_measurements_what_is_actually_comparable[7]] [18] |
| Muse complete decode step | **12.9 → 5.9 ms** | **8×GB300**; baseline draft1.16ms/verify10.9ms versus0.44/5.3ms; 1450→97kernels. Different draft/verify configuration from yours. [3_raw_measurements_what_is_actually_comparable[8]] [9] |
| Muse end-to-end throughput | **up to1109 tok/s; 2.1×** | **8×GB300, batch1, greedy, DFlash2 token tree**, same acceptance baseline; repository says faster of two runs. Not an isolated communication result. [3_raw_measurements_what_is_actually_comparable[9]] [5] |

I found no sufficiently specified, exact **B200 eight-rank 16 KB–1 MiB AR/AG latency table** to reproduce here.

### 3.4 TensorRT-LLM one-sided all-to-all: useful, but not a low-microsecond AR result

**[M] GB200 NVL72, EP8, DeepSeek-V3 profile:** hidden7168, top8, 256 experts, BF16 dispatch/combine. TensorRT-LLM documentation is generated from commit **`9e334fb`**; CUDA version NR. [3_raw_measurements_what_is_actually_comparable[10]] [23] [3_raw_measurements_what_is_actually_comparable[10]] [23]

| Batch size | Dispatch, µs | Combine, µs |
|---:|---:|---:|
| 1 | **18.9** | **31.0** |
| 2 | **18.4** | **31.1** |
| 4 | **18.1** | **31.4** |
| 8 | **17.6** | **31.4** |
| 16 | **18.5** | **32.6** |
| 32 | **18.2** | **32.7** |
| 64 | **22.3** | **34.1** |
| 2048 | **311.8** | **322.6** |

These are MoE communication operations, not equal-sized all-reduce/all-gather tests. Dispatch pushes into peer symmetric buffers; combine pulls outputs back. **The documented protocol still uses release/acquire synchronization around flag polling. “One-sided” does not mean “fence-free.”** [3_raw_measurements_what_is_actually_comparable[10]] [23] [3_raw_measurements_what_is_actually_comparable[10]] [23]

Reproducer: `tests/microbenchmarks/bench_moe_comm.py --backend NVLINK_ONE_SIDED --profile deepseek_v3 --perfect_router`. The source explicitly says this benchmark is **not shipped in the wheel/container**. [3_raw_measurements_what_is_actually_comparable[10]] [23]

---

## 4. Requested SGLang PRs: what they do and whether they help SM90 BF16 decode

### PR47174 — all-reduce + Muse norm/residual boundary

**[S]** Adds fused one-shot/two-shot push AR plus the Muse boundary operations, refactors row helpers, and allows the decoder to skip the separate `o_proj` all-reduce when that fused path applies. The described one-shot rule is `num_tokens × world_size <=128`. Multicast push is part of the proposal. The retrieved snapshot was open. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[0]] [2]

**[M] These numbers are for `o_proj GEMM → boundary → pre-expert GEMM`, not bare all-reduce:**

| M | GB300 TP8 main → PR, µs | SM107 TP8 main → PR, µs |
|---:|---:|---:|
| 8 | **19.65 → 16.90** | **21.67 → 20.66** |
| 16 | **21.36 → 19.26** | **23.38 → 22.08** |
| 32 | **22.27 → 21.69** | **26.78 → 26.34** |
| 64 | **26.41 → 25.34** | **32.22 → 31.08** |

The benchmark chains 62 layers with distinct weights. **SM107 is the source’s Vera Rubin target; GB300 is Blackwell. Neither is Hopper.** The accuracy statement is bitwise equivalence to the specified **push AR + fused norm/residual reference at the same launch shape**, not to arbitrary NCCL execution. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[0]] [2] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[0]] [2] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[1]] [6]

**For you [I]:** reuse its fusion structure and row helpers, but do not claim the PR runs on SM90 unchanged. More importantly, your output projection is already replicated with a head-output all-to-all: **do not restore an attention-output AR just to use this fusion**.

### PR47517 — all-gather + pre-expert norm + FP4 activation preparation

**[S]** Multicast-pushes the local pooler slice, polls Lamport readiness by small blocks, then performs RMSNorm and **static NVFP4 activation quantization**. It passes a prepared quantized tuple to the expert path. The described eligibility is SM103/SM107, not SM90. Retrieved snapshot: open. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[1]] [6]

| M | GB300 TP8 unfused → fused, µs | SM107 TP8 unfused → fused, µs |
|---:|---:|---:|
| 8 | **4.46 → 3.35** | **9.68 → 7.36** |
| 16 | **4.55 → 3.45** | **8.73 → 7.88** |
| 32 | **4.78 → 3.59** | **9.70 → 8.59** |
| 64 | **5.54 → 4.05** | **9.54 → 9.15** |

**[M/S]** The gain only becomes exposed when the pooler/main stream gates the experts. If routing finishes last, this optimization does not advance expert execution. Its bitwise claim is against an **already FP4-quantizing** baseline. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[1]] [6] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[1]] [6] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[1]] [6]

**For you [I]:** the AG+norm scheduling pattern is relevant; its activation-quantizing implementation is disallowed. A BF16-only port requires new validation and tuning.

### PR48563 — Hopper multimem fusion, but extend-only and not BF16-only

**[S]** This merged PR is explicitly an **SM90** path. It reads reduced values using `multimem.ld_reduce`, fuses the Gemma4 epilogue, and uses multicast output. However, its guarded path is for **extend batches**, with block-FP8 weight-related processing and a quantizing epilogue. It is enabled through an environment variable in the PR, which you cannot use unchanged. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[2]] [8]

**[M] H200, hidden5376, graph-captured boundary; stock AR plus epilogue versus fused boundary including staging:**

| Tokens | TP8 stock, µs | TP8 fused, µs |
|---:|---:|---:|
| 128 | **24.3** | **15.2** |
| 512 | **48.2** | **30.3** |
| 2048 | **189.0** | **91.1** |
| 8192 | **561.0** | **331.4** |

Its serving experiment uses SGLangv0.5.22 plus the patch on H200. The source says **decode is not on the fused path**. Reported throughput/TPOT gains therefore cannot be credited to a decode collective improvement. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[2]] [8] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[2]] [8]

### Follow-up PR50002 — direct **local** symmetric-buffer output

This is the cleanest source for the staging-copy opportunity. **[S]** The GEMM writes into the buffer consumed by the fused site; this is not itself a remote peer-write epilogue. End-to-end results were pending in the retrieved PR. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[3]] [24] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[3]] [24] [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[3]] [24]

**[M] H200 TP4, hidden5376, CUDA graph:**

| Tokens | Stock, µs | Fused with copy, µs | Fused without copy, µs |
|---:|---:|---:|---:|
| 128 | **22.4** | **14.7** | **11.9** |
| 512 | **45.6** | **30.1** | **25.4** |
| 1024 | **79.7** | **50.9** | **44.0** |
| 2048 | **157.4** | **96.2** | **82.3** |
| 4096 | **302.5** | **182.6** | **157.7** |
| 8192 | **571.1** | **352.8** | **308.4** |

Do not apply these absolute savings to eight-row decode: even the smallest row here is 128 tokens. [4_requested_sglang_prs_what_they_do_and_whether_they_help_sm90_bf16_decode[3]] [24]

---

## 5. Launch, handshake, transport, fences and polling: the available breakdown

There is **no verified additive H200 TP8 breakdown** covering all these terms. The following is the evidence that can be separated without inventing numbers.

| Term | Measurement / fact | What it does and does not establish |
|---|---|---|
| Launch/dispatch | H100 TP4 quiet-box graph floor ~12–15 µs versus ~22 µs eager | **M:** graph/eager difference includes dispatch/jitter effects; it is not an isolated kernel-launch measurement. You already use graphs. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[0]] [4] |
| Collective barriers | GB200 study: **more than1 µs per barrier**; many AR implementations need two | **M:** explains a large fixed cost, but not a measured H200 constant. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[1]] [3] |
| Transport primitives | Two GB200: L2 RTT **0.306 µs**, remote store **0.792 µs** | **M:** cannot substitute for eight-H200 NVSwitch round trip. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[1]] [3] |
| GPU-scope acquire polling | Muse GB300: **141–145 ns** per poll; **1.0–2.6 µs** while bulk TMA loads are in flight | **M:** interference matters; polling cost is not fixed. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[2]] [9] |
| Cross-GPU flag | Muse GB300: **about1.9 µs** one-way between GPUs in the same node | **M:** flag handoff, not whole AR. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[2]] [9] |
| Fence | Muse GB300: system releases compiled to `MEMBAR.ALL.SYS`; **GPU-wide** fence **0.4 µs idle**, **3.6–4.0 µs with TMA** | **M:** compiler/build-specific observation; no corresponding isolated Hopper number was verified. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[2]] [9] |
| H200 synchronization share | **32–50% oneshot; 49–62% twoshot**, small messages | **M:** useful Hopper ablation, not a complete instruction-by-instruction decomposition. [5_launch_handshake_transport_fences_and_polling_the_available_breakdown[3]] [25] |

**[I] Do not add these rows:** they are different architectures, protocols and workload conditions, and several overlap causally.

---

## 6. When synchronization without fences is correct

### 6.1 The PTX facts

The relevant primary specification is the PTX memory model.

1. **[S] `.relaxed` memory instructions are “strong operations.”** “Relaxed” does not mean “an arbitrary incoherent read.” It means they do not provide release/acquire ordering of other memory locations. [6_when_synchronization_without_fences_is_correct[0]] [16]
2. **[S] Conflicting operations can be morally strong when their scopes include the participants, they use the same proxy, and the scalar accesses completely overlap.** Such accesses have single-copy atomicity. Cross-device participants require system scope. [6_when_synchronization_without_fences_is_correct[0]] [16] [6_when_synchronization_without_fences_is_correct[0]] [16]
3. **[S] A vector operation is modeled as scalar component operations in unspecified order.** A `v4.u32` load/store is not a 128-bit atomic transaction for purposes of this proof. [6_when_synchronization_without_fences_is_correct[0]] [16] [6_when_synchronization_without_fences_is_correct[0]] [16]
4. **[S] A release/acquire pattern publishes and orders other memory accesses.** That is precisely what a relaxed data-word protocol avoids needing for its payload—not something relaxed flags magically reproduce. [6_when_synchronization_without_fences_is_correct[0]] [16] [6_when_synchronization_without_fences_is_correct[0]] [16] [6_when_synchronization_without_fences_is_correct[0]] [16] [6_when_synchronization_without_fences_is_correct[0]] [16]
5. **[S] Mixed-size overlapping races are a separate hazard.** Do not write a 32-bit packet and poll overlapping 16-bit memory locations and assume the same proof. Load the matching 32-bit word, then inspect its BF16 halves in registers. [6_when_synchronization_without_fences_is_correct[0]] [16]

### 6.2 Correct sentinel pattern

**[I, derived from those rules and the implementations]:**

```text
initial slot = EMPTY
producer: matching-width st.relaxed.sys(payload_word)
consumer:
    word = matching-width ld.relaxed.sys(slot)
    repeat until every scalar payload component is non-empty
    consume the values from those successful loads
```

There is no separate “ready” variable whose observation must publish another location. **The observed data is the ready indication.** If a packet has four scalar words, all four must pass the test; do not infer readiness of the other three from one word.

This pattern is not equivalent to:

```text
store(payload)
st.relaxed.sys(flag, READY)     // insufficient publication protocol
```

A consumer’s relaxed poll of that flag does not establish visibility/order for unrelated payload stores.

### 6.3 What Muse and TensorRT-LLM actually implement

- **[S] Muse BF16 gathers:** empty is `0xFFFF`; the reader polls every BF16 half of the loaded packet. This is safe only under the stated payload invariant that producers never emit that sentinel. [6_when_synchronization_without_fences_is_correct[1]] [9] [6_when_synchronization_without_fences_is_correct[2]] [29]
- **[S] Muse AR:** empty is positive zero, and producers rewrite real `+0` to `−0`. The source documents this “marker law.” [6_when_synchronization_without_fences_is_correct[1]] [9] [6_when_synchronization_without_fences_is_correct[2]] [29]
- **[S] TensorRT-LLM:** contains Lamport-style one-shot AR+norm, a negative-zero sentinel implementation, and rotating/triple-buffer workspace management. It also retains conventional release/acquire flag barriers for other paths. [6_when_synchronization_without_fences_is_correct[3]] [52] [6_when_synchronization_without_fences_is_correct[3]] [52]
- **[S] Muse does not eliminate every fence:** buffer reuse still needs a fence, reported as one per layer off the critical path; expert buffers alternate between copies. Its internal counter protocols also retain release/acquire operations where needed. [6_when_synchronization_without_fences_is_correct[1]] [9] [6_when_synchronization_without_fences_is_correct[4]] [31]

**Losslessness qualification:** changing `+0` to `−0` preserves ordinary numerical value but not arbitrary bit patterns, and signed zero can affect some downstream operations. A NaN sentinel requires a proven NaN/payload invariant. Neither is an unconditional bit-transparent transport for arbitrary BF16 words.

### 6.4 Lamport counters and sequence-numbered buffers are not interchangeable

| Scheme | What it solves | What it does not solve |
|---|---|---|
| Data sentinel | Readiness of that payload location | Sentinel collisions; buffer reuse |
| Separate monotonic sequence counter | Stale-round/ABA identification | Publication of unrelated payload without release/acquire |
| Payload+sequence in one atomic-width word | Readiness and round identity of that word | Reuse/overwrite before the reader consumes it |
| Double/triple buffering | Separates some producer and consumer lifetimes | Arbitrary rank skew, overlapping communicator use, or incorrect epochs |

The GB200 low-latency communication paper explicitly discusses LL data/flag encoding, sentinel reset drawbacks, double buffering and restrictions on reciprocal communication patterns. A general ring or arbitrary in-flight schedule may still need synchronization. [6_when_synchronization_without_fences_is_correct[5]] [3] [6_when_synchronization_without_fences_is_correct[5]] [3]

### 6.5 Why I would not choose SiFAR as your first production patch

**[S]** SiFAR speculatively reduces payload and validation flags together and retries if validation fails. Its correctness discussion includes a **relative-progress monotonicity assumption**: a delayed consumer must not read old payload and then a newer validation flag after the producer catches up. The authors report no mismatch across100,000 decode iterations, but explicitly discuss the assumption. [6_when_synchronization_without_fences_is_correct[6]] [25] [6_when_synchronization_without_fences_is_correct[6]] [25] [6_when_synchronization_without_fences_is_correct[6]] [25]

**[I]** That is compelling research, but not the simplest unconditional protocol for your “lossless under serving conditions” requirement. Injected delays, PDL, other streams and variable expert work are exactly where I would demand a stronger proof before deployment.

---

## 7. Producer epilogues and PDL on Hopper

### Producer output: local symmetric storage first, remote stores second

**[S]** Muse’s `postattn.cuh::TileEpiArPush` performs the push half directly in the `o_proj` tile epilogue: encode/mark and store, without spinning. That is a real example of a GEMM writing directly into peer communication storage. [7_producer_epilogues_and_pdl_on_hopper[0]] [30]

For your patch:

1. **[I] First remove only the local staging copy.** Plumb an `out=`/output pointer into a modifiable producer and point it at the communicator’s local plane.
2. **[I] Then consider peer stores in a JIT epilogue**, where you control the producer. Preserve the original output conversion and make ownership of every destination slot unambiguous.
3. **[I] Do not attempt this inside your existing cuBLAS QKV/output GEMMs or an opaque extension wheel without a supported output-buffer interface.** Replacing a fast producer solely to gain epilogue access can lose more than the copy saved.

### PDL details that matter

**[S]** CUDA supports PDL from compute capability9.0. Every primary CTA must reach `cudaTriggerProgrammaticLaunchCompletion()`. A dependent secondary may launch before primary writes are visible, so it must call `cudaGridDependencySynchronize()` before consuming those dependent writes, unless a separate correct fine-grained protocol covers them. CUDA graphs need programmatic dependency edges/launch configuration, not just an ordinary stream dependency. [7_producer_epilogues_and_pdl_on_hopper[1]] [53] [7_producer_epilogues_and_pdl_on_hopper[1]] [53]

A safe consumer structure is:

```cpp
prefetch_weights_only();          // independent of incoming activation
cudaGridDependencySynchronize();
load_activation_and_compute();
```

**[S]** TensorRT-LLM blog1 describes prefetching `Fuse_A_GEMM` weights into shared memory while one-shot AR runs. Blog14 follows the launch/dependency pattern and links PR7977. Its A2A-fusion discussion follows through to PR6973 and packs multiple fields into aligned communication payloads. [7_producer_epilogues_and_pdl_on_hopper[2]] [21] [7_producer_epilogues_and_pdl_on_hopper[3]] [1] [7_producer_epilogues_and_pdl_on_hopper[3]] [1] [7_producer_epilogues_and_pdl_on_hopper[4]] [22] [7_producer_epilogues_and_pdl_on_hopper[5]] [19]

**[I] For Hopper:** use launch attributes and JIT source changes rather than the blogs’ environment-variable switches. Benchmark this last: with your power-capped GPUs and existing producer/consumer specialization, extra live shared memory or memory requests can offset overlap.

**[S] PDL concurrency is opportunistic.** CUDA explicitly warns that relying on concurrent residency can deadlock. Do not make primary progress depend on a secondary that is not guaranteed to be scheduled. [7_producer_epilogues_and_pdl_on_hopper[1]] [53]

---

## 8. Can algebra reduce four collectives to two?

**Short answer: I found no published, drop-in, lossless transformation that does that for this serial Muse layer under your memory and patch constraints.**

| Proposal | Exactness argument | Why it does or does not apply |
|---|---|---|
| Defer a reduction through a linear map | In real arithmetic, `W(Σxᵣ)=ΣW(xᵣ)` | **I:** can move a reduction or reduce its payload dimension. Does not automatically remove it; every rank needs the relevant weights. BF16 intermediate rounding also changes when distributing the map, beyond merely reordering an existing sum. |
| Move expert-output reduction across the unpooler | Same linear identity if there is genuinely no intervening nonlinear operation | **I:** potentially moves an8192-wide reduction to4096-wide, depending on the actual layout. It does not erase the dependency; inspect norm/quantization/conversion boundaries. No matching published small patch was verified for your exact implementation. |
| Merge attention-output and MoE-output reductions | Works for independent parallel branches whose outputs are simply added | **I:** your MoE input depends on the attention-updated, normalized residual and routing. The branches are serial, so their reductions cannot generally be combined. Your attention output is also already replicated. |
| Sequence parallelism | Factor AR into RS+AG and move token-local work between them | **S/I:** redistributes work/bytes; generally does not reduce launch count. You already use its prefill benefit. |
| Helix | Combine partial attention outputs using each partition’s log-sum-exp; exchange fragments with a head-axis A2A | **S:** preserves mathematical attention behavior, realigns for TP, and has communication independent of KV length. It is a KV/attention parallelism redesign, not a blanket elimination of MoE/norm dependencies. [8_can_algebra_reduce_four_collectives_to_two[0]] [42] |
| Kraken | Independent layer shards allow one AR rather than two | **S:** changes the architecture and requires pretraining from scratch; not allowed. [8_can_algebra_reduce_four_collectives_to_two[1]] [32] [8_can_algebra_reduce_four_collectives_to_two[1]] [32] |
| CAAT-Net | Partial-channel synchronization | **S:** deliberately changes the model architecture and training/inference synchronization contract; not an exact transformation of your checkpoint. [8_can_algebra_reduce_four_collectives_to_two[2]] [34] [8_can_algebra_reduce_four_collectives_to_two[2]] [34] [8_can_algebra_reduce_four_collectives_to_two[2]] [34] |

For Helix, the exact real-arithmetic combination is:

\[
L=\operatorname{logsumexp}_r L_r,\qquad
O=\sum_r e^{L_r-L}O_r.
\]

**[I]** Floating-point evaluation order changes, but there is no approximate attention formula. Nonetheless, Helix’s batch-wise overlap and KV repartitioning exceed the small communication-boundary patch you requested, and parts overlap your existing head-output all-to-all design.

RMSNorm, router top-k and SwiGLU are the key barriers to naïve linearity arguments. For example, `RMSNorm(Σxᵣ)` cannot be obtained by summing independently normalized `xᵣ`.

---

## 9. Published communication share for small-batch TP8 MoE on Hopper

**I did not find a verified per-layer communication-share measurement matching TP8, MoE, batch1–8 and Hopper.** The closest evidence is:

| Source | Actual result | Why it is not the requested measurement |
|---|---|---|
| NVIDIA JAX/XLA example | **M:** AR accounts for **~23% of end-to-end decode latency**, Gemma2 TP8 on8×H100; fused kernel ~3× faster and decode ~27% better | Dense model, whole-decode share, batch detail not established here. The source writes payload “~30 KB/s,” an apparent unit problem; I have not silently converted it into a precise message-size result. [9_published_communication_share_for_small_batch_tp8_moe_on_hopper[0]] [7] [9_published_communication_share_for_small_batch_tp8_moe_on_hopper[0]] [7] |
| SiFAR | **M:** TP8 throughput **+13.1% for Qwen3.5-397B-17B**, **+18.6% for Llama3.1-8B** | H200 and a MoE result, but throughput improvement is not a per-layer communication fraction; persistent-kernel setting. [9_published_communication_share_for_small_batch_tp8_moe_on_hopper[1]] [25] [9_published_communication_share_for_small_batch_tp8_moe_on_hopper[1]] [25] |
| Muse megakernel | **M:** verify **10.9→5.3ms** | Correct model family, but GB300 and many simultaneous changes; cannot attribute the difference to communication. [9_published_communication_share_for_small_batch_tp8_moe_on_hopper[2]] [9] |

Your estimated **16.7–41.7%** communication share of a12ms verify is therefore **[I] plausible but unverified**, not a number that can be confirmed from an equivalent published MoE trace.

---

## 10. Smallest design I would implement

### Recommended patch: reuse transport, fuse a BF16 boundary

**[I] Scope: approximately6–10 KB of new CUDA/Python source, existing communicator storage, decode-only dispatch.**

1. Log the four actual collective sites: operation, input/output bytes, selected algorithm, staging copy, and following row operation. Reconcile this with your already-replicated attention output.
2. For the smallest eligible AR/AG, reuse the **H200-tuned v2 one-shot protocol and its epoch machinery**.
3. Add one narrow JIT entry that returns the same BF16 residual/norm outputs as the unfused path.
4. Initially use one CTA per complete row at the eight-row B1 shape; tune a small grid rather than occupying the whole GPU.
5. Preserve the existing row helper’s FP32 arithmetic, BF16 conversions, norm epsilon and residual representation. Do not replace exp, add activation quantization, or silently change FMA/conversion behavior.
6. If the producer supports caller-owned output, write into the local communication plane and skip staging.
7. Keep prefill and unsupported shapes on the original path; do not reduce KV capacity to fund this patch.

Conceptual kernel:

```cpp
// Schematic: reuse the existing communicator's protocol, not a new flag scheme.
collective_bf16_boundary(comm, partial, residual, gamma, out, epoch) {
    publish_my_row_using_existing_v2_protocol(partial, epoch);

    // Poll all required scalar words; keep successfully loaded values.
    fragments = consume_ready_peer_rows(comm, epoch);
    x = same_reduction_order_and_rounding_as_reference(fragments);

    // Includes the same BF16 materialization points as the separate kernels.
    existing_residual_norm_row_math(x, residual, gamma, out);
    finish_existing_epoch_protocol(comm, epoch);
}
```

For AG, omit the reduction and place each source slice in its exact destination before the row math. Do not assume one received packet makes the whole row ready.

### If arbitrary payload bits must survive: a fence-free tagged variant

**[I] This is a protocol design, not a benchmarked result.** It avoids the signed-zero/NaN sentinel restrictions:

```text
aligned 64-bit slot = [32-bit epoch | 32-bit payload = two BF16 values]
producer: st.relaxed.sys.global.u64(slot, pack(epoch, payload))
consumer: repeatedly ld.relaxed.sys.global.u64(slot)
          accept only if tag == expected_epoch
          consume payload from that same loaded 64-bit word
```

Use the same scalar access width and generic memory proxy at both ends. This relies on the PTX single-copy-atomicity conditions above, not on a128-bit vector atomicity assumption.

A two-bank layout is:

```text
plane[epoch & 1][source_rank][word_index]
```

A reuse proof is available for a **strictly ordered, reciprocal all-peer round protocol**:

- Rank A cannot start round `e+2` until it finishes `e+1`.
- Finishing `e+1` requires B’s publication for `e+1`.
- B publishes `e+1` only after finishing `e`, including consumption of A’s round-e data.
- Therefore A cannot overwrite its round-e bank before B has consumed it.

**This proof does not cover two overlapping streams, arbitrary hierarchical/ring schedules, or an early PDL producer advancing independently.** Those need separate storage or acknowledgments. Advance epochs on device for every graph replay; initialize invalid tags, handle wrap/quiescence, and bound spin loops with a diagnostic record.

Memory per GPU for full replicated contributions:

\[
2\text{ banks}\times8\text{ sources}\times2\text{ encoding}\times S=32S,
\]

or **2 MiB at64 KiB; 4 MiB at128 KiB**, plus outputs.

There is a price: unicast outgoing traffic becomes \(14S\). At your bulk350GB/s rate, serialization alone would be approximately **2.62 µs at64 KiB** and **5.24 µs at128 KiB**, before launch, polling or reduction. These are **[I] illustrative bulk-rate estimates, not measured small-message floors**. Thus the tagged version is a correctness option, not a credible claim of a2µs128KiB collective.

### What “halve latency” means for this design

- **[I] If the measured current graph boundary is12–16µs**, a **6–8µs engineering target** is reasonable to test using existing one-shot transport, no staging, and fused row math.
- **[I] If the current transport already takes5–6µs**, the available evidence does not support promising another2× from a≤10KB patch at128KiB.
- **[I] The minimum-risk first implementation is the BF16 fusion around an existing tested protocol—not a new multicast allocator, full megakernel, or speculative-validation transport.**

---

## 11. Negative results, hangs and traps

| Issue | Published result / failure | Consequence for your patch |
|---|---|---|
| Concurrent custom collectives on one communicator | **M:** SGLang issue31117 reproduces a permanent hang with two overlapping custom ARs on the same communicator, including ordinary CUDA streams. Analysis identifies epoch races/lost updates and buffer reuse; both push and pull paths are implicated. Reproducer uses2×A100 and a development build, not proof your exact version remains affected. [11_negative_results_hangs_and_traps[0]] [37] [11_negative_results_hangs_and_traps[0]] [37] | Serialize use of a communicator, or allocate independent communicator state/workspaces. Do not assume CUDA graph capture prevents overlap. Add bounded polling. |
| Sentinel comparisons and special values | **M/S:** FlashInfer issue3053 reports MNNVL piecewise-graph replay hangs onGB200. The thread records a bitwise-sentinel comparison fix, PR3304; earlier multicast-allocation theories should not be treated as established root cause. [11_negative_results_hangs_and_traps[1]] [33] [11_negative_results_hangs_and_traps[1]] [33] [11_negative_results_hangs_and_traps[1]] [33] | Compare sentinel bits, test subnormals/signed zeros/NaNs, alternate graph shapes, and stress replay. |
| Epoch counters alone | **I/PTX:** a counter detects a round but does not order unrelated payload | Keep release/acquire for separate flags, or atomically encode tag and payload together. |
| Multimem precision | **S:** default intermediate reduction precision follows the specified type; optional accumulation-precision forms exist. [11_negative_results_hangs_and_traps[2]] [16] | Do not assume BF16 multimem reduction automatically reproduces FP32 accumulation. Match the reference semantics. |
| Multicast addresses/proxies | **S:** multimem addresses must be accessed with the permitted multimem operations; generic/async proxy handoffs have separate rules. [11_negative_results_hangs_and_traps[2]] [16] [11_negative_results_hangs_and_traps[3]] [31] | Do not cast a multicast VA to an ordinary pointer and use arbitrary generic loads/stores. |
| PDL residency | **S:** concurrent execution is opportunistic, and reliance on it can deadlock. [11_negative_results_hangs_and_traps[4]] [53] | Independent prefetch is fine; circular producer/consumer residency dependencies are not. |
| Router is the critical stream | **S/M:** PR47517 gives no exposed saving when routing finishes after the pooler branch. [11_negative_results_hangs_and_traps[5]] [6] | Measure expert-start advancement, not just the faster AG kernel. |
| NCCL upgrade assumption | **M:** the H100 TP4 source measured a slower small-message floor with2.29.2 than its2.18.3 reference, with session caveats. [11_negative_results_hangs_and_traps[6]] [4] | Do not infer your2.30 result from an older version or from version number alone. |
| PCIe results mistaken for NVSwitch | **M:** a forced vLLM2-stage test on4×RTX4090 reported custom/NCCL **11.38/10.66µs at16KB**, **13.97/13.96 at64KB**, **17.50/21.77 at128KB**. Maintainer discussion explains topology sensitivity. [11_negative_results_hangs_and_traps[7]] [26] [11_negative_results_hangs_and_traps[7]] [26] | These are not Hopper latency-floor measurements. |
| Copy-free output mistaken for peer-write fusion | **S:** PR50002 removes a local copy; Muse’s epilogue emits peer stores | Treat these as separate implementation steps and benchmark each. |
| “Bitwise tested” mistaken for your lossless condition | **S:** PR47517 compares against an activation-quantizing reference; PR48563 is not a BF16 decode path | Reuse mechanisms, not their eligibility or accuracy conclusions unchanged. |

### Chinese-language evidence checked

- **[S/M]** The Chinese vLLM custom-AR engineering analysis explains one-stage/two-stage tradeoffs and links through to original vLLM PR2192 and PTX/cache discussion PR8558. Its measurements are **4×RTX4090 PCIe**, with a reported one-stage advantage below approximately48KB and two-stage bandwidth around21–22GB/s versus26GB/s P2P. Useful topology analysis; not an H100/H200 floor. [11_negative_results_hangs_and_traps[8]] [50] [11_negative_results_hangs_and_traps[8]] [50] [11_negative_results_hangs_and_traps[8]] [50]
- **[M]** Alibaba’s H20 deployment article reports, on two eight-H20 nodes, **95.1→52.9ms TPOT** when enabling eRDMA in one test; another SGLang test reports **22.4ms TPOT forTP16 versus188.3ms forPP2+TP8** at low concurrency. These are end-to-end, inter-node results with different parallelism—not isolated intra-node NVSwitch collective timings. [11_negative_results_hangs_and_traps[9]] [49] [11_negative_results_hangs_and_traps[9]] [49]
- **[S/M]** FlexLink’s Chinese overview points to the primary paper’s H800 multipath bandwidth work. The paper evaluates32MB-and-larger collectives and uses roughly500Python plus3500C++/CUDA lines. It does not solve your64–128KB latency problem within the patch budget. [11_negative_results_hangs_and_traps[10]] [10] [11_negative_results_hangs_and_traps[11]] [11] [11_negative_results_hangs_and_traps[11]] [11]

---

## 12. A small real-node experiment that resolves the remaining uncertainty

**[I] One short benchmark suite can distinguish whether you have an algorithm problem or are already near the practical floor.** No environment-variable changes are needed.

Run, in order:

1. Current implementation, with selected algorithm and staging recorded.
2. Forced eligible v2 one-shot push via a Python selector patch.
3. The BF16 fused boundary.
4. Producer direct-local output.
5. PDL prefetch, last.

For each, measure:

- The **maximum-rank elapsed time** of a graph containing the actual248-call pattern, and the whole verify step.
- Sizes16/32/64/128/256/512KiB/1MiB, with explicit AR/AG size conventions.
- Actual c1/c4/c16/c32 shapes rather than extrapolating B1.
- Per-rank local timestamps for entry, publication, first ready word, last ready word and exit. **Do not subtract unsynchronized timestamps from different GPUs.**

Correctness stress should include many graph replays, alternating supported shapes, delayed ranks, zero/subnormal/special-bit inputs, and a bounded two-stream negative test.

Your local H100 can validate generated SASS, norm/conversion equivalence, and fence behavior with/without outstanding TMA. It cannot establish an eight-H200 NVLink floor.

---

## 13. What I could not access or verify

1. **No exact public matrix** for eight-H200, NCCL2.30/CUDA13, graph-captured16KB–1MiB AR and AG across all requested implementations.
2. No independently specified eight-Hopper AG latency series for custom v2, TensorRT-LLM and NVSHMEM covering the full range.
3. The NVSHMEM paper’s accessible text does not establish eight participants for the quoted collective range; its RMA experiment explicitly uses two H200.
4. GB200 eight-rank plots were available as figures, but I have not invented exact values by unaudited digitization.
5. PR47174’s GitHub files view failed to load fully. Its body, reported results, paths and test descriptions were accessible; a complete SM90 port audit was not. [13_what_i_could_not_access_or_verify[0]] [45]
6. Inspected SGLang main-branch selection/configuration is not verified against your exact installed0.5.23 build.
7. No full isolated H200 launch/barrier/RTT/fence/poll decomposition was found. The Muse fence microbenchmarks are GB300 measurements.
8. No matching published TP8MoE, batch1–8, Hopper **per-layer communication share** was verified.
9. No real-node experiment or end-to-end losslessness test of the proposed port was performed here. The6–10KB estimate is an implementation estimate, not a completed patch.

---

## Source and code index

### SGLang / vLLM

- SGLang v2 communicator
- H200-tuned configuration
- JIT all-reduce API
- Pinned JIT transport implementation
- PR47174: `muse_spark/all_reduce_norm_residual.cuh`, `all_gather_norm_residual.cuh`, `norm_residual.cuh`
- PR47517: `muse_spark/all_gather_norm_fp4_quant.cuh`, `muse_spark_all_gather.py`
- PR48563: `gemma4/comm/ar_fusion.cuh`, `gemma4_ar_fusion.py`
- PR50002: `partial_out`, `_stage`, `apply_weights_into`
- vLLM AR kernels

### Protocols, measurements and CUDA

- SiFAR paper
- NVSHMEM analysis and measurements
- TokenWeave paper / implementation
- Low-latency GB200 communication paper
- H100 benchmark repository
- NVIDIA H100 JAX/XLA fusion example
- PTX ISA
- CUDA PDL documentation

### TensorRT-LLM / Muse

- TRT custom AR kernels: `lamport_style_one_shot_all_reduce_norm_kernel`, `Reducer`, rotating buffers
- TRT communication kernels: `allReduceFusionKernels.cu`, `allReduceWorkspace.cu`
- TRT blog1: B200 latency
- TRT blog14: PDL / EP scaling → PR7977, PR6973
- TRT one-sided A2A blog
- Muse megakernel repository: `sgl_muse_mega/muse_spark/sm103/kernels/{ptx,framework,postattn}.cuh`
- Muse engineering article

## Recommendation

**Measure the existing dispatch first, then implement one BF16 fused boundary on the H200-tuned v2 one-shot path, with direct local symmetric-buffer output where the producer permits it.** This is the smallest credible route to halving an unoptimized12–16µs boundary while respecting your memory, source-size, wheel and precision constraints.

The honest target is **roughly6–8µs for the first experiment, not a claimed universal H200 floor**. If your current boundary is already5–6µs, focus on eliminating adjacent launches/staging and hiding the next independent weight fetch; the sources do not support promising another2× transport improvement at128KiB.

## References

1. *Scaling Expert Parallelism in TensorRT LLM (Part 3: Pushing the Performance Boundary) — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog14_Scaling_Expert_Parallelism_in_TensorRT-LLM_part3.html
2. [[Perf] [NVIDIA] muse-spark-open: Fuse all-reduce + Norm by wookjeHan · Pull Request #47174 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/47174)
3. *Every 𝜇⁢𝑠 Matters: Achieving Near Speed-of-Light Latency in GPU Collectives*. https://arxiv.org/html/2607.16100
4. *GitHub - waynehacking8/nccl-collectives-bench: NCCL collective benchmarks on an 8×H100 NVSwitch host — busbw vs link budget, NVLS/Ring/Tree, small-message latency floors (eager vs CUDA Graph vs symmetric memory), and the TP-decode comms ceiling they imply. Includes a quiet-box rerun methodology for attribution. · GitHub*. https://github.com/waynehacking8/nccl-collectives-bench
5. *GitHub - facebookresearch/sgl-muse-mega: Ultrafast low latency megakernel for Muse Spark Open - 1000+ tok/s · GitHub*. https://github.com/facebookresearch/sgl-muse-mega
6. [[Perf] [NVIDIA] muse-spark-open: Fuse all-gather + Norm + Quant by wookjeHan · Pull Request #47517 · sgl-project/sglang](https://github.com/sgl-project/sglang/pull/47517)
7. *Optimizing for Low-Latency Communication in Inference Workloads with JAX and XLA | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/optimizing-for-low-latency-communication-in-inference-workloads-with-jax-and-xla
8. [[Perf] [NVIDIA] gemma4: fuse the TP all-reduce with the layer epilogue and FP8 quant on NVLink multicast by cognaiger9 · Pull Request #48563 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/48563)
9. *Muse Spark Open Ultrafast: Pushing beyond 1,000 Tokens per second - LMSYS Org*. https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast
10. *大模型训练推理优化(5)： FlexLink —— NVLink 带宽无损提升27%-阿里云开发者社区*. https://developer.aliyun.com/article/1679415
11. *FlexLink: Boosting your NVLink Bandwidth by 27% without accuracy concern.*. https://arxiv.org/html/2510.15882v1
12. *Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding | Research*. https://research.nvidia.com/publication/2025-07_helix-parallelism-rethinking-sharding-strategies-interactive-multi-million
13. *sglang/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py
14. *vllm/vllm/distributed/device_communicators/custom_all_reduce.py at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py
15. [[NVIDIA] Tune custom all reduce v2 for sm_107 by trevor-m · Pull Request #36397 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/36397)
16. *1. Introduction — PTX ISA 9.5 documentation*. https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
17. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/README.md at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/README.md
18. *3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot
19. [[TRTLLM-6743][feat] Optimize and refactor alltoall in WideEP by dongxuy04 · Pull Request #6973 · NVIDIA/TensorRT-LLM · GitHub](https://github.com/NVIDIA/TensorRT-LLM/pull/6973)
20. *flashinfer.comm - FlashInfer 0.7.4 documentation*. https://docs.flashinfer.ai/api/comm.html
21. *Pushing Latency Boundaries: Optimizing DeepSeek-R1 Performance on NVIDIA B200 GPUs — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog1_Pushing_Latency_Boundaries_Optimizing_DeepSeek-R1_Performance_on_NVIDIA_B200_GPUs.html
22. [[TRTLLM-6748][feat] add PDL support for more kernels by dc3671 · Pull Request #7977 · NVIDIA/TensorRT-LLM · GitHub](https://github.com/NVIDIA/TensorRT-LLM/pull/7977)
23. *Optimizing MoE Communication with One-Sided AlltoAll Over NVLink — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog18_Optimizing_MoE_Communication_with_One_Sided_AlltoAll_Over_NVLink.html
24. [[Perf] [NVIDIA] gemma4: write o_proj/down_proj partials straight into the AR-fusion symmetric buffer by cognaiger9 · Pull Request #50002 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50002)
25. *SiFAR: Synchronization-Free All-Reduce for Low-Latency LLM Inference*. https://arxiv.org/html/2607.08973v1
26. [[Performance]: 2-stage custom allreduce (TP4) bandwidth lagging behind NCCL for large message sizes · Issue #36481 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/36481)
27. *vllm/csrc/custom_all_reduce.cuh at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/csrc/custom_all_reduce.cuh
28. *sglang/python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py
29. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/framework.cuh at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/framework.cuh
30. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/postattn.cuh at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/postattn.cuh
31. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/ptx.cuh at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/ptx.cuh
32. *Kraken: Inherently Parallel Transformers For Efficient Multi-Device Inference*. https://proceedings.neurips.cc/paper_files/paper/2024/file/0f4d1fc085b7504c140e66bb26ed8842-Paper-Conference.pdf
33. *Hang in oneshotAllreduceFusionKernel During Piecewise CUDA Graph Replay · Issue #3053 · flashinfer-ai/flashinfer · GitHub*. https://github.com/flashinfer-ai/flashinfer/issues/3053
34. *Tensor-Parallelism with Partially Synchronized Activations*. https://proceedings.neurips.cc/paper_files/paper/2025/file/a600f0f740605205133553cb74a1c107-Paper-Conference.pdf
35. *nccl-collectives-bench/results/tp_latency_report.md at main · waynehacking8/nccl-collectives-bench · GitHub*. https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/tp_latency_report.md
36. *1Introduction*. https://arxiv.org/html/2505.11329v5
37. [[Bug] custom all-reduce (V2 one-shot push) deadlocks when one communicator is issued concurrently from two CUDA streams · Issue #31117 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/31117)
38. *Demystifying NVSHMEM: A System-Level Analysis on Symmetric Memory and Device-Initiated Operations in GPU Communication*. https://arxiv.org/html/2606.05951
39. *sglang/python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh at a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh
40. *sglang/python/sglang/kernels/ops/communication/all_reduce.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/communication/all_reduce.py
41. *TensorRT-LLM/cpp/tensorrt_llm/kernels at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels
42. *Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding*. https://arxiv.org/html/2507.07120
43. *sglang/python/sglang/srt/distributed/device_communicators/configs/custom_all_reduce_v2.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/configs/custom_all_reduce_v2.py
44. *TensorRT-LLM/cpp/tensorrt_llm/kernels/communicationKernels at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels/communicationKernels
45. [[Perf] [NVIDIA] muse-spark-open: Fuse all-reduce + Norm by wookjeHan · Pull Request #47174 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/47174/files)
46. *GitHub - ss16118/low-latency-nccl · GitHub*. https://github.com/ss16118/low-latency-nccl
47. [[Perf] [NVIDIA] gemma4: fuse the TP all-reduce with the layer epilogue and FP8 quant on NVLink multicast by cognaiger9 · Pull Request #48563 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/48563/files)
48. [[Perf] [NVIDIA] muse-spark-open: Fuse all-gather + Norm + Quant by wookjeHan · Pull Request #47517 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/47517/files)
49. *从 TPOT 188ms 到 22ms：大模型多机分布式部署的并行策略实测-阿里云开发者社区*. https://developer.aliyun.com/article/1756607
50. *以vLLM Custom AllReduce 为基础，理解多卡通信与拓扑优化 - 知乎*. https://zhuanlan.zhihu.com/p/2036554187035644932
51. *TensorRT-LLM/cpp/tensorrt_llm/kernels/customAllReduceKernels.h at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/customAllReduceKernels.h
52. *TensorRT-LLM/cpp/tensorrt_llm/kernels/customAllReduceKernels.cu at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/kernels/customAllReduceKernels.cu
53. *4.5. Programmatic Dependent Launch and Synchronization — CUDA Programming Guide*. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
