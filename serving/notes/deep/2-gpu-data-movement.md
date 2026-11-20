# Choosing overlapped NVLink transfers for eight H200 GPUs

## Bottom line

**Copy-engine transfers are the right first primitive for your large all-gathers, but not a drop-in replacement for reduce-scatter.** More importantly, your installed software generation already provides a CE-backed all-gather path: test that before writing another transport.

Labels used throughout:
- **[M]** Source-reported measurement, not a measurement I performed.
- **[S]** Documented behavior, source-code finding, or author/vendor statement.
- **[I]** Inference, calculation, proposed implementation, or engineering estimate.
- **[U]** Your supplied measurement.

The decisive findings are:

1. **[S] PyTorch 2.14 + NCCL 2.30 can perform zero-CTA, CE-backed AllGather on appropriately registered symmetric buffers.** NCCL requires a sufficiently recent driver, symmetric window registration, and `NCCL_CTA_POLICY_ZERO`. PyTorch exposes the policy programmatically, so no environment-variable change is necessary. This does **not** make ReduceScatter a CE-only operation. [1–5]
2. **[I] A side stream alone will not overlap an all-gather with its dependent GEMM.** `AG -> wait -> whole GEMM` remains serial. You need shard-arrival-driven GEMMs, a tiled consumer, or a two-way token pipeline. Your local shard should be consumed first while remote shards arrive.
3. **[M] The strongest matching H200 concurrency result found is 64 MiB peer transfers: “378.7 GB/s” for one flow, “376.0” per flow with eight concurrent flows, and “3008 GB/s” aggregate.** This is excellent evidence that an eight-flow permutation need not contend in the NVSwitch fabric. It is **not** a seven-to-one fan-in test, a 32 MiB size point, or a copy-under-GEMM result. The flat-copy helper's exact engine was not established by the published table. [bottom_line[0]] [8]
4. **[M] Hopper copy engines are not invariably faster than a small communication kernel at your granularity.** ParallelKittens measured H100 1 GB transfers at **368.82 GB/s CE**, **350.01 GB/s TMA**, and **342.68 GB/s register-based**. It reports needing at least **256 MB transfer granularity** for CE utilization above 80%. Do not assign the 1 GB CE result to a 32 MiB pull. [bottom_line[1]] [9]
5. **[M] Overlap is useful but not free.** An eight-H200 implementation measured a concurrent communication/GEMM schedule at **2.320 ms versus 2.971 ms serial**, reporting **74% of communication hidden**. It did not isolate source/destination GEMM slowdown, HBM contention, or power-cap clock loss. [bottom_line[0]] [8]
6. **[I] For your exact 7 × 32 MiB case, the ideal pair speedup is about 1.71x, not an established server speedup.** At your measured 350 GB/s, the transfer is 0.6711 ms; serial transfer plus GEMM is 1.6211 ms. A sufficiently efficient arrival-driven pipeline can approach 0.95 ms. Removing one such AG per prefill layer gives an optimistic **1.054–1.059x overall throughput** at 32 conversations, under the assumptions below.
7. **[I] There is no defensible measured “CE beats TMA by X% on your H200 under a 700 W GEMM” conclusion.** If both finish their transfers under the consumer, their transfer-related makespan difference is **zero**. CE then wins principally by avoiding communication CTAs. The missing endpoint-interference experiment determines whether that advantage survives the power cap.

---

## 1. Ranked candidates for your server

The ranking is by expected payoff, patch size, and compatibility with your constraints. Memory and code-size estimates are **[I]**, assuming reusable workspaces rather than allocations per layer. The rows are alternatives or supporting pieces, **not independent multipliers to multiply together**.

| Rank / candidate | Implementable mechanism | Evidence and conditions | Component attacked | Expected gain for your setup, with arithmetic [I] | Lossless? | Extra memory per GPU [I] | Rough new source [I] | Sources / code paths |
|---|---|---|---|---|---|---|---|---|
| **1. CE all-gather plus arrival-ordered consumer GEMM** | First try NCCL zero-CTA AG or PyTorch's existing symmetric-memory pipeline. If whole-collective completion is too coarse, issue seven contiguous IPC pulls in rotating peer order; consume the local row shard first, then each arrived shard. Keep destination row positions unchanged. | **[S]** CE AG is supported by the installed software generation. **[M]** H200 flat peer: 378.7 GB/s single flow, 376.0 per flow across eight. PyTorch async-TP has published H100 application gains, although for training rather than this server. | Large prefill AGs before QKV and experts; SM contention that defeated your NCCL overlap attempt. | For one 224 MiB remote gather: `224 MiB / 350 GB/s = 0.6711 ms`; `(0.6711 + 0.95)/0.95 = 1.706x` ideal pair speedup. One AG removed per layer gives **1.054–1.059x total server throughput** if applicable to all prefill time. Splitting/contending GEMMs by +10% reduces the pair gain to about **1.55x**. | Copies are bitwise. Preserve GEMM dtype and output placement. | **0** if replacing an existing gathered buffer; about **+256 MiB** for an additional 256 MiB ping-pong buffer, plus small signals/events. | Existing API route **2–5 KB**; custom scheduler using your existing IPC infrastructure **6–10 KB**. | [1,2,4,8,27]. `torch/distributed/_symmetric_memory/__init__.py`: `fused_all_gather_matmul`, `_low_contention_all_gather`. |
| **2. Registered NVLS reduce-scatter; optionally fuse adjacent shard-local elementwise work** | Keep reduction in NCCL/NVSwitch rather than replacing it with copies. Allocate/register eligible reusable buffers. For a JIT alternative, use multicast mappings with `multimem.ld_reduce` for the owned shard, then the existing residual/norm semantics. | **[S]** NCCL has registered NVLS RS paths; a maintainer states NVLS uses far fewer SMs, especially with registered buffers. **[M]** TokenWeave runs communication plus normalization with **2–8 SMs**, and reports up to **1.39x** for fused AR+RMSNorm versus separate operations. That is not a standalone RS result. | Prefill RS and adjacent memory/launch overhead, without restoring replicated attention weights. | No measured Muse-specific multiplier. A saved `d` ms/layer gives `1/[1 - 0.74*d/L]`, with your `L ≈ 8.85–9.75 ms`. The **all-prefill-communication** ceiling is roughly **1.14–1.18x overall**, shared with rank 1, not additional to it. | Reduction-order changes are allowed by you. Preserve dtype, materialization/rounding boundaries, and RMSNorm formula. | Potentially **0** new payload scratch if existing buffers can be registered; mapping/signal metadata otherwise small. | Wrapper **2–5 KB**. A minimal JIT reduction can be small, but host mapping and synchronization may push the complete patch beyond **10 KB**. | [5,6,25,26]. NCCL `src/device/reduce_scatter.h`; TokenWeave `csrc/tokenweave_fused_kernels.cu`. |
| **3. Existing CE multicast all-gather** | Try PyTorch 2.14's private CE-multicast AG operator on a reusable symmetric output. Each rank copies its shard to its rank-offset multicast address, instead of separately supplying seven unicast reads. Use its existing synchronization. | **[S]** The versioned PyTorch source contains `_low_contention_all_gather_ce_multicast[_out]`, implemented with barriers and `memcpy_to_multicast_`. **No matching H200 benchmark was found.** | Repeated source reads/injection and copy scheduling in AG. | **Unquantified.** It cannot give a 7x destination-bandwidth gain: each GPU still has to receive/materialize the remote 224 MiB. If ordinary CE pulls already hide under the GEMM, the pair gain is **0**. | Bitwise copies. | Existing 256 MiB gathered destination can be reused if allocated suitably; no weight replicas. | **2–4 KB** wrapper if wheel operators are present. | [1_ranked_candidates_for_your_server[0]] [2]. `_low_contention_all_gather_ce_multicast_out`; dedicated barrier channel 3. |
| **4. CE all-to-all plus a small local reduction, as an RS fallback** | Pull each rank's owned output slice into an all-to-all receive buffer, then reduce the eight local slices. PyTorch already implements this low-contention strategy. | **[S]** `_low_contention_reduce_scatter` explicitly uses pull-based all-to-all, an own-chunk copy, and a local reduction. It is not zero-SM. | RS when a conventional NCCL kernel steals too much compute capacity and NVLS is unavailable or ineffective. | **No supported positive forecast.** At 350 GB/s the remote payload alone is about 0.671 ms for a 256 MiB full array, **plus** local reduction and synchronization. It wins only if the avoided interference exceeds these costs. | Copies yes; verify reduction accumulation/rounding against your allowed semantics. Do not assume PyTorch `sum` matches every NCCL intermediate rounding choice. | Approximately **256–288 MiB** receive/output workspace unless aggressively reused. | Existing operator wrapper **2–4 KB**. | [1_ranked_candidates_for_your_server[0]] [2]. `_low_contention_reduce_scatter`, `_low_contention_reduce_scatter_with_symm_mem_input`. |
| **5. Per-communicator CTA-capped NCCL retry** | Create a dedicated prefill communicator with programmatic `min_ctas`, `max_ctas`, and compatible CGA settings. Compare caps such as 4/8/16 against auto using **concurrent makespan**, not isolated bandwidth. | **[S]** Configurable and exposed in PyTorch. NVIDIA explicitly warns that excess CTAs can hurt application performance. **No evidence found that four CTAs retain 350 GB/s on your operation.** | Your previously rejected SM-stealing NCCL overlap, with a specific way around the rejection. | If communication still fits under compute and the cap removes a `d` ms GEMM penalty, pair time improves by `d`. Otherwise it can regress. This is a cheap experiment, not a promised multiplier. | Same collective semantics. | Negligible payload memory. | **<2 KB**. | [3,5,7]. `ProcessGroupNCCL.Options.config`; NCCL `src/graph/tuning.cc`. |
| **6. Few-CTA TMA peer transport, preferably inside your existing consumer kernel** | Map peer memory; issue TMA peer-global -> local shared-memory loads, then consume/store tiles. Alternatively dedicate a few CTAs to tile movement and publish readiness. Avoid importing an entire communication framework. | **[M]** H100 TMA: **350.01 GB/s** for 1 GB. PK reports **3.2–5.1x fewer SMs** than register transfers to saturate NVLink. Its fine-granularity behavior is much better than CE's. | Cases where 32 MiB CE copies are too slow or coarse, or where consumer tiling naturally absorbs communication. | If effective CE bandwidth is below the pipeline threshold **282.6 GB/s**, while TMA exceeds it without slowing compute, TMA can remove the exposed tail. If both exceed the threshold, transfer-only gain is **0**, and TMA pays SM/shared-memory cost. | Yes for copies; reductions require the same numerical checks as above. | Descriptors, flags, and per-CTA shared memory; no model-sized replicas. | Approximately **5–10 KB** device patch **if** reusing mappings/sync; a complete standalone transport can exceed your comfort limit. | [9,10]. ThunderKittens `include/ops/thread/memory/tile/tma.cuh`; `kernels/parallel/matmul_rs`; issue #169 reproduction code. |

**[I] Practical ordering:** implement rank 1 through existing APIs first; investigate rank 2 for RS in parallel. Rank 3 is a small, worthwhile A/B. Do not port FLUX, Triton-distributed, SwiftEP, or all of ParallelKittens into this server under a 10 KB budget.

---

## 2. Copy engines: what is established, and what is not

### Engine count and scheduling

**[S]** The requested H100/H20 forum thread reports `asyncEngineCount == 3`. NVIDIA staff explains that the driver assigns copy-engine work by transfer direction/type, that copy engines are designed to saturate PCIe/C2C rather than device-memory bandwidth, and that small copies may use front-end inline copying. Mixed copy sizes and multiple streams can sometimes create simultaneous transfers of the same broad direction. [2_copy_engines_what_is_established_and_what_is_not[0]] [12]

What this does **not** mean:

- **[I]** Three streams do not imply three independent peer-copy lanes.
- **[S]** CUDA does not expose a normal application API to pin stream A to CE 0 and stream B to CE 1.
- **[I]** Seven pulls into one GPU cannot be budgeted as `7 × 376 GB/s`. They share endpoint bandwidth and driver/CE resources.
- **[I]** A logical pull is not proof that only destination-side CE resources matter. TensorRT-LLM's DWDP work explicitly observed **source-side copy-engine contention** from remote pulls. [2_copy_engines_what_is_established_and_what_is_not[1]] [16]

I did not find a public H200 SKU-specific physical CE topology and assignment rule sufficient to predict all of these schedules from `asyncEngineCount` alone.

### Can a copy in one stream delay other streams?

**[S]** A true asynchronous peer copy on an explicit stream **may overlap** kernels and copies in another stream. A cross-device copy on the implicit NULL stream has much stronger synchronization behavior: it waits for preceding work on both devices and constrains subsequent work. [2_copy_engines_what_is_established_and_what_is_not[2]] [14]

**[I]** Even with nonblocking streams, shared-engine queueing, endpoint bandwidth, or an explicit event dependency can delay other operations. CUDA's concurrency permission is not a latency guarantee. In particular, a not-yet-ready copy queued behind compute should not be assumed harmless to all later CE work.

The three requested forum threads, read including their replies, establish different things:

| Thread | What was actually reported | Interpretation for your node |
|---|---|---|
| **295894**, “Queueing device-to-device/peer memcpy stalls concurrent copy operations” [2_copy_engines_what_is_established_and_what_is_not[3]] [11] | **[M]** Four RTX 3090s, Linux 5.15, CUDA 12.2. A copy queued after a long kernel appeared to stall later copies. The profile showed **host-staged transfers**. **[S]** Robert Crovella explained the likely chunked staging/host-blocking mechanism and corrected peer-access setup. | This is **not evidence of an unavoidable Hopper NVLink-wide barrier**. Verify actual peer access and the absence of staging before applying its conclusion. The user's attempted peer-access change also produced an unresolved system problem. |
| **365145**, “Three concurrent cudaMemcpyAsync(HtoD) calls still serialized on H100/H20…” [2_copy_engines_what_is_established_and_what_is_not[0]] [12] | **[M]** Three host threads and three streams still produced serialized H2D copies despite `asyncEngineCount == 3`. **[S]** Greg supplied the direction/driver-assignment explanation above. | Multiple streams are necessary for some overlap schedules, but do not buy proportional CE throughput. This is an H2D experiment, not a seven-peer NVLink fan-in benchmark. |
| **372474**, D2H background traffic versus all-pairs peer copying [2_copy_engines_what_is_established_and_what_is_not[4]] [13] | **[M]** Four V100-SXM2 GPUs: 255 MiB all-pairs copies fell from **180.97 to 127.97 GB/s** with **10.6–13.4 GB/s aggregate D2H** background traffic. Ring and two-GPU bidirectional patterns did not show the same drop; H2D background did not reproduce it. The author later reported H200 NCCL degradation under D2H, with a preliminary synchronization-related explanation. | Relevant warning about arbitration and traffic pattern, **not a measured H200 CE/GEMM penalty**. The H200 NCCL observation was not the same CUDA-only failure. **There was no staff reply establishing a Hopper root cause.** |

### Eight-way permutation versus many-to-one

**[M]** The 64 MiB H200 result is encouraging:

| Device | One flow | Eight flows, per flow | Eight-flow aggregate |
|---|---:|---:|---:|
| H200 | 378.7 GB/s | 376.0 GB/s | 3008 GB/s |
| H100 | 381.4 GB/s | 377.6 GB/s | 3021 GB/s |

The repository describes flat peer copies through PyTorch symmetric memory. It does not establish seven simultaneous incoming copies to one GPU or the exact flat-helper engine. [2_copy_engines_what_is_established_and_what_is_not[5]] [8]

**[I] Recommended unicast schedule:** at phase `p = 1…7`, GPU `r` pulls from `(r+p) mod 8`. Each phase is a permutation: one source and one destination per GPU. Put the copied shard directly into its final row slot.

**[I] Important qualification:** independent ranks can drift between phases. Without some readiness/order discipline, a nominal rotating schedule can recreate source hot spots. Do not add an expensive full barrier after every 32 MiB copy by default; instead test a bounded number of outstanding phases and per-shard completion. This is the useful lesson from DWDP's slice/round-robin scheduler, without adopting its memory-ineligible weight-replication strategy.

**[M]** On **GB200 NVL72**, DWDP's fixed-size slicing and round-robin scheduling provided an additional **8% TPS/GPU** in an ISL=8K, ratio=0.5, `max_num_tokens=16384` experiment. That result is an arbitration/scheduling precedent, **not an H200 gain forecast**. [2_copy_engines_what_is_established_and_what_is_not[1]] [16]

### Does CUDA IPC change the path?

**[S] No inherent transport change.** CUDA documents that, after handle exchange and import, process-local pointers can be used as they would in a single process. IPC changes address-space access and lifetime management, not NVLink into a different data path. P2P capability and mapping still matter. Ordinary IPC also does not automatically create an NVSwitch multicast mapping. [14,15]

For your implementation:

1. **[I]** Export/import long-lived activation workspaces once, outside graph capture and serving-critical initialization.
2. **[S/I]** Establish producer completion before copying. CUDA's `simpleIPC` sample demonstrates interprocess events and `cudaStreamWaitEvent`.
3. **[I]** Protect source-buffer reuse until all required readers have completed; rotating buffers or epoch/acknowledgment signals are safer than an unversioned ready flag.
4. **[I]** Close imported mappings and complete readers before freeing the owner's allocation.
5. **[I]** Measure your existing hot-expert lending and activation transfers together: they may now compete for the same CE/NVLink resources.

---

## 3. Overlap and interference: the evidence does not support “zero cost”

### A directly relevant H200 overlap measurement

**[M]** The fast-ulysses repository measures a CE-based peer-transfer operator against a concurrent three-GEMM chain shaped like Q/K/V projections. BF16, world size eight, medians over 25 iterations after eight warm-ups: [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[0]] [8]

| GPU | GEMM alone | A2A alone | Serial schedule | Concurrent schedule | Reported communication hidden |
|---|---:|---:|---:|---:|---:|
| H200 | 1.793 ms | 0.876 ms | 2.971 ms | 2.320 ms | 74%; second node 71% |
| H100 | 1.830 ms | 0.925 ms | 3.050 ms | 2.451 ms | 65%; second sample 61% |

Its metric is exactly:

`hidden% = (serial - concurrent) / a2a_alone`.

**[I] Do not reinterpret this as an isolated GEMM slowdown.** The serial schedule is not simply the sum of the two standalone columns: H200 has `2.971 != 1.793 + 0.876`. The concurrent result includes scheduling and exposed transfer work. Nor does this establish the cost at your sustained 700 W cap and 1.35 GHz clock.

**[S]** The repository explicitly says its peer-copy-versus-same-device-copy under-GEMM “zero-SM A/B” was **not measured** on these machines. Its large operator gains also include removing relayout; they cannot all be credited to faster NVLink. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[0]] [8]

### What to expect physically

- **[I] SM contention:** CE payload movement avoids communication CTAs. TMA reduces thread/register overhead but still needs CTAs, shared-memory buffers, issue instructions, and synchronization.
- **[I] Memory-system contention:** source reads and destination writes compete with GEMM traffic. Cache behavior matters; do not assume all source traffic reaches HBM or that all repeated shard reads hit cache.
- **[I] Power contention:** at an already binding 700 W limit, “does not occupy an SM” does not mean “consumes no power.” Extra memory/NVLink activity can reduce the power available to tensor-core execution. No retrieved source quantified that clock reduction for your exact H200 condition.
- **[S/I] Source-side effects matter:** DWDP's source-CE contention and PK's discussion of far-sided peer caching are reasons to benchmark both endpoints, not just the receiving GPU. [9,16]

**[I] The correct comparison is:**

`concurrent critical-path time`, including the slowest GPU,

not isolated copy bandwidth, nominal SM occupancy, or `max(copy_alone, GEMM_alone)`.

### Published Hopper overlap designs

| Design | Mechanism [S] | Achieved result [M] | Applicability limit |
|---|---|---|---|
| **PyTorch async-TP / torchtitan** | CE peer copies, symmetric memory, chunked GEMMs; alternating streams to limit wave-quantization loss. | On **64 H100s**, eight per NVSwitch host: Llama 3 8B up to **~29% forward-pass** and **~8% E2E** speedup; 70B up to **~20% forward-pass**, **~8% E2E**. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[1]] [27] | Training, large matmuls, compiled model. Not an inference multiplier for Muse. |
| **FLUX** | AG readiness checks in GEMM prologue; RS communication in GEMM epilogue; tile swizzling. | H800 operation-level results report **1.10–1.51x** speedup and **37–93% communication overlap** over evaluated baselines. CUTLASS 3.4.1, NVSHMEM 2.10.1, NVCC 12.2 on Hopper. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[2]] [28] | H800 bandwidth differs; full integration requires a substantial compiled kernel framework. |
| **ParallelKittens** | Choose intra-SM or inter-SM overlap based on communication pattern; TMA for peer transfers, register multimem for fabric reduction. | Fused GEMM+RS unhidden communication ratio: **68% at K=512**, **56% at 1024**, **26% at 2048**, **<1% at 4096**, **8% at 8192**. In-network/inter-SM scheduling yields **3.62x** for its GEMM+AR comparison. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[3]] [9] | Shape-dependent. The K=8192 result shows that increasing compute does not guarantee monotonic overlap efficiency. |
| **TokenWeave** | At most two wave-aware token splits; fuse communication and normalization; few-SM multimem collectives. | Eight-H100 serving: up to **1.28x latency speedup**, about **1.19x dense-model throughput**; communication/norm kernel **2–8 SMs**. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[4]] [26] | Does not imply replacing your sequence-parallel plan with replicated AllReduce. Borrow the scheduling/fusion idea selectively. |
| **Triton-distributed** | Producer/consumer kernels, signals, tile swizzling, tuned compute/communication resource partition. | H800 intra-node AG+GEMM: **1.42x vs PyTorch**, **1.09x vs FLUX**; GEMM+RS: **1.28x vs PyTorch**, **1.30x vs FLUX**. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[5]] [29] | Custom compiler/runtime; not a small source-only transplant into a frozen wheel. |
| **SwiftEP, NSDI '26** | TMA-offloaded MoE multicast/reduction, extending DeepEP's internode path. | **H20**, not H200: SM use **24 -> 12** at EP16 and **24 -> 8** at EP32; BF16 dispatch bandwidth up to **107.5% higher**, combine **119.7% higher**; average ITPS/GPU **21.2% higher**. [3_overlap_and_interference_the_evidence_does_not_support_zero_cost[6]] [30] | Multi-node MoE-specific design, approximately **2500 CUDA/C++ lines**. Not a ready-made 10 KB replacement for your AG/RS. |

---

## 4. NCCL internals and programmatic controls

### How many CTAs and threads?

**[S] There is no single “NCCL occupies N SMs” answer.** Algorithm, protocol, message size, registration, topology, and tuning decide the launch. A CTA count is not automatically an equal count of exclusively occupied SMs.

In the inspected **NCCL v2.30.7-1** sources: [4_nccl_internals_and_programmatic_controls[0]] [6]

- `MAXCHANNELS` is **64**.
- The global maximum thread count is **640**; Simple's thread-count limit is **512**, and LL128 can use **640**.
- Ring/Simple tuning selects **512** on the high-bandwidth path; a lower-bandwidth PCIe-related branch selects **256**.
- Actual channel/CTA selection is dynamic. NVIDIA's tuning article describes up to **64 CTAs** and explicitly warns about application interference and CTA starvation. [4_nccl_internals_and_programmatic_controls[1]] [7]

**[I]** Inspect the actual block dimensions and grid in your target run. Do not assume every AG/RS uses 64 blocks, or that capping to four preserves the bandwidth you measured.

### `ncclConfig_t` and PyTorch exposure

The table is based on the archived NCCL 2.30 documentation and **versioned PyTorch 2.14 binding source**, not newer PyTorch `main`. Conditional fields depend on the NCCL headers used to build the wheel. [3,5]

| C field | Meaning [S] | PyTorch 2.14 name / availability [S] |
|---|---|---|
| `blocking` | Host communicator behavior; 0/1, default blocking. **Not** a GPU-overlap switch. | `blocking` |
| `cgaClusterSize` | CTA cluster size; documented 0–8, Hopper default 4. | `cga_cluster_size` |
| `minCTAs`, `maxCTAs` | Lower/upper CTA controls. Archived docs describe defaults 1/32 and values up to 32. This is distinct from the compiled 64-channel maximum. | `min_ctas`, `max_ctas` |
| `splitShare` | Share resources with communicators created by split; default 0. | `split_share` |
| `netName` | Select a network module such as IB/Socket; not a direct NVLink algorithm selector. | `net_name` |
| `trafficClass` | Network-plugin traffic class. | `traffic_class`, conditional |
| `collnetEnable` | CollNet/IB SHARP control; do not confuse with NVLink SHARP. | `collnet_enable`, conditional |
| `CTAPolicy` | Includes zero-CTA policy, used opportunistically where supported. | `cta_policy`, conditional |
| `nvlsCTAs` | NVLS-specific CTA count, otherwise automatically selected. | `nvls_ctas`, conditional |
| `maxP2pPeers` | Bound concurrently communicating P2P peers. | `max_p2p_peers`, conditional |
| `commName` | Logging/profiling name. | `comm_name`, conditional |
| `shrinkShare` | Resource sharing for shrink. | Not bound in inspected 2.14 binding |
| `nChannelsPerNetPeer` | Network channels per peer. | Not bound in inspected binding |
| `graphUsageMode`, `graphStreamOrdering` | Graph-use and graph-stream-ordering configuration. | Not bound in inspected binding |

**[S]** These communicator fields do not provide general per-communicator `NCCL_ALGO`/`NCCL_PROTO` selection. Do not prescribe forbidden environment changes as the way to obtain this experiment. [4_nccl_internals_and_programmatic_controls[1]] [7]

### Minimal CE all-gather integration

**[S/I]** This is the documented API pattern, adapted to BF16 and a dedicated process group. Perform construction, allocation, and rendezvous before capture; `ce_pg` below is the group created with `opts`. Check field/operator availability in the actual wheel.

```python
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

opts = dist.ProcessGroupNCCL.Options()
opts.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
# Pass opts as pg_options when creating the intended NCCL group.
# ce_pg = dist.new_group(..., pg_options=opts)

symm.set_backend("NCCL")
name = ce_pg.group_name
x = symm.empty(local_rows, hidden, dtype=torch.bfloat16, device=device)
y = symm.empty(8 * local_rows, hidden,
               dtype=torch.bfloat16, device=device)
symm.rendezvous(x, group=name)
symm.rendezvous(y, group=name)

# In the fixed execution schedule:
work = dist.all_gather_single(y, x, group=ce_pg, async_op=True)
# Independent work can run here.
work.wait()  # Whole-tensor dependency; not yet consumer-GEMM overlap.
```

**[S]** The documented CE path requires symmetric tensors/rendezvous and the zero-CTA policy. The docs warn that the CE path introduced in NCCL 2.28 cannot use the default-stream execution pattern; `async_op=True` uses the internal stream. NCCL's archived registration documentation requires driver support at least equivalent to CUDA 12.5, symmetric window registration, and an eligible collective. [1,4]

**[I]** Your producer must write directly into the reusable symmetric input or its cost must be included. Copying an ordinary allocation into a symmetric staging buffer can consume SM/memory bandwidth and erase part of the benefit.

**[S]** Other relevant existing operators are:

- `fused_all_gather_matmul`
- `fused_matmul_reduce_scatter`
- `_low_contention_all_gather`
- `_low_contention_reduce_scatter`
- `_low_contention_all_gather_ce_multicast_out`

All are in `torch/distributed/_symmetric_memory/__init__.py`. The general fused pipeline is distinct from a narrower native async-TP fast path. **[S]** In the inspected 2.14 source, the latter is environment-gated and constrained to particular shapes, including **2048 < global M <= 4096**. Your 16,384-row prefill and no-environment-change constraint do not justify assuming that native path is active. [4_nccl_internals_and_programmatic_controls[2]] [2]

### What NVLS changes

- **[S] AllGather:** NVLS provides multicast/broadcast-style movement. There is no arithmetic reduction to accelerate. A maintainer states the AG NVLS path is theoretically slower than ring in its intended comparison, but can consume far fewer SMs, especially with registered buffers. Thus it can still be attractive **under compute**, even if slower alone. [6,25]
- **[S] ReduceScatter:** NVLS can perform fabric reduction, avoiding ordinary rank-by-rank reduction forwarding. This is the path that bare CE copies cannot reproduce. [4_nccl_internals_and_programmatic_controls[0]] [6]
- **[S] Bus-bandwidth accounting:** nccl-tests uses `busbw = algbw × 7/8` for eight-rank AG/RS, but `algbw × 14/8` for AllReduce. NVLS can change the relationship between normalized bus bandwidth and physical link traffic. A reported AllReduce bus bandwidth above 450 GB/s is not proof that a GPU receives ordinary unicast payload above its link limit. [17,18]

---

## 5. TMA, multimem, synchronization, and code-size costs

### TMA peer access is real; “multicast” has two meanings

**[S]** ParallelKittens and its source demonstrate TMA use with peer addresses and NVSwitch multicast mappings. A practical transfer loads peer global memory into local shared memory, then consumes or stores the tile. The asynchronous operation reduces register/thread overhead but is still issued and managed by an SM kernel. [9,10]

**[S]** Do not confuse:

1. **CTA-cluster TMA multicast**, which distributes shared-memory data among thread blocks in a cluster; and
2. **NVSwitch multicast virtual addresses**, which refer to participating GPUs' bound memory.

The former does not by itself broadcast a tensor over NVLink. The ThunderKittens TMA header contains cluster-multicast interfaces as well as ordinary TMA operations. [5_tma_multimem_synchronization_and_code_size_costs[0]] [10]

### GB/s per SM and the few-SM claim

**[M/S]** PK's H100 aggregate result is 350.01 GB/s for TMA and it reports **3.2–5.1x fewer SMs** than register transfers to saturate NVLink. However, the often-repeated **8–16 SMs out of 148** result comes from its **B200** engineering post, not an H200 measurement. [9,10]

**[I]** There is no single portable “GB/s per SM” constant. It depends on tile size, outstanding requests, shared-memory buffering, peer access pattern, and SM count. The available evidence does not establish a precise H200 per-SM rate or minimum SM count for your seven-pull workload. Quoting `350 / N` as a measured per-SM rate would be misleading.

**[S]** The PK reproduction thread supplies CE, TMA, and register microbenchmark code; its posted TMA example uses a **10 GB** total transfer and **128 × 128 FP32** tiles, sweeping SM count. A reader reported reproducing the figure. The separate “2 KB” discussion concerns transfer granularity in a sustained pipeline, **not a 2 KB end-to-end collective attaining hundreds of GB/s**. [5_tma_multimem_synchronization_and_code_size_costs[0]] [10]

### Completion across processes

**[S/I]** There are two completion layers:

- **Local TMA completion:** use the TMA operation's completion mechanism, such as `mbarrier` for loads or the appropriate bulk-group wait for stores. The source also shows required async-proxy fencing.
- **Remote visibility/readiness:** after the transfer is complete and correctly ordered, publish a system-scope release signal/epoch; the consumer must acquire the corresponding generation before reading. Buffer reuse needs acknowledgment or bounded ownership.

**[I]** A volatile flag is not a substitute for this protocol, and a local `mbarrier` is not an interprocess completion signal. For a small patch, reuse PyTorch symmetric-memory or established PK synchronization helpers rather than inventing an incomplete protocol.

**[S]** PyTorch symmetric memory exposes peer buffer pointers, multicast pointers, and signal pads. Its docs warn that collectives for a given group must be issued from **one CUDA stream**; concurrent use of shared signal-pad channels can deadlock. The library's carefully managed internal two-stream pipelines do not grant arbitrary callers permission to issue collectives on unrelated streams. [1,2]

### `multimem.ld_reduce` / `multimem.st`

**[S]** NVSwitch multicast setup requires suitable virtual-memory allocation/binding; `cudaIpcOpenMemHandle` alone does not provide it. Writes through the multicast address broadcast. For in-fabric reduction, use the supported multimem reduction load, not an ordinary load of the multicast address. [5_tma_multimem_synchronization_and_code_size_costs[1]] [9]

**[S]** TokenWeave's compact kernel is a useful implementation reference:

`csrc/tokenweave_fused_kernels.cu`

It performs fused RS + residual/RMSNorm + AG, using `multimem_ld_reduce_add<16>` and multicast stores. The core source file is only a few hundred lines, but its type-conversion utilities, synchronization helpers, mapping setup, and framework integration are additional code. [5_tma_multimem_synchronization_and_code_size_costs[2]] [26]

**[I] Numerical constraint:** if you adapt this, explicitly preserve the BF16 rounding/materialization points required by your baseline. Avoid silently keeping an intermediate in FP32 or changing a norm expression merely because the fused paper kernel does so. Your permission to reorder sums is not a blanket permission to change all floating-point evaluation semantics.

---

## 6. Raw measurement ledger

These are source-reported results. “Not reported” means that the cited public result did not pin down that field; I have not filled it with an assumed version. Related measurements already tabulated in Section 3 are also part of this ledger.

### 6.1 Peer-transfer bandwidth, traffic patterns, and copy mechanisms

| Measurement [M unless noted] | Value | Hardware / conditions | Software reported | Source |
|---|---:|---|---|---|
| Flat peer transfer, one flow | **378.7 GB/s** | 8×H200 node; 64 MiB flat copy | Torch **2.13.0a0+9186a08b2c.nv26.07**, CUDA **13.3** in repository benchmark environment; flat-helper engine not established | [6_raw_measurement_ledger[0]] [8] |
| Eight flat flows | **376.0 GB/s per flow; 3008 GB/s aggregate** | Same H200 setup | Same | [6_raw_measurement_ledger[0]] [8] |
| Flat peer transfer, one flow | **381.4 GB/s** | H100; 64 MiB | Same repository environment | [6_raw_measurement_ledger[0]] [8] |
| Eight flat flows | **377.6 GB/s per flow; 3021 GB/s aggregate** | H100 | Same | [6_raw_measurement_ledger[0]] [8] |
| CE peer transfer | **368.82 GB/s; 82%** | H100, 1 GB transfer | PK testbed: CUDA **12.6**, PyTorch **2.8** | [6_raw_measurement_ledger[1]] [9], Table 1 |
| TMA peer transfer | **350.01 GB/s; 78%** | Same | Same | [6_raw_measurement_ledger[1]] [9], Table 1 |
| Register peer transfer | **342.68 GB/s; 76%** | Same | Same | [6_raw_measurement_ledger[1]] [9], Table 1 |
| CE granularity for >80% utilization | **At least 256 MB** | PK H100 experiment | Same | [6_raw_measurement_ledger[1]] [9] |
| Register transfers versus TMA, SM requirement | **3.2–5.1x more SMs** | PK's compared devices/configurations | Same paper | [6_raw_measurement_ledger[1]] [9] |
| Local versus inter-SM synchronization | **~64 ns vs ~832 ns** | PK microbenchmarks | Same paper | [6_raw_measurement_ledger[1]] [9] |
| `nvbandwidth` SM peer-copy result | **260 GB/s** | **Two** H100s over NVLink; `device_to_device_memcpy_write_sm` context | Not reported in issue | [6_raw_measurement_ledger[2]] [23] |
| NCCL send/recv on that setup | **~80 GB/s default; rising to ~180 GB/s** | Sweep 4K–4G | Not reported | [6_raw_measurement_ledger[2]] [23] |
| CUDA sample peer bandwidth | **~380 GB/s unidirectional; ~749 GB/s bidirectional** | Bare-metal 8×H100 SXM, Supermicro SYS-821GE-TNHR | CUDA **12.4**, driver/Fabric Manager **550.54.15** | [6_raw_measurement_ledger[3]] [21] |
| Same sample, larger allocation | **~783 GB/s bidirectional** | Same node, increased element count | Same | [6_raw_measurement_ledger[3]] [21] |
| busGrind pairwise bandwidth ranges | **270.47–357.78 GB/s uni; 695.37–713.92 GB/s bi** | HGX 8×H100; pair matrices, not all simultaneous | CUDA **12.1**, driver **530.30.02** | [6_raw_measurement_ledger[4]] [22] |
| busGrind cycle exchange | **2230.28 / 2705.34 GB/s aggregate** | Two reported cycle-exchange results; exact relevance to staggered 32 MiB pulls not established | Same | [6_raw_measurement_ledger[4]] [22] |
| busGrind all-to-all scatter / gather | **1678.13 / 1731.32 GB/s aggregate** | HGX 8×H100 | Same | [6_raw_measurement_ledger[4]] [22] |
| Azure “Device to Device read” | **778 GB/s** | ND H200 v5; summary does not identify directionality/test variant adequately | CUDA **12.8**, driver **570.133.20**, NCCL **2.26.2**, PyTorch **2.7.0** | [6_raw_measurement_ledger[5]] [19] |
| Azure host/device transfer | **55 GB/s each direction** | ND H200 v5 | Same | [6_raw_measurement_ledger[5]] [19] |
| H200 NVL `nvbandwidth` after topology fix | **133 GB/s within a quad; 38.5 GB/s cross-socket** | **Two NVLink quads, not your eight-GPU NVSwitch topology** | Ubuntu **26.04.1**, driver **595.91.07** in published environment | [6_raw_measurement_ledger[6]] [24] |
| All-pairs CE baseline / with D2H | **180.97 -> 127.97 GB/s** | 4×V100-SXM2; 255 MiB copies; D2H **10.6–13.4 GB/s aggregate** | CUDA **12.6**, driver **580.159.03** | [6_raw_measurement_ledger[7]] [13] |
| Same V100 ring / two-GPU bidirectional tests | **No noticeable drop reported** | D2H or H2D background traffic | Same | [6_raw_measurement_ledger[7]] [13] |

**[I] Important exclusion:** Azure's 778 GB/s is not suitable evidence for **778 GB/s unidirectional CE pulls**. Likewise, the CUDA-sample and busGrind results are not `nvbandwidth` CE size sweeps.

### 6.2 NCCL bandwidth and latency

| Measurement [M] | Value | Hardware / conditions | Software | Source |
|---|---:|---|---|---|
| Large AG / AR saturation | **~360 GB/s bus bandwidth** | 8×H100 NVLink; reported sweep **128M–16384M** | Not pinned down in issue | [6_raw_measurement_ledger[8]] [17] |
| Maintainer assessment [S] | **“360 GB/s is exactly what we'd expect on H100.”** | Explanation of the above | — | [6_raw_measurement_ledger[8]] [17] |
| AllGather peak / small-message floor | **344 GB/s; 16.8 us** | **Four-GPU slice** of an 8×H100 NVSwitch host | NCCL **2.18.3**, driver **580.159.03**; `-g 4 -w 5 -n 50` | [6_raw_measurement_ledger[9]] [20] |
| ReduceScatter peak / floor | **350 GB/s; 21.4 us** | Same four-GPU slice | Same | [6_raw_measurement_ledger[9]] [20] |
| AllReduce peak / floor | **366 GB/s; 22.7 us** | Same four-GPU slice | Same | [6_raw_measurement_ledger[9]] [20] |
| AllReduce, 65,536 bytes | **23.07 us out-of-place; 21.26 us in-place** | **8×H200**, NVLink4/NVSwitch | NCCL **2.20.3+cuda12.3** | [6_raw_measurement_ledger[10]] [18] |
| Same 65,536-byte test bus bandwidth | **4.97 / 5.40 GB/s** | Out-of-place / in-place | Same | [6_raw_measurement_ledger[10]] [18] |
| AllReduce, 4 GiB | **15,823 / 15,769 us; 475.01 / 476.63 GB/s bus bandwidth** | 8×H200, out-of-place / in-place | Same | [6_raw_measurement_ledger[10]] [18] |
| NVLS normalized BusBW benefit [S] | **Around 1.3x on eight GPUs** | Maintainer explanation of H200 result | Same issue | [6_raw_measurement_ledger[10]] [18] |
| Azure NVLS AR, message labels 2K / 4K / 8K / 16K / 32K / 65K | **0.12 / 0.25 / 0.49 / 0.98 / 2.03 / 3.97 GB/s** | 8×H200; **in-place AllReduce**, not AG/RS | CUDA **12.8**, NCCL **2.26.2** | [6_raw_measurement_ledger[5]] [19] |
| Azure NVLS AR, labels 33M / 268M / 8G | **298.12 / 434.72 / 480.94 GB/s** | Same; labels retained exactly as published | Same | [6_raw_measurement_ledger[5]] [19] |

**[I] Scope warning:** the four-GPU floors are not eight-GPU 2–64 KB AG/RS latency measurements. Azure's small-message entries are rounded bandwidth values, not directly published latency rows. I have not turned them into falsely precise latency measurements.

### 6.3 TokenWeave's exact H100 latency table

**[M]** Eight-H100 DGX, BF16 hidden size 8192, CUDA 12.4 / PyTorch 2.6 environment. Times are **microseconds**. These are **AllReduce, RMSNorm, and fused AllReduce+RMSNorm**, not standalone AG or RS. [6_raw_measurement_ledger[11]] [26]

| Tokens, as published | AR | RMSNorm | Fused AR+RMSNorm |
|---:|---:|---:|---:|
| 64 | 16.32 | 8.32 | 17.70 |
| 128 | 20.64 | 9.57 | 22.53 |
| 256 | 28.35 | 12.06 | 30.02 |
| 512 | 43.84 | 18.91 | 46.46 |
| 1K | 74.85 | 29.82 | 75.71 |
| 2K | 136.00 | 52.16 | 137.34 |
| 4K | 257.47 | 96.29 | 258.34 |
| 8K | 500.54 | 185.09 | 502.24 |
| 16K | 986.24 | 361.54 | 990.59 |
| 32K | 1955.71 | 716.13 | 1960.90 |

**[I]** If K denotes binary token counts, 2K/4K/8K/16K at hidden 8192 BF16 correspond to **32/64/128/256 MiB**. This provides useful measured fusion costs in your size range, but **does not fill the missing standalone multimem AG/RS timing table**.

### 6.4 Other published operation-level numbers

**[M]** FLUX's repository reports the following H800 MoE examples, all with `M=N=K=8192` and eight GPUs per machine. Values are milliseconds, **naive Torch -> FLUX**. The repository explicitly warns that its Torch baseline is not optimized; these are not gains to expect over your custom expert kernel. [6_raw_measurement_ledger[12]] [28]

| TP / EP | Experts / top-k | MoE layer 0 | MoE layer 1 |
|---|---|---:|---:|
| 8 / 1 | 32 / 4 | 4.702 -> 1.146 | 10.452 -> 1.863 |
| 4 / 2 | 32 / 4 | 4.069 -> 1.335 | 6.672 -> 1.685 |
| 8 / 1 | 8 / 2 | 2.124 -> 0.657 | 4.561 -> 1.019 |
| 4 / 2 | 8 / 2 | 2.284 -> 0.955 | 3.254 -> 0.981 |

**[M]** DWDP's separate GB200 NVL72 experiment reports context iteration latency **1319.85 -> 1131.58 us**, and an E2E output-TPS/GPU improvement of **8.8%** at comparable per-user throughput. Its compute/prefetch ratios are **0.19 at 1K**, **0.62 at 8K**, **1.52 at 16K**, **4.77 at 32K** input tokens. These explain why a short compute window can expose prefetch costs; they do not validate weight gathering under your memory budget. [6_raw_measurement_ledger[13]] [16]

---

## 7. Lossless BF16 compression: a real result, but not a good first optimization here

### What was actually measured

**[M]** SplitZip reports, on real **BF16 KV-cache activations** and an **H200**: [7_lossless_bf16_compression_a_real_result_but_not_a_good_first_optimization_here[0]] [31]

| Metric | Reported value |
|---|---:|
| Compression ratio | **1.324** |
| Encode throughput | **613.3 ± 2.6 GB/s** |
| Decode throughput | **2181.8 ± 38.5 GB/s** |

**[S]** It exploits exponent redundancy with fixed-length codes for frequent exponents and an escape path, while retaining incompressible information. The experiments verify bitwise round trips. Its public `codec_gpu.py` is a stateful, calibrated codec; both ends must use the correct codec state. The SGLang/Mooncake serving integration described by the project is out of tree, not a released drop-in integration. [7_lossless_bf16_compression_a_real_result_but_not_a_good_first_optimization_here[0]] [31]

**[I]** This answers “is >200 GB/s lossless activation compression possible?” with **yes, for the measured KV tensors**. It does **not** establish a ratio on Muse's residual, normalized, pooler-output, or router-input hidden states. No verified ratio for your exact communicated tensors was found.

DFloat11 is not that missing evidence: **[S]** it explicitly targets offline-compressed BF16 **weights**, not online activation/KV encoding. FlexLink's reported H800 **26% AR / 27% AG** improvements aggregate NVLink, PCIe, and RDMA; they are not exponent-compression results. [32,33]

### Your bandwidth arithmetic

For remote payload `V = 224 MiB`, use the reported codec rates and ratio as an optimistic proxy:

**[I] Encode every transferred byte:**

`V/613.3 GB/s + V/(1.324 × 350 GB/s) + V/2181.8 GB/s`

`= 0.9975 ms`, versus **0.6711 ms raw**.

That is a clear regression before metadata or SM interference.

**[I] More favorable AG accounting:** each rank encodes its own 32 MiB shard once, then seven destinations reuse it. Charge encode on `V/7`, transfer/decode on `V`:

`(V/7)/613.3 + V/(1.324 × 350) + V/2181.8`

`= 0.6692 ms`.

That saves only **about 1.9 us** versus raw at 350 GB/s, before scheduling, metadata, calibration, and compute contention. At 368.82 GB/s, it is **0.6434 ms compressed versus 0.6368 ms raw**; at 450 GB/s, **0.5566 versus 0.5220 ms**.

**[I] Recommendation:** do not spend your first patch on compression. Reconsider only if your actual communicated hidden states have materially better ratios, or if a measured endpoint bottleneck makes raw transfers much slower than the quoted NVLink rates.

---

## 8. Negative results, bugs, and ways this can fail

1. **[S] NVLS AllGather rank-order corruption existed.** NCCL issue #1906 reports silent corruption with permuted device/rank order on NCCL 2.26.2 / PyTorch 2.7, and reproduction on 2.27.3 / PyTorch 2.8. Maintainers identified a missing user-rank mapping in the single-node NVLS AG path. PR #2377 and later commits address it. **I did not establish which exact 2.30 patch/build includes the fix.** Test rank-tagged data and nontrivial rank mappings; do not assume your wheel is safe solely because its major/minor is newer. [8_negative_results_bugs_and_ways_this_can_fail[0]] [25]
2. **[S] Symmetric-memory multi-stream misuse can deadlock.** One group shares signal-pad state; use its supported stream discipline. Initial rendezvous is host-blocking. Workspace expansion or allocation during graph capture is another avoidable failure mode. [1,2]
3. **[S/I] CE copies are not a reduction.** Replacing RS by “seven pulls” without explicitly reducing produces the wrong result. CE all-to-all plus local reduction adds scratch, HBM traffic, launches, and SM work.
4. **[S/I] Small chunks can lose bandwidth.** PK reports CE granularity sensitivity; TokenWeave shows that smaller RS chunks are less efficient and that decomposing AR into RS+AG can impose substantial overhead. Blindly slicing everything into 1 MiB operations is not supported by the measurements. [9,26]
5. **[S/I] Smaller GEMMs can lose tensor-core efficiency.** PyTorch async-TP and TokenWeave both address wave quantization. Your successful CE overlap can still lose if eight shard GEMMs take much longer than one full GEMM. Measure `sum(chunk_GEMM_times)` as well as overlap. [26,27]
6. **[S] Peer access failure can silently turn into another transport.** The RTX 3090 forum case was host-staged. The H200 NVL deployment had two NVLink islands and IOMMU-related problems; its numbers are not HGX NVSwitch numbers. [11,24]
7. **[I] Your existing expert lending is a competing traffic source.** An isolated activation-copy microbenchmark can overstate the gain when the production CE is simultaneously moving hot-expert weights.
8. **[S/I] “Few lines” is not complete integration size.** PK's “fewer than 50 lines” refers to added device code beyond existing kernels/runtime. SwiftEP is approximately 2500 CUDA/C++ lines. FLUX and Triton-distributed require substantial infrastructure; their complete ports violate your patch/rebuild constraints. [9,28–30]
9. **[S/I] Do not turn published speedups into additive multipliers.** Fast-ulysses removes relayout; TokenWeave combines scheduling and normalization fusion; DWDP changes parallelism and memory placement. None is a clean 1.x multiplier on top of all your existing work.
10. **[I] Reduction/norm fusion requires numerical testing.** Retain explicit BF16 conversions where needed. Test transfer bytes bitwise, reduction behavior under your permitted reordering, greedy outputs, and speculative acceptance behavior.

### Non-English source check

**[S]** A Chinese H800 deployment post includes actual `nvidia-smi nvlink -s` and topology output, showing **26.562 GB/s per listed link** and an **NV8** topology. Its `ib_write_bw` commands measure NIC transport, not NVLink peer-copy performance. It was useful for checking hardware distinctions, but supplies no defensible H200 CE/GEMM multiplier. I have not promoted its generic bandwidth discussion into measurement evidence. [8_negative_results_bugs_and_ways_this_can_fail[1]] [34]

---

## 9. What remains unverified

I could access the three requested forum discussions, the cited papers, relevant repository source, and maintainer replies. The following requested measurements were **not found in a sufficiently matching, verifiable form**:

- A complete **H100/H200 CE-only 1 MiB–1 GiB curve**, with exact test IDs and software, for both isolated and compute-concurrent operation.
- A complete **eight-GPU staggered-ring curve** across that range. The 64 MiB eight-flow result and older cycle-exchange results are only partial substitutes.
- **Several incoming peer copies to one H200**, showing scaling versus serialization at 8–256 MiB, with CE assignment identified.
- An isolated tensor-core GEMM slowdown on **each endpoint**, with simultaneous peer copies, **700 W cap**, clock, and HBM counters reported.
- A reliable **eight-GPU 2–64 KB AG/RS latency table**. The retrieved four-GPU floors and H200 AllReduce rows do not answer that question exactly.
- Exact **32–256 MiB standalone multimem AG/RS times** and an H200 **GB/s-per-SM** curve.
- Muse-specific lossless compression ratios for the actual activation tensors you move.
- Exact correspondence between the inspected **NCCL v2.30.7-1** source and your unspecified NCCL 2.30 patch/build; likewise, the precise version-specific SGLang Muse call-site path.

### The three node experiments that resolve the decision

These are **[I] proposed measurements**, not claimed results:

1. **Transport matrix:** sizes 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 MiB; pairwise CE read/write, eight permutation flows, then 2/4/7-way fan-in. Compare ordinary peer pointers with imported IPC pointers. `nvbandwidth` already contains `device_to_device_memcpy_*_ce`, `all_to_one_*`, and `one_to_all_*` families; inspect the exact test implementation and timing before interpreting aggregate values. [9_what_remains_unverified[0]] [35]
2. **Endpoint interference:** repeat the relevant 32 MiB and 224 MiB schedules with your sustained GEMM on source only, destination only, and both. Record slowest-rank makespan, GEMM duration, copy duration, SM clock, power, HBM traffic, and whether hot-expert lending is active.
3. **Coupled consumer test:** compare stock serial NCCL, zero-CTA CE AG, arrival-driven CE, CE multicast, and a small TMA transport using the **actual GEMM shapes**. Report total pair time and the sum of chunked GEMM times. Include rank-order correctness and TTFT regression checks. A transport winner without this test is not yet a server winner.

---

## 10. Final calculation: 7 × 32 MiB pulls plus a 0.95 ms GEMM

### First distinguish three schedules

**[I] Payload:**

`Vremote = 7 × 32 × 2^20 = 234,881,024 bytes = 224 MiB`.

The gathered tensor, including the local shard, is **256 MiB**.

#### A. Monolithic consumer: no dependent overlap

`T = Vremote / B + 0.95 ms`.

| Rate used | Provenance | Transfer time [I] | Serial pair [I] |
|---|---|---:|---:|
| 350 GB/s | Your current measured collective rate [U] | 0.6711 ms | 1.6211 ms |
| 350.01 GB/s | H100 1 GB TMA result [M], not H200 forecast | 0.6711 ms | 1.6211 ms |
| 368.82 GB/s | H100 1 GB CE result [M], not 32 MiB forecast | 0.6368 ms | 1.5868 ms |
| 376.0 GB/s | H200 64 MiB/eight-flow proxy [M], not under-GEMM CE proof | 0.6247 ms | 1.5747 ms |
| 450 GB/s | Nominal one-direction link ceiling, not achieved payload rate [S/I] | 0.5220 ms | 1.4720 ms |

**[I]** Using 376 instead of 350 saves only **46.4 us**, or about **1.029x on the serial pair**. That is a bandwidth improvement, not the big overlap multiplier.

#### B. Arrival-driven eight-shard consumer

Assume, optimistically:

- the local shard is ready at time zero;
- eight equal GEMM shards still total **0.95 ms**;
- seven equal copies proceed sequentially at effective rate `B`;
- no additional launch, synchronization, memory, or power penalty.

Then each GEMM shard takes `g = 0.95/8 = 0.11875 ms`, and each copied shard takes `c = 32 MiB/B`.

The makespan is:

`Tpipeline = max(0.95 ms, 7c + 0.11875 ms)`.

Full hiding therefore requires:

`B >= 224 MiB / (0.95 - 0.11875) ms = 282.6 GB/s`.

This is stricter than merely dividing 224 MiB by 0.95 ms because the final arriving shard still needs its GEMM.

| Effective concurrent transfer rate | Ideal pipelined pair time [I] |
|---:|---:|
| 376 GB/s | 0.9500 ms |
| 350 GB/s | 0.9500 ms |
| 300 GB/s | 0.9500 ms |
| 250 GB/s | 1.0583 ms |

**[I] Thus, if both CE and TMA sustain at least 282.6 GB/s without harming the consumer, they tie at 0.95 ms.** CE has no further transfer-time win to claim. Its advantage is avoiding communication CTAs and simplifying coarse contiguous movement.

At your 350 GB/s baseline, ideal overlap improves the pair by:

`1.6211 / 0.95 = 1.706x`.

If chunking/contention increases total GEMM time by 10%, a fully hidden result is **1.045 ms**, giving about **1.55x**; at +20%, **1.14 ms**, about **1.42x**. These are sensitivity calculations, not predictions.

#### C. Whole-server throughput

**[I]** Your per-layer prefill ledger sums to approximately **8.85–9.75 ms**. Removing one 0.6711 ms AG per layer, and assuming the saving applies to all prefill time, gives:

`speedup = 1 / [1 - 0.74 × (0.6711/L)]`

`= 1.054–1.059x` at 32 conversations.

If it applies only to the 60% first-turn-prefill share, the corresponding bound is approximately **1.043–1.048x**.

Hiding **all** your 1.5–2.0 ms prefill communication gives an optimistic overall ceiling of roughly **1.14–1.18x**. It is not legitimate to multiply that by the single-AG gain.

**[I] Decode is a different target.** Saving 1 us on each of four collectives in 62 layers saves **248 us per 12 ms verify step**: about **1.021x decode throughput**, but only **1.0046x total throughput** at the 22% decode share. At a 40–55% decode share it is about **1.008–1.012x overall**. Large-tensor CE bandwidth results do not establish that 1 us small-message saving.

### Decision

**Use CE-backed, arrival-pipelined all-gather as the first implementation; retain an arithmetic-capable NVLS/multimem path for reduce-scatter.** Start with existing PyTorch/NCCL facilities, not a new transport runtime.

For the exact H200 case, the supported answer to “which wins, and by how much?” is:

- **Measured exact winner under your conditions: not established.**
- **Best implementation prior: CE for contiguous AG, because it avoids communication CTAs.**
- **Ideal overlap benefit versus your serial 350 GB/s path: 0.671 ms per pair, or 1.706x.**
- **CE-versus-TMA benefit once both are fully hidden: 0 us from transfer time alone.**
- **Plausible overall opportunity from one such AG: about 4–6% as an optimistic bound, not a measured multiplier.**

The decisive missing number is not peak NVLink bandwidth. It is the **concurrent, slowest-rank transfer/GEMM makespan at your power cap, including the cost of splitting the consumer**.

---

## Primary sources and code paths

1. **PyTorch 2.14 symmetric memory documentation:** https://docs.pytorch.org/docs/2.14/symmetric_memory.html
2. **Versioned symmetric-memory implementation:** https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/_symmetric_memory/__init__.py
3. **Versioned NCCL Python bindings:** https://github.com/pytorch/pytorch/blob/v2.14.0/torch/csrc/distributed/c10d/init.cpp
4. **NCCL 2.30.7 buffer registration / zero-CTA requirements:** https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/usage/bufferreg.html ; release notes: https://github.com/NVIDIA/nccl/releases/tag/v2.30.7-1
5. **NCCL 2.30.7 configuration types:** https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/api/types.html
6. **NCCL v2.30.7-1 source:** https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/include/device.h ; https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/graph/tuning.cc ; https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/device/all_gather.h ; https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/device/reduce_scatter.h
7. **NVIDIA NCCL tuning discussion:** https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/
8. **fast-ulysses measured H100/H200 bandwidth and overlap:** https://github.com/triple-mu/fast-ulysses/blob/master/docs/benchmark.md ; implementation/design entry point: https://github.com/triple-mu/fast-ulysses
9. **ParallelKittens paper:** https://arxiv.org/abs/2511.13940 ; PDF tables/figures: https://arxiv.org/pdf/2511.13940
10. **ThunderKittens source and reproduction:** https://github.com/HazyResearch/ThunderKittens/blob/main/include/ops/thread/memory/tile/tma.cuh ; https://github.com/HazyResearch/ThunderKittens/issues/169 ; https://github.com/HazyResearch/ThunderKittens/tree/main/kernels/parallel ; hardware-scoped posts: https://hazyresearch.stanford.edu/blog/2025-09-22-pgl and https://hazyresearch.stanford.edu/blog/2025-11-17-fluffy-kittens
11. **Forum 295894:** https://forums.developer.nvidia.com/t/queueing-device-to-device-peer-memcpy-stalls-concurrent-copy-operations/295894
12. **Forum 365145:** https://forums.developer.nvidia.com/t/three-concurrent-cudamemcpyasync-htod-calls-still-serialized-on-h100-h20-even-when-asyncenginecount-3/365145
13. **Forum 372474:** https://forums.developer.nvidia.com/t/d2h-background-traffic-interferes-with-4-gpu-allpairs-cudamemcpypeerasync-bandwidth/372474
14. **CUDA IPC and multi-GPU semantics:** https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html ; https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html
15. **CUDA simpleIPC sample:** https://github.com/NVIDIA/cuda-samples/blob/master/Samples/0_Introduction/simpleIPC/simpleIPC.cu
16. **TensorRT-LLM DWDP blog and implementation PR:** https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.html ; https://github.com/NVIDIA/TensorRT-LLM/pull/12136 ; runtime path `tensorrt_llm/_torch/pyexecutor/dwdp.py`
17. **Eight-H100 bandwidth and bus-bandwidth definitions:** https://github.com/NVIDIA/nccl-tests/issues/326 ; https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
18. **Eight-H200 NCCL output and maintainer explanation:** https://github.com/NVIDIA/nccl-tests/issues/272
19. **Azure ND H200 v5 measurements:** https://github.com/Azure/AI-benchmarking-guide/blob/main/Azure_Results/ND_H200_v5_results.md
20. **Four-GPU H100 nccl-tests report:** https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/report.md
21. **HGX H100 CUDA peer-bandwidth output:** https://github.com/NVIDIA/nccl/issues/1264
22. **HGX 8×H100 busGrind output:** https://www.icc-usa.com/blog/hgx-8x-h100-benchmarks
23. **Two-H100 nvbandwidth versus send/recv:** https://github.com/NVIDIA/nccl-tests/issues/268
24. **H200 NVL topology and nvbandwidth deployment report:** https://indierouter.ai/blog/h200-part-01-arrival-two-islands/
25. **NVLS AG correctness issue and fix discussion:** https://github.com/NVIDIA/nccl/issues/1906 ; https://github.com/NVIDIA/nccl/pull/2377
26. **TokenWeave paper and source:** https://arxiv.org/abs/2505.11329 ; https://github.com/microsoft/tokenweave ; https://github.com/microsoft/tokenweave/blob/main/csrc/tokenweave_fused_kernels.cu ; integration: `docs/AddTokenWeave.md`
27. **PyTorch async-TP engineering report:** https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487
28. **FLUX paper, code, and performance tables:** https://arxiv.org/abs/2406.06858 ; https://github.com/bytedance/flux ; https://github.com/bytedance/flux/blob/main/docs/performance.md
29. **Triton-distributed paper and code:** https://arxiv.org/abs/2504.19442 ; https://github.com/ByteDance-Seed/Triton-distributed
30. **SwiftEP NSDI '26 paper and source:** https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf ; https://github.com/deepseek-ai/DeepEP/tree/tencent-zcopy
31. **SplitZip paper and public codec:** https://arxiv.org/html/2605.01708v1 ; https://github.com/Intelligent-Microsystems-Lab/SplitZip ; paths `codec_gpu.py`, `bench_codec_throughput.py`, `analyze_bf16_exponent_entropy_qwen32.py`
32. **DFloat11, weights-only scope:** https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf ; https://github.com/LeanModels/DFloat11
33. **FlexLink:** https://arxiv.org/html/2510.15882v1
34. **Chinese H800 topology/engineering post:** https://blog.csdn.net/m0_61864577/article/details/139130528
35. **NVIDIA nvbandwidth test definitions:** https://github.com/NVIDIA/nvbandwidth/blob/main/README.md ; https://github.com/NVIDIA/nvbandwidth/blob/main/testcases.cpp

## References

1. *FlexLink: Boosting your NVLink Bandwidth by 27% without accuracy concern.*. https://arxiv.org/html/2510.15882v1
2. *P2P performance with nccl-tests vs nvbandwidth · Issue #268 · NVIDIA/nccl-tests · GitHub*. https://github.com/NVIDIA/nccl-tests/issues/268
3. *all gather / all reduce showing unidirectional bandwidth peak performance · Issue #326 · NVIDIA/nccl-tests · GitHub*. https://github.com/NVIDIA/nccl-tests/issues/326
4. *Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication
5. *SM memcpy performance concerns on GH200 · Issue #41 · NVIDIA/nvbandwidth · GitHub*. https://github.com/NVIDIA/nvbandwidth/issues/41
6. *nccl-tests/doc/PERFORMANCE.md at master · NVIDIA/nccl-tests · GitHub*. https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
7. [[H200] NCCL's All-reduce Performance Exceed 4th Gen NVLINK Spec. · Issue #272 · NVIDIA/nccl-tests · GitHub](https://github.com/NVIDIA/nccl-tests/issues/272)
8. *SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving*. https://arxiv.org/html/2605.01708v1
9. *H800多机多卡通信带宽测试_h800 nvlink-CSDN博客*. https://blog.csdn.net/m0_61864577/article/details/139130528
10. [[Issue]: `all_gather` returns tensors in incorrect rank order for certain permutation of `CUDA_VISIBLE_DEVICES` and `NCCL_ALGO=NVLS ` (regression in NCCL 2.26.2; NCCL 2.21.5 OK) · Issue #1906 · NVIDIA/nccl · GitHub](https://github.com/NVIDIA/nccl/issues/1906)
11. *fast-ulysses/docs/benchmark.md at master · triple-mu/fast-ulysses · GitHub*. https://github.com/triple-mu/fast-ulysses/blob/master/docs/benchmark.md
12. *HGX 8x H100 NVLINK Benchmarks *. https://www.icc-usa.com/blog/hgx-8x-h100-benchmarks
13. *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)*. https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf
14. *1Introduction*. https://arxiv.org/html/2505.11329
15. *ParallelKittens: Systematic and Practical Simplificationof Multi-GPU AI Kernels*. https://arxiv.org/html/2511.13940
16. *D2H background traffic interferes with 4-GPU allpairs cudaMemcpyPeerAsync bandwidth - CUDA Programming and Performance - NVIDIA Developer Forums*. https://forums.developer.nvidia.com/t/d2h-background-traffic-interferes-with-4-gpu-allpairs-cudamemcpypeerasync-bandwidth/372474
17. *Three concurrent cudaMemcpyAsync(HtoD) calls still serialized on H100/H20 even when asyncEngineCount == 3 - CUDA Developer Tools / CUDA-GDB - NVIDIA Developer Forums*. https://forums.developer.nvidia.com/t/365145
18. *Queueing device-to-device/peer memcpy stalls concurrent copy operations - CUDA / CUDA Programming and Performance - NVIDIA Developer Forums*. https://forums.developer.nvidia.com/t/295894
19. *SwiftEP: Accelerating MoE Inference with Buffer Fusion and TMA Offloading*. https://www.usenix.org/system/files/nsdi26-li-xingyi.pdf
20. *DWDP: Distributed Weight Data Parallelism for High-Performance LLM Inference on NVL72 — TensorRT LLM*. https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog19_DWDP_Distributed_Weight_Data_Parallelism_for_High_Performance_LLM_Inference_on_NVL72.html
21. *nvbandwidth/README.md at main · NVIDIA/nvbandwidth · GitHub*. https://github.com/NVIDIA/nvbandwidth/blob/main/README.md
22. *nvbandwidth/testcases.cpp at main · NVIDIA/nvbandwidth · GitHub*. https://github.com/NVIDIA/nvbandwidth/blob/main/testcases.cpp
23. *pytorch/torch/csrc/distributed/c10d/init.cpp at main · pytorch/pytorch · GitHub*. https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/init.cpp
24. *Types — NCCL 2.30.7 documentation*. https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/api/types.html
25. [[Request] microbenchmark code for ParallelKittens: TMA vs ld/st SM utilization analysis · Issue #169 · HazyResearch/ThunderKittens · GitHub](https://github.com/HazyResearch/ThunderKittens/issues/169)
26. [[Distributed w/ TorchTitan] Introducing Async Tensor Parallelism in PyTorch - torchtitan - PyTorch Forums](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
27. *ml-engineering/network/README.md at master · stas00/ml-engineering · GitHub*. https://github.com/stas00/ml-engineering/blob/master/network/README.md
28. *flux/docs/performance.md at main · bytedance/flux · GitHub*. https://github.com/bytedance/flux/blob/main/docs/performance.md
29. *Issues · NVIDIA/nvbandwidth · GitHub*. https://github.com/NVIDIA/nvbandwidth/issues
30. *h200-cluster-benchmarks/README.md at main · namanadep/h200-cluster-benchmarks · GitHub*. https://github.com/namanadep/h200-cluster-benchmarks/blob/main/README.md
31. *Triton-distributed: Programming Overlapping Kernels on Distributed AI Systems with the Triton Compiler*. https://arxiv.org/html/2504.19442v1
32. *GitHub - waynehacking8/nccl-collectives-bench: NCCL collective benchmarks on an 8×H100 NVSwitch host — busbw vs link budget, NVLS/Ring/Tree, small-message latency floors (eager vs CUDA Graph vs symmetric memory), and the TP-decode comms ceiling they imply. Includes a quiet-box rerun methodology for attribution. · GitHub*. https://github.com/waynehacking8/nccl-collectives-bench
33. *Flux: Fast Software-based Communication Overlap on GPUs through Kernel Fusion*. https://arxiv.org/html/2406.06858
34. *pytorch/torch/csrc/distributed/c10d/init.cpp at v2.14.0 · pytorch/pytorch · GitHub*. https://github.com/pytorch/pytorch/blob/v2.14.0/torch/csrc/distributed/c10d/init.cpp
35. *ThunderKittens/include/ops/thread/memory/tile/tma.cuh at main · HazyResearch/ThunderKittens · GitHub*. https://github.com/HazyResearch/ThunderKittens/blob/main/include/ops/thread/memory/tile/tma.cuh
36. [[None][feat] Add DWDP (Distributed Weight Data Parallelism) support for MoE inference by tianyuz-nv · Pull Request #12136 · NVIDIA/TensorRT-LLM · GitHub](https://github.com/NVIDIA/TensorRT-LLM/pull/12136)
37. *pytorch/torch/distributed/_symmetric_memory/__init__.py at main · pytorch/pytorch · GitHub*. https://github.com/pytorch/pytorch/blob/main/torch/distributed/_symmetric_memory/__init__.py
38. *4.17. Interprocess Communication — CUDA Programming Guide*. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html
39. *Could you please provide reference results? · Issue #50 · NVIDIA/nvbandwidth · GitHub*. https://github.com/NVIDIA/nvbandwidth/issues/50
40. *3.4. Programming Systems with Multiple GPUs — CUDA Programming Guide*. https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html
41. *nccl/src/device/common.h at v2.30.7-1 · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/device/common.h
42. *nccl-collectives-bench/results/report.md at main · waynehacking8/nccl-collectives-bench · GitHub*. https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/report.md
43. *Only ~783GByte/s out of theoretical 900GB/s HGX H100 SXM  Nvlink4 · Issue #1264 · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/issues/1264
44. *Release NCCL v2.30.7-1 Release · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/releases/tag/v2.30.7-1
45. *User Buffer Registration — NCCL 2.30.7 documentation*. https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/usage/bufferreg.html
46. *nccl/src/device/reduce_scatter.h at v2.30.7-1 · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/device/reduce_scatter.h
47. *nccl/src/device/all_gather.h at v2.30.7-1 · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/device/all_gather.h
48. *One Kernel for All Your GPUs · Hazy Research*. https://hazyresearch.stanford.edu/blog/2025-09-22-pgl
49. *Loads and Loads of Fluffy Kittens · Hazy Research*. https://hazyresearch.stanford.edu/blog/2025-11-17-fluffy-kittens
50. *nccl/src/include/device.h at v2.30.7-1 · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/include/device.h
51. *nccl/src/graph/tuning.cc at v2.30.7-1 · NVIDIA/nccl · GitHub*. https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/graph/tuning.cc
52. *pytorch/torch/distributed/_symmetric_memory/__init__.py at v2.14.0 · pytorch/pytorch · GitHub*. https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/_symmetric_memory/__init__.py
53. *NVIDIA NVbandwidth: Your Essential Tool for Measuring GPU Interconnect and Memory Performance | NVIDIA Technical Blog*. https://developer.nvidia.com/blog/nvidia-nvbandwidth-your-essential-tool-for-measuring-gpu-interconnect-and-memory-performance
54. *cuda-samples/Samples/0_Introduction/simpleIPC/simpleIPC.cu at master · NVIDIA/cuda-samples · GitHub*. https://github.com/NVIDIA/cuda-samples/blob/master/Samples/0_Introduction/simpleIPC/simpleIPC.cu
55. *ParallelKittens: Systematic and Practical Simplification of Multi-GPU AI Kernels*. https://arxiv.org/pdf/2511.13940
56. *AI-benchmarking-guide/Azure_Results/ND_H200_v5_results.md at main · Azure/AI-benchmarking-guide · GitHub*. https://github.com/Azure/AI-benchmarking-guide/blob/main/Azure_Results/ND_H200_v5_results.md
57. *TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference*. https://arxiv.org/pdf/2505.11329
58. *Part 1: Arrival on two H200 NVL islands - IndieRouter Blog*. https://indierouter.ai/blog/h200-part-01-arrival-two-islands/
59. *PyTorch Symmetric Memory #*. https://docs.pytorch.org/docs/2.14/symmetric_memory.html
60. *GitHub - microsoft/tokenweave: Accepted to MLSys 2026 · GitHub*. https://github.com/microsoft/tokenweave
61. *GitHub - Intelligent-Microsystems-Lab/SplitZip: SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving · GitHub*. https://github.com/Intelligent-Microsystems-Lab/SplitZip
62. *tokenweave/csrc/tokenweave_fused_kernels.cu at main · microsoft/tokenweave · GitHub*. https://github.com/microsoft/tokenweave/blob/main/csrc/tokenweave_fused_kernels.cu
63. *GitHub - triple-mu/fast-ulysses: Ulysses sequence-parallel all-to-all as a torch custom op, moved by the GPU copy engines into torch symmetric memory. Zero SM usage; 1.66-2.17x over torch.distributed on NVLink. · GitHub*. https://github.com/triple-mu/fast-ulysses
