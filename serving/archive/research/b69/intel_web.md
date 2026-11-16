# b69 web intel: multi-GPU hangs at low/mixed concurrency + 2025-26 prefill/decode ideas

Date: 2026-11-16. Web reading only. Legend: **V** = I read the cited page and the claim is there;
**I** = inferred, or seen only in a search snippet (page not opened, e.g. NVIDIA forums returned HTTP 429).
"Map" lines are always my inference. Fit = how well the mechanism matches our hang
(TP8/EP8 H200, persistent NVFP4 MoE kernel with CTA-to-CTA counters, SP collectives partly on a
high-priority stream, CUDA-IPC expert pulls on a side stream, DFlash 8-token spec decode with CUDA graphs;
the scored run passed c32 but hung ~7 min into the c1/c4 start of the ladder, 300 s watchdog, no traceback).

Local fact (V, grep of our base `sglang/` = release v0.5.23 cut 2026-10-28): the base already has
`SGLANG_SPEC_TP_SYNC` (default `all`, DFlash sites broadcast from rank 0) and
`SGLANG_ENABLE_RANK_CONSENSUS_CHECKER` (default off). It does NOT have `layers/sampling_renorm.py`
(PR #38565, merged 2026-10-31).

## (a) Public reports, grouped by root-cause family

### F0. Rank divergence: by far the most common cause of this exact symptom
- **A1. PyTorch "Flight Recorder" blog**, updated 2026-03-26.
  https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/ (V)
  Claim: "almost all NCCL watchdog timeout errors are caused by collective desync (i.e., mismatch), not
  collective slowness/hang"; >60% are CPU-side (ranks take different code paths, or one rank skips a collective).
  It also names an edge case: collectives from different process groups issued back-to-back can run on the GPU
  in a different order on different ranks. The suggested fix for that is `NCCL_LAUNCH_ORDER_IMPLICIT` (NCCL 2.26).
  Map: our own patches add rank-local decisions (lending choices, online EPLB, SP thresholds, IPC readiness).
  Any decision made from local state or a local clock can split the collective sequence. Fit: **high** (as a class).
- **A2. SGLang #42465** (2026-10-04, open; fix PR #42812). https://github.com/sgl-project/sglang/issues/42465 (V)
  Symptom: TP ranks wedge with GPUs at 100% and no traceback or watchdog output. It happened even with one
  request in flight. Cause: in the speculative verify path, a result copy was "never waited on by forward_stream",
  so a late copy read the next step's values. Ranks diverged by 1-2 tokens. HiCache write-through made it more likely.
  Fix: return copies, not views. Map: we run HiCache together with spec decoding. Any D2H/D2D copy made on a
  side stream and then read without an event wait is the same bug. Fit: **high**.
- **A3. SGLang #33614** (merged 2026-08-30) and **#38565** (merged 2026-10-31). (V)
  https://github.com/sgl-project/sglang/pull/33614 , https://github.com/sgl-project/sglang/pull/38565
  Symptom: under DFlash/DSpark with TP>1, ranks drift and the server hangs at 190-610 s at c32.
  Cause: per-rank sampling decisions. FlashInfer top-p/top-k renorm uses float atomics, so it is nondeterministic.
  Fix: #33614 broadcasts rank 0's decisions (`gamma+3` broadcasts per step, about +0.6% verify time).
  #38565 switches to deterministic renorm when TP>1. Map: our base has the broadcast (SpecTpSync `all`).
  Verify that our flags and env do not set `SGLANG_SPEC_TP_SYNC=off` or `init`, and that our patches add no
  new per-rank sampled value. Fit: **medium** (likely already covered).
- **A4. SGLang #44976** -> #45817 (2026-10-18). https://github.com/sgl-project/sglang/pull/44976 (V)
  Symptom: silent hang, or a "DeepGEMM grid sync timeout"; 13 of 42 starts hung, and once after the server was ready.
  Cause: an output was allocated on a side stream (single-batch overlap) but `record_stream`-ed on the forward
  stream. Pool reuse then depended on per-rank stream progress, so ranks grew the symmetric pool differently.
  Ranks that grew it blocked in `ncclCommWindowRegister`, while the others entered a kernel with an in-kernel
  cross-rank barrier. Fix: record the tensor on the stream that produced it.
  Map: very close to our pattern of a side-stream IPC pull plus a kernel that spins on flags. Allocator
  behaviour that differs per rank, together with any collective or registration, gives the same cycle.
  Fit: **high**.
- **A5. TRT-LLM #14986** (2026-06-05). https://github.com/NVIDIA/TensorRT-LLM/pull/14986 (V)
  At small graph batch sizes, a per-rank KV capacity check returned None on some ranks only. Those ranks skipped
  `forward()` while the others blocked in collectives: a permanent hang with no Python output. Fix: a cross-rank
  assert before entering forward. Map: any "skip if this rank has nothing to do" path at small batch (an empty
  SP shard, zero routed tokens, no lending this pass) must be decided identically on all ranks. Fit: **medium-high**.

### F1. Collectives on different streams / communicators
- **A6. NCCL #217** (2019-05) + NCCL docs on using multiple communicators. (V)
  https://github.com/NVIDIA/nccl/issues/217 , https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html
  The maintainer says: "There is no guarantee that two NCCL operations will be able to make progress concurrently".
  Collectives on two streams can deadlock even when every rank issues them in the same order: GPU0 runs A first
  and has no SMs left for B, while GPU1 does the opposite. Docs: before 2.26 you needed one global order of all
  communication. `NCCL_LAUNCH_ORDER_IMPLICIT=1` (2.26+, default 0) orders the kernels of *different
  communicators* by host launch order, and the host order must still match on every rank.
  Map: our SP all-gather/reduce-scatter on the high-priority stream plus TP collectives on the main stream form
  exactly this pattern. A rank-dependent cross-stream interleave (timing, low load) is enough. Fit: **high**.
- **A7. SGLang #22620** (2026-04-12, closed unmerged). https://github.com/sgl-project/sglang/pull/22620 (V)
  A weight-update broadcast started while TP all-reduces from in-flight forwards were still running:
  "two communicators contend on the same device simultaneously and neither can make progress".
  Fix: synchronize the streams and run a CPU barrier before touching weights.
  Map: our expert lending moves weights per pass. If the pull or its handshake uses any collective, a second
  communicator, or a flag that a peer's in-flight kernel must set, this is the analogue. Fit: **medium-high**.
- **A8. NCCL lazy connection setup (`NCCL_RUNTIME_CONNECT`, 2.22+, default 1).** (V doc; hang link I)
  https://developer.nvidia.com/blog/memory-efficiency-faster-initialization-and-cost-estimation-with-nvidia-collective-communications-library-2-22/
  Connections for an algorithm are created the first time that algorithm is needed. Small messages at c1/c4 can
  pick a different algorithm/protocol than c32 did, so connection setup (allocation plus peer exchange) happens
  mid-run while our side streams are busy. No public report ties this to a hang. Cheap test:
  `NCCL_RUNTIME_CONNECT=0`. Fit: **low-medium**.

### F2. Peer memory (CUDA IPC/P2P) next to NCCL or persistent kernels
- **A9. NVSHMEM docs, "NVSHMEM and the CUDA model".** https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html (V)
  "If both PEs execute the wait_kernel first, it can result in a deadlock". "The CUDA runtime may insert a device
  synchronization between kernels". Kernels on separate streams can run in any order. A kernel that waits on
  another GPU holds SMs while blocking its stream.
  Related (I, forum snippet): the default `CUDA_DEVICE_MAX_CONNECTIONS` is 8. With more streams than that,
  streams share hardware queues (undocumented heuristic), which creates false dependencies. A spinning kernel can
  then sit in front of the kernel that would release it.
  Map: count our streams (main, SP high-priority, IPC side, HiCache, NCCL internal, PyNCCL, custom AR).
  More than 8 is likely. Fit: **medium-high**.
- **A10. Implicit synchronization from IPC and allocation calls** (I). An older NCCL troubleshooting page says a
  CUDA call from another thread "may wait for the first NCCL kernel to complete and prevent the second one from
  being launched". A PyTorch forum post reports implicit sync around `cudaIpcOpenMemHandle`. DFCCL
  (arXiv 2303.06324) finds deadlock risk is more sensitive to implicit GPU synchronization than to collective
  disorder. NVIDIA forum: a peer memcpy queued behind a long kernel stalls later copies on other streams.
  Map: any `cudaIpcOpenMemHandle`/`cudaFree`/`empty_cache`/first-time `cudaMalloc` on the lending path while a
  collective or a flag-spinning kernel is pending. Fit: **medium**.

### F3. Persistent kernels that assume co-residency / forward progress
- **A11. CUDA lazy loading** (doc, V) + **SGLang #33642** (2026-08-05, open; V).
  https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html ,
  https://github.com/sgl-project/sglang/issues/33642
  Doc: lazy loading has been the default since CUDA 12.2 (Linux). "A deadlock can occur if cross-kernel
  synchronization is required, but kernel execution has been serialized." Fix: preload every kernel that must run
  concurrently, with `cudaFuncGetAttributes()`, or set `CUDA_MODULE_LOADING=EAGER`.
  #33642: all 8 schedulers hung in `cuModuleLoadData` on the first spec verify, after a 300 s watchdog with no
  Python error. The kernel ran outside the CUDA graph and was "lazily JIT-loaded on the first real request".
  Map: kernels reached only at small M (c1/c4 paths, non-graph prefill/extend, the IPC pull kernel, SP kernels at
  small token counts) load on first use, while a persistent or NCCL kernel on another stream may be spinning.
  Our earlier "first-use JIT compile" trap is the same family. Fit: **high**.
- **A12. MagiAttention, "How to ensure kernels actually overlap"** (2026-02-15). (V)
  https://sandai-org.github.io/MagiAttention/docs/main/blog/kernel_overlap.html
  If compute saturates the SMs, a comm kernel on another stream "finds no idle SMs to execute on". Fixes:
  `sm_margin`, which must be at least the comm kernel's SMs for cluster/cooperative comm kernels, and a
  "KernelBarrier": comm kernels `arrive()` at launch and a 1-thread spin kernel holds compute until they do.
  `TORCH_NCCL_HIGH_PRIORITY` is "less reliable on Hopper". They advise against `CUDA_DEVICE_MAX_CONNECTIONS=1`.
  Map: a grid of one CTA per SM is only safe if every CTA is resident. NCCL CTAs from the high-priority SP stream
  or IPC-pull CTAs can take SMs first. Resident CTAs then spin on counters that non-resident CTAs will never
  bump until the other kernel finishes, and that kernel may itself wait on a peer that is stuck the same way.
  Fit: **high**.
- **A13. Spin-flag bugs in shipped persistent kernels** (all V unless noted):
  FlashInfer #3053 / SGLang #23402 (2026-04 to 06): a Lamport-flag all-reduce spun forever, but only under
  piecewise CUDA graph replay (not eager or decode graphs). Fix: disable PCG for that backend; bitwise sentinel
  check (PR #3304). https://github.com/flashinfer-ai/flashinfer/issues/3053
  FlashInfer #8095 (merged 2026-10-31): a persistent MegaMoE task ring hung when timing was perturbed (time
  slicing, profiler) because a reader picked up "a task word from another lap of the task ring". Fix: tag each slot
  with its lap/epoch. https://github.com/flashinfer-ai/flashinfer/pull/8095
  NVIDIA forum 388082 (I, snippet only): a GEMM's CTAs spin on a semaphore that reads 0 after their own red.add,
  only under CUDA graph replay. Hypothesis: the semaphore is zeroed in the prologue without grid sync.
  Cohere megakernel post (V): counters are "zeroed before each step"; "a counting barrier releases when N threads
  arrive without checking which threads those were", so a wrong arrival count deadlocks much later.
  Map: audit how our MoE kernel resets its counters (memset node vs in-kernel zeroing vs epoch) and whether an
  earlier launch can still be touching them. Use epoch tags rather than zeroing. Fit: **high**.

### F4. Programmatic dependent launch (PDL)
- **A14. TRT-LLM #22287** (2026-11-15) + **whisper.cpp #4175** (2026-11-13). (V)
  https://github.com/NVIDIA/TensorRT-LLM/pull/22287 , https://github.com/ggml-org/whisper.cpp/issues/4175
  #22287: an NVFP4 GEMM's scale-factor warp skipped the dependent-grid wait, so it read stale activation scales.
  Stale reads appeared in 52, 95 and 100 of 100 runs at M=1, 4 and 16. The race was hidden until a neighbouring
  kernel stopped serializing the stream. #4175: loads after `griddepcontrol.wait` compiled to `ld.global.nc`
  still return stale data. Fix: `__ldcg`. CUDA guide (I, snippet): relying on PDL concurrency "is unsafe and can
  lead to deadlock"; if the primary never triggers, the trigger happens implicitly when it exits.
  Map: if anything around our MoE kernel uses PDL (FlashInfer/sgl-kernel ops often do), counter or route-row
  reads before the wait, or through `.nc`, give wrong data or a counter that never reaches its target.
  This changes with M and with neighbouring kernels. Fit: **medium**.

### F5/F6. CUDA graph replay vs eager, and batch-size-dependent kernel paths
- **A15. FlashInfer #5015** -> vLLM PR #51538 (2026-08/09). https://github.com/flashinfer-ai/flashinfer/issues/5015 (V)
  With spec decode (q_len>1), a decode batch padded up to a captured graph size never returned (GPU at 96%,
  host idle). A padded slot had `seq_len == 0`, which produced a negative length read as uint32. One CTA then took
  the multi-CTA path while its peers had exited early, and it waited forever on an inter-CTA barrier.
  Workaround: capture every reachable batch size. Fix: clamp at the producer and guard in the kernel.
  Map: at c1-c4, batch sizes like 3 get padded to a captured size. Padded rows reach our MoE kernel (expert ids,
  route rows, counts) and our attention. A padded or zero-token row must never change how many arrivals a
  CTA waits for. Fit: **high**.
- **A16. FlashInfer #6061** (merged 2026-10-13). https://github.com/flashinfer-ai/flashinfer/pull/6061 (V)
  The small-M decode route hung "within a few hundred CUDA-graph replays when other GPU work ran between launches".
  Cause: an mbarrier arrive was ordered before a wait, so the parity aliased. Fit: **medium** (the same class
  appears only under interleaved side-stream work, as with our IPC stream).
- **A17. FlashInfer #4637** (2026-08-20, open). https://github.com/flashinfer-ai/flashinfer/issues/4637 (V)
  A persistent NVFP4 MegaMoE livelocked at first forward only when routing mass concentrated on one rank's
  experts; uniform routing was fine. Not reproduced on newer main. Map: c1 routing is maximally skewed (few
  experts, many with zero tokens, some ranks idle). Test our kernel with all tokens on one rank and with zero
  tokens on a rank. Fit: **medium-high**.
- **A18. NCCL "Using NCCL with CUDA Graphs".** https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html (V)
  Whether a launch is graph-captured "must be uniform over all ranks". Mixing captured and eager is supported,
  but graphs over several communicators launched from one thread "can contribute to the deadlocks".
  Map: SP prefill is eager while decode is graphed. A rank that falls back to eager when its peers replay the
  graph (e.g., a bs-dependent `can_run_graph` using rank-local state) hangs. Fit: **medium**.

Low-fit items seen and skipped: vLLM #48486 (symmetric-memory all-reduce hangs under nsys capture, no root cause),
vLLM #43811 (DEP8 graph hang, no root cause), DeepEP #548 (signal width), the SGLang prefill delayer
(#32454; it is opt-in, for DP attention only).

### What this suggests we check (ordered by evidence x fit, no judge runs needed)
1. Run the rig with `SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1` on a c1 -> c4 ladder. Also add `assert_same` on
   lending/EPLB decisions, SP split sizes and the graph-vs-eager choice per pass (A1-A5, A18).
2. Preload all custom kernels at startup (`cudaFuncGetAttributes` on every variant), or set
   `CUDA_MODULE_LOADING=EAGER`. Warm up every bs 1..8 and every small-extend shape both in and out of the graph (A11).
3. MoE kernel invariants: arrivals per CTA must not depend on token counts (zero-token experts, padded rows,
   an idle rank); counters should use epoch/lap tags; no zeroing in the prologue (A13, A15, A17).
4. Co-residency: limit the grid to the SMs actually free (`sm_margin`), or use a cooperative launch, or use
   dynamic tile tickets so a CTA only waits on work held by CTAs already running (A12).
5. Cross-stream order: make the SP stream and the main stream issue collectives in a fixed order, enforced by
   events. If they use separate communicators, try `NCCL_LAUNCH_ORDER_IMPLICIT=1`. For the IPC side stream,
   record every tensor on the stream that produced it and never call IPC open/close or free while a collective is
   pending (A4, A6, A7, A10).
6. Cheap environment A/Bs on the rig: `NCCL_RUNTIME_CONNECT=0`, `CUDA_DEVICE_MAX_CONNECTIONS=32`,
   and turning PDL off for our kernels (A8, A9, A14).

## (b) New 2025-26 work for our two regimes

### Prefill (16K chunks, TP/SP, MoE, 8x H100/H200)
- **LMSYS, GLM-5.3-Flash on H200 PD** (2026-11-01). https://www.lmsys.org/blog/2026-11-01-glm53-h200-pd (V)
  The step "32K prefill chunks + Async-TP" (all-gather overlapped with projection GEMMs, `SGLANG_CP_KDA_ASYNC_TP`)
  took 35.7K -> 43.6K input tok/s (+22%, combined, not ablated). Fused SwiGLU+FP8-quant took 6.76 -> 3.19 ms per
  8K-token pass. Tuning MoE tiles on real routing samples gave +3.1% decode. FP8 activation transport cut payload
  by 47.5%, but it is lossy, so it is out for us. Applies: the chunk-size + async-TP pairing, and real-route tile tuning.
- **Layered prefill** (MLSys 2026 oral, arXiv 2510.08055). https://arxiv.org/abs/2510.08055 (I, snippet + session page)
  Chunked prefill re-streams expert weights for every chunk, up to 39% extra memory traffic. Scheduling by layer
  groups instead of token chunks cuts TTFT by up to 70%. Applies mostly when chunks are small or prefill shares a
  pass with decode; at 16K the reload is mostly amortized.
- **TokenWeave** (MLSys 2026, 8x H100). (I, poster snippet) A fused AR+RMSNorm is 1.34-1.39x faster than the
  separate ops from 64 to 32K tokens. Wave-aware token splitting for overlap gives up to 1.29x latency and 1.26x
  throughput. Applies to the TP all-reduce + norm in decode and non-SP prefill.
- **PK, arXiv 2511.13940** (Hopper/Blackwell). (I, snippet) Intra-SM overlap is preferred for GEMM+RS when
  granularities align. Reported vs its own baselines: up to 2.33x DP/TP, 4.08x SP, 1.22x EP.
- **MagiAttention overlap blog** (A12, V): the KernelBarrier trick (comm kernels claim SMs first, then compute
  launches) is a deterministic way to get the overlap our SP pipelining (patch-P) relies on. It also avoids the
  co-residency hazard of A12, at the cost of a tiny spin kernel.
- **vLLM SP pass docs** (I, snippet): the SP pass alone gives nothing; the gains come from fused AG+GEMM / GEMM+RS,
  and SP pays off only above a token threshold. This matches our finding that SP should be gated by size.

### Decode (1-4 requests, spec decode, MoE)
- **EcoSpec, arXiv 2607.12696** (2026-07, 8x H200, lossless). https://www.alphaxiv.org/abs/2607.12696 (V)
  Verify cost tracks the union of experts activated by the verified tokens. Choosing draft nodes by
  P/(marginal new experts) gives, at bs1, 1.22 -> 1.36x (Qwen3-235B, greedy) and 1.14 -> 1.31x (GPT-OSS-120B)
  over EAGLE-3. The predictor costs about 4 ms per step; an oracle gives about the same results.
  Applies: cap our DFlash verify length per step when the extra tokens add many new experts.
- **EVICT, arXiv 2605.00342** (2026-05/09, lossless, training-free). https://arxiv.org/abs/2605.00342 (V, abstract)
  Truncates the draft before verify using drafter confidence vs offline-profiled verify cost: up to 2.35x over AR,
  1.21x average over EAGLE-3. Applies directly as an adaptive verify width for the 8-token block at c1-c4.
- **"Why speculative decoding works better than predicted on sparse MoE"** (NeurIPS 2026 poster). (I, abstract)
  Fine-grained MoEs show higher spec speedup at low batch: routing overlap across draft tokens and L2 hits make
  unique-expert verify cost sub-linear. Supports keeping long verify blocks at c1.
- **MonoMoE, arXiv 2609.04244** (Amazon, 2026-08, H200, FP8 block). https://www.alphaxiv.org/abs/2609.04244 (V)
  A single persistent MoE kernel (route, top-k, quant, gate/up, act, down, reduce) with readiness flags, for B<=8.
  Up to 1.54x at op level vs Triton grouped GEMM at B=1 and -18.7% TPOT; gains narrow at TP8.
- **Cohere megakernel** (2026-09-08, 30B MoE BF16, 1x H100). https://cohere.com/blog/megakernels (V)
  bs1 reaches 292 tok/s, 62% of speed-of-light, vs vLLM's 185 (1.58x); 1.32x at bs8 with real routing. Design:
  one block per SM, global counters zeroed per step, `__nanosleep(20)` spin. TP/EP is listed as future work.
- **TEMPO, arXiv 2608.13057** (2026-08). https://www.alphaxiv.org/abs/2608.13057 (V)
  In EP decode the bottleneck GPU is "routinely 1.5-2x the mean". Per-expert time is flat up to about 156-168
  tokens because it is weight streaming. Cost model: t = max(a + b*G, c + beta*N), with G = activated expert
  replicas and N = tokens. Result: +4-6% throughput, p99 TPOT -15.6% (Qwen3-235B). Applies: expert lending at
  c1-c4 should balance G (activated experts per rank), not token counts.
- **METRO, arXiv 2512.09277** (2025-12). https://arxiv.org/abs/2512.09277 (V, abstract)
  Balancing activated experts instead of tokens cuts decode latency by 11-22% vs EPLB. The same objective applies.
- **LMSYS DFlash on Spec V2** (2026-06-15). https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/ (V)
  Qwen3.5-397B-A17B on 8x B200 at c1: >4.3x over baseline and 1.5x over MTP. Spec V2 overlap scheduling adds
  +33% at c32 (dense 8B). The GLM-5.3 post (above) measured DFlash2 block8 drafting at 3.15 ms vs MTP's 9.13 ms,
  with acceptance 7.03.

## Top takeaways
1. Public evidence says a no-traceback watchdog hang under TP is almost always rank divergence (A1-A5). Run the consensus checker on a c1->c4 rig ladder before suspecting kernels.
2. Lazy module loading plus spinning kernels is a documented deadlock (A11, matches SGLang #33642). Preload or use EAGER loading, and warm up every small-M path.
3. Padded graph rows and zero-token experts at bs 1-4 caused real inter-CTA barrier hangs (A15, A17). Our MoE kernel's arrival counts must not depend on token counts, and counters should use epochs, not zeroing (A13).
4. Two streams of collectives (SP high-priority + TP main), side-stream allocations, and IPC pulls need one fixed cross-rank order and producer-stream lifetimes (A4, A6, A7). One-CTA-per-SM grids need an SM margin or cooperative launch (A12).
5. Upside to bank after the fix: adaptive verify width by marginal expert cost (EVICT/EcoSpec, +7-21% at bs1) and lending that balances activated experts (TEMPO/METRO).
