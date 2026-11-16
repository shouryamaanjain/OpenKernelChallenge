# b70 web intel: prefill overlap, low-concurrency MoE decode, multi-GPU hang classes (2026-11-16)

Web reading only, generic queries. NEW items only (anything in intel.md, b68/ or b69/intel_web.md is skipped).
**V** = I read the cited page (V2 = a secondary summary of the paper); **I** = snippet or my inference. Gains are the
authors' claims. Fit: 8x H200, TP8 attention + EP8 NVFP4 persistent experts, SP prefill at 16K, DFlash block 8,
judge NCCL 2.30.7, torch 2.14.1+cu130.

## (c) Hang / deadlock classes (first: a hang zeroes a scored run)

**C1. CUDA local-memory (stack) reconfiguration as a hang source.** NCCL env doc, `NCCL_SET_STACK_SIZE` (since 2.9,
default 0): "Set CUDA kernel stack size to the maximum stack size amongst all NCCL kernels ... may avoid a CUDA
memory reconfiguration on load. Set to 1 if a hang occurs due to CUDA memory reconfiguration."
https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html (V). NVIDIA forum 363079 (I, snippet; page
returned 429): "CUDA context level resources require a synchronization to resize", a stream sync never returned
while a persistent kernel ran, fixed by exercising the device-allocation APIs before the persistent launch.
- Map (I): the first launch of a kernel that needs more per-thread local memory (spills, local arrays, printf,
  device malloc) than any kernel so far makes the driver grow the local-memory pool, which waits for running work.
  If a flag-spinning kernel (persistent MoE, custom AR, an NCCL kernel waiting on a peer) is resident, this rank
  stalls and its peers spin: the same no-traceback watchdog signature as lazy loading. **EAGER module loading does
  not cover it** (it is a launch-time resize, not a load).
- Check: `cuobjdump -res-usage` over every loaded cubin/.so (ours, sgl_kernel, flashinfer, Triton cache) for the max
  `STACK`/`LOCAL`; make that kernel (and every small-M variant) run once in warm-up before the first measured
  request; add `NCCL_SET_STACK_SIZE=1`. Fit **high** (cheap, matches a c1/c4-only first-use hang).

**C2. What EAGER does and does not cover (CUDA env-var appendix).**
https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html (V)
- `CUDA_MODULE_DATA_LOADING`: "Lazy data loads can require context synchronization"; if unset it inherits
  `CUDA_MODULE_LOADING`, so the V8 `EAGER` block also makes data loading eager.
- "Eager module loading also disables Lazy Function Finalization (LFF) unless `CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION`
  is set to 1"; eager finalization "can use multiple CPU threads and its results are eligible for the compute cache".
- `CUDA_DEVICE_MAX_CONNECTIONS` (1-32, default 8) sets compute and copy queues; `CUDA_DEVICE_MAX_COPY_CONNECTIONS`
  (CC >= 8.0) overrides the copy count alone.
- Map: the V8 block is sound unless someone sets `CUDA_MODULE_DATA_LOADING=LAZY` or the LFF variable. What is left is
  C1 and runtime-compiled modules (Triton, nvrtc, late `load_jit`). Fit **high** (confirms V8; no change).

**C3. Mooncake PR #1755 (merged 2026-03-31): a second, independent lazy-load hang, and the blocked op was a copy.**
https://github.com/kvcache-ai/Mooncake/pull/1755 (V). First-collective hangs on NVLink: the first reduce kernel loaded
lazily and became a "tail kernel" behind a resident spin kernel; **a `cudaMemcpyAsync` on another stream stayed
blocked** until the spin kernel was released. Fix: `preloadReduceKernels()` with `cudaFuncGetAttributes()` before the
first collective; a standalone repro `cuda_tail_preload_deadlock_demo.cu` is in the PR.
- Map: our CUDA-IPC expert pull is a copy on a side stream next to spinning kernels. Fit **high**. With EAGER this
  exact path is closed for startup-loaded modules; the repro is a ready rig test for any module loaded after ready.

**C4. Stream memory ops (`cuStreamWaitValue32` / `cuStreamWriteValue32`) can deadlock across streams.**
Driver API "Stream Memory Operations": "Improper use of these APIs may deadlock the application"; "Synchronization
ordering established through these APIs is not visible to CUDA"; express the order "with CUDA-visible dependencies
such as events" too. https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html (V). Forum 353972 (I):
a wait/write cross-stream fence deadlocked; an NVIDIA reply says ordering is the programmer's job and suggests
`cudaStreamWaitEvent`. MPI-forum hybrid WG note, 2021 (I): hardware can interleave several streams on one channel,
so a queued wait blocks a later write from another stream on the same channel.
- Map: b48's hand-rolled CE collectives (WriteValue seq + peer flag copy + WaitValue) are exactly this pattern.
  With > 8 live streams (main, SP high-priority, IPC, HiCache, NCCL internal, PyNccl, custom AR, draft) streams alias
  onto 8 queues. Rules if it ships: one event edge for every memop edge; never issue a WaitValue on a queue that also
  carries the WriteValue it depends on; A/B `CUDA_DEVICE_MAX_CONNECTIONS=32` and `CUDA_DEVICE_MAX_COPY_CONNECTIONS=32`
  on the rig. Fit **high if the CE design ships**, otherwise low.

**C5. Green contexts: hard SM partitions for co-residency and overlap.** CUDA guide 4.6 (V):
https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/04-special-topics/green-contexts.html ; NVIDIA
blog 2026-10-06 (V): https://developer.nvidia.com/blog/control-how-your-gpu-shares-work-with-green-contexts/ ;
torch API (V): `torch.cuda.green_contexts.GreenContext.create(num_sms=, workqueue_scope=, workqueue_concurrency_limit=)`,
`.set_context()`, `.Stream()`, marked beta (docs 2.12-2.15).
- Facts: on CC 9.0 partitions are multiples of 8 SMs (min 8; 2 with `..._IGNORE_SM_COSCHEDULING`); driver API since
  CUDA 12.4, runtime/`SMPartition.split` needs driver + bindings 13.1+; `cudaDevWorkqueueConfigScopeGreenCtxBalanced`
  gives each context non-overlapping work queues; graph nodes take the execution context of the capturing stream.
  Blackwell numbers: a critical kernel in an 8-SM context 0.007 ms vs 0.140 ms on a high-priority stream vs 3.727 ms
  at equal priority. Caveat: "concurrent execution of independent GPU work is not guaranteed"; HBM is not partitioned.
- Map: persistent expert kernel in a (132-k)-SM context with its grid sized to it; SP collectives, IPC pulls and NCCL
  in a k = 8-16 SM context. That removes "another kernel took the SMs my CTAs wait for" by construction and makes
  patch-P style overlap deterministic. Unknown: the judge's driver version. Fit **medium-high** (rig test first).

**C6. NCCL launch-order knobs (env doc above, V).** `NCCL_LAUNCH_RACE_FATAL` (2.26, default 1) turns host threads
racing to launch on one device into a fatal error. `NCCL_GRAPH_STREAM_ORDERING` (2.30, default 1): NCCL serializes
its kernels during capture; keep the default. `NCCL_LEGACY_CUDA_REGISTER` (default 0): registering plain
`cudaMalloc` buffers "can possibly cause a hang". Map: with b69's `NCCL_LAUNCH_ORDER_IMPLICIT=1`, a second launching
thread (HiCache, IPC helper) fails loudly instead of hanging. Fit **medium**.

**C7. Async-proxy fence race in persistent TMA kernels.** PyTorch dev-discuss, 2026-04-16:
https://dev-discuss.pytorch.org/t/race-conditions-in-persistent-kernels/3355 (V). When shared memory is read by
ordinary threads and then refilled by TMA, a `fence.proxy.async` (shared) is needed after the reads and before the
barrier that releases the slot ("fence first, syncthreads second"). Without it they saw spurious wrong outputs;
compute-sanitizer misses it; fixed in FBGEMM and torchao. wgmma readers are safe (own fences).
- Map (I, quick grep of wt-j `nvfp4_experts.cuh`): consumers read stage weights/tokens with `ldmatrix` (generic proxy),
  then arrive on the slot's empty barrier (`:1331`, `:1360`); the producer then TMA-refills (`:769-797`). The only proxy
  fence present is `fence.proxy.async.global` (`:830`). A `fence.proxy.async.shared::cta` before the empty-barrier
  arrive is cheap (once per stage per warp). Symptom would be rare non-bit-exact outputs, not a hang.
  Fit **medium** (losslessness).

**C8. Low fit, seen.** Forum 341549 (I): a cooperative launch starts only when the whole grid fits, turning partial
residency into a wait. "Finding deadlocks in CuTe kernels with SPIN" (blog 2026-05-26, I): model-checks mbarrier
protocols, B200 CuTe DSL only. NCCL 2.31.2 notes (V,
https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-31-2.html): its hang fixes (PXN teardown; first CE
collective on 2 ranks, #2241, B200, also on 2.30.7, gone with NVLS off) and #2198 (cross-node RMA) miss our setup.
No public note on torch's stream for blocking collectives; keep the local torch 2.14 reading.

## (a) Prefill at 8K-32K-token chunks

**A1. Libra (ICLR 2026): hot-expert replication with next-layer prefetch, SGLang, 8x H200.** V2:
https://en.papernotes.org/ICLR2026/llm_efficiency/libra_effective_yet_efficient_load_balancing_for_large-scale_moe_inference/
Split each MoE layer into local tokens and remote tokens; replicate hot experts and shard remote tokens over replicas.
A lookahead predictor runs the next layer's gate on the current hidden state (70-90% accurate vs 11-44% for Lina's
table). Expert copies use torch SymmetricMemory with even/odd double buffers, so layer i+1's copies overlap layer i's
grouped GEMM; planning runs during the local part. Prefill throughput up to +19.2% over the best baseline; latency
13.61 (SGLang) / 11.33 (Lina) / 9.07 (Libra) relative units (-33% vs SGLang). Prefill only (PD-disaggregated).
- Map: this is our lending with the pull moved one layer early. A predicted plan only changes where an expert runs,
  so outputs stay bit-identical if the kernel is placement-invariant (our lending rule already requires that). A
  misprediction costs only balance. Fit **high**.

**A2. MegaFlux (arXiv 2610.00671, 2026-09-30): replication decided inside the persistent MoE kernel.** V2:
https://www.emergentmind.com/papers/2610.00671 . On-device planner, per-GPU replica budget, router unchanged;
**replicas start computing as their weights arrive**, which hides 56-76% of the transfer (forward). MoE forward 1.45x
geo-mean (peak 2.14x), prefill e2e 1.13-1.26x vs fixed placement (vLLM, 8x B200, CuTeDSL MegaMoE base).
- Map: for a lent expert, let its first W tiles start when their bytes land (per-tile ready flags) instead of waiting
  for the whole pull. Fit **medium-high** (idea); Blackwell-only code.

**A3. PROBE (arXiv 2602.00509, V abstract).** Distilled lookahead gate; replication bounded by a "hiding window";
up to 1.32x lower prefill latency, 1.26x decode throughput. Fit medium (a planner constraint for lending).

**A4. FlashInfer SM90 mixed-input MoE (W4A16), SGLang PR #24816 (merged 2026-05-13).**
https://github.com/sgl-project/sglang/pull/24816 (V). FP4/INT4 weights to BF16 through an LDSM + lookup-table
pipeline before a warp-specialized GEMM; `--moe-runner-backend flashinfer_mxfp4` (MXFP4 checkpoints; K multiple of
128). H100, hidden 4096 / inter 2048 / 256 experts / top-6, vs Marlin: M=1024 +7%, 2048 +28%, 4096 +36%, 8192 +24%;
Marlin wins by 12-15% at M <= 64.
- Map: an outside yardstick at our per-launch token counts, and the LUT conversion is a candidate for our dequant
  instruction budget (E14: it grows with N). It likely will not load our NVFP4 (16-element, E4M3-scale) checkpoint as
  is. Fit **medium**.

**A5. Fused GEMM + collective, sized.** Triton-distributed (arXiv 2504.19442; https://arxiv.org/html/2504.19442v3, V;
code ByteDance-Seed/Triton-distributed): 8x H800 NVSwitch, AG+GEMM 1.42x vs PyTorch+NCCL (1.09x vs FLUX), GEMM+RS
1.28x (1.30x vs FLUX), all-to-all 1.18x / 1.44x vs DeepEP; kernel level only. FLUX (arXiv 2406.06858, I): up to 1.66x
prefill vs vLLM on 8 GPUs. vLLM AsyncTP pass (I): 7-10% e2e, SM90, hidden >= 8192. cuBLASMp (V,
https://docs.nvidia.com/cuda/cublasmp/usage/tp.html): AG+MM / MM+RS / MM+AR with `SPLIT_MULTICAST` on CC 9.0, no numbers.
Map: ~1.3-1.4x per fused AG/RS op around our attention projections; new dependencies, not this week. Fit low-medium.

**A6. Parallelism variants (V, abstracts).** ZeRO-Prefill (arXiv 2605.02960, rev. 2026-10-27): "AsyncEP" all-gathers
expert weights (overlapped) instead of activations, 1.34-1.37x real / 1.59x long-context on Qwen3-235B; it only pays
if a layer's expert bytes per rank < the 16K-row RS/AG bytes. Shift Parallelism (arXiv 2509.16495): TP <-> Ulysses SP
by batched tokens (default 256), up to 1.51x faster responses vs TP-only; it confirms our size-gated SP. Fit low.

## (b) Decode at 1-4 requests with speculative decoding

**B1. DDTree (arXiv 2604.12989, 2026-04): a draft tree from one DFlash pass.** https://arxiv.org/html/2604.12989 (V);
code https://github.com/liranringel/ddtree . Best-first heap over the per-position distributions under a node budget,
one verify pass with an ancestor-only mask (SDPA, since FA2 has no tree mask). 8x H200 (sharded eval), block 16:
Qwen3-Coder-30B-A3B HumanEval 6.09x -> 8.22x (tau 8.02 -> 10.72); Qwen3-8B MATH-500 5.56x -> 7.52x; speedup peaks at
256-512 nodes on these small targets. Greedy verification follows the target's rule (lossless in greedy).
- Map: at c1 our verify is expert-bytes-bound; a 256-node tree touches most of the 256 experts, so the budget would
  be ~12-24 nodes chosen by marginal expert cost (EcoSpec). Needs tree attention and tree KV handling in the DFlash
  verify path. Fit medium (c1 only), high effort.

**B2. BASTION (arXiv 2605.29727, NeurIPS 2026).** https://arxiv.org/abs/2605.29727 (V, abstract). Budget-aware tree for
block-diffusion drafters: an acceptance surrogate from path confidence plus an online roofline latency model; stops
growing when marginal gain < verify cost. Up to 6.61x vs AR, +39% vs block-diffusion baselines. The online cost model
is the part we could use. Fit medium-low.

**B3. TRT-LLM blog 26 (DeepSeek-V4 agentic, undated, ~May 2026).** V:
https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.md
A custom router GEMM for 1-16 rows (BF16 in, FP32 logits out, no casts): about 8 -> 3 us per layer; one kernel for
MoE input prep replaced six ops; empty iterations skip the gather/broadcast collectives after a request-count probe;
CTX returns prompt ids so GEN does not retokenize. Map: at 62 layers, 5 us per layer is ~0.3 ms per verify step
(~2-3% at c1) if our router is still a cuBLAS GEMM plus casts (compare E18-2). Fit medium.

**B4. RaMP (arXiv 2604.26039, V abstract).** A polymorphic MoE kernel picks its tile config on the GPU from the real
routing split: 1.45x vs vLLM's offline autotuner at >= 128 tokens, TPOT up to 1.11x under TP/EP. Map: c32 verify
(256 rows) could pick geometry from per-launch route counts; nothing at c1-c4. Fit medium-low.

**B5. PRESERVE (arXiv 2501.08192, V abstract).** Prefetch weights/KV into L2 during communication: up to 1.6x e2e on
non-NVIDIA accelerators. Map: HBM idles during each c1 all-reduce; an L2 prefetch of the next weight shard (H200 L2
50 MB) is untested on Hopper. Fit low-medium.

**B6. Low fit, seen:** Alpha-MoE (Hopper FP8 W8A8 persistent MoE; FP8 activations are not lossless). SwiftSpec
(arXiv 2506.11309, I: separate draft/target GPUs, 1.75x). FlashFormer (arXiv 2505.22758, I: dense, single GPU).
TRT-LLM blog 20 (graph-size spacing: no effect at <= 128 concurrency). arXiv 2607.02518 (chunk 3072 with PP4).

## Top takeaways (ranked by expected value for us)
1. Hang hardening beyond EAGER: run every custom kernel variant once (including the max local-memory one) before
   ready, and set `NCCL_SET_STACK_SIZE=1`. Local-memory resize is a launch-time sync that EAGER does not cover (C1-C3).
2. Do not ship stream-memop CE collectives without an event edge for every memop edge. A/B 32 compute + copy
   connections on the rig (C4).
3. Lending: start the pull one layer ahead with a lookahead gate (Libra: 70-90% accurate, +19% prefill) and let lent
   tiles start as their bytes land (MegaFlux: 56-76% of the transfer hidden). Outputs are unchanged (A1-A2).
4. Green contexts (torch beta API) give the persistent expert kernel a fixed SM set. That fixes co-residency and makes
   SP overlap deterministic; first check the judge's driver supports it on the rig (C5).
5. Cheap correctness and speed checks: add a `fence.proxy.async.shared::cta` before the empty-slot arrive after
   `ldmatrix` reads (C7); compare our router and the LUT FP4 dequant against B3 and A4.
