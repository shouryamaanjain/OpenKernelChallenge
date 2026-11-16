# Batch 71 job 3: the fence lead, settled from primary sources

## 1. What PTX requires

PTX ISA, the memory consistency model §8.6 "Proxies" (docs.nvidia.com/cuda/parallel-thread-execution; read V):

> "A _proxy fence_ is required to synchronize memory operations across different _proxies_."

- `.async.bulk` operations (TMA) access memory through the async proxy (§8.6's list of non-generic accesses).
- §8.9.5 (proxy-preserved base causality order) requires, for accesses in different proxies, a proxy fence on the
  causality path between them.
- No exception is made for an mbarrier between them, or for the read-then-write (WAR) direction.

So formally, a generic-proxy read of shared memory followed (through any barrier) by a TMA write to the same bytes needs
`fence.proxy.async.shared::cta` on the path, issued by the reading thread before its release (I: the section states
the rule in general; it gives litmus tests for aliases, not this pair).

The reverse direction is covered implicitly. PTX says completion of a bulk async copy is followed by an implicit
generic-async proxy fence, and Triton's Gluon tutorial (V) relies on that: no fence after the mbarrier wait of a TMA
load.

## 2. What CUTLASS does at consumer release (V, current `main`)

`include/cutlass/pipeline/sm90_pipeline.hpp`, `PipelineTmaAsync`:

```cpp
  // Consumer signalling Producer of completion
  // Ensures all blocks in the Same Row and Column get notifed.
  CUTLASS_DEVICE
  void consumer_release(uint32_t stage, uint32_t skip = false) {
    detail::pipeline_check_is_consumer(params_.role);
    empty_barrier_ptr_[stage].arrive(dst_blockid_, is_signaling_thread_ & (!skip));
```

- **No proxy fence** in `producer_acquire`, `producer_commit` (a no-op on TMA), `consumer_wait` or
  `consumer_release`. The only fence in the file is `fence_barrier_init`.
- **The register-sourced mixed-input mainloop also has none.**
  `include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp` copies one operand from
  shared memory to registers with ordinary copy atoms (generic proxy), then calls
  `pipeline.consumer_release(smem_pipe_release); // UNLOCK smem_pipe_release, done _computing_ on it` after
  `warpgroup_wait`. `fence_view_async_shared` and `fence.proxy` appear nowhere in that file. NVIDIA's own production
  code uses exactly our release pattern without a fence.

## 3. The dev-discuss post (V)

"Race conditions in persistent kernels", dev-discuss.pytorch.org/t/race-conditions-in-persistent-kernels/3355,
16 Apr 2026. Its pattern is **(a) threads read shared memory, then TMA loads new data into the same buffer.** It does
not cover generic writes then a TMA store. Its example:

```cpp
int my_val = smem[tid];
cuda::ptx::fence_proxy_async(cuda::ptx::space_shared); // <-- THIS IS REQUIRED!
__syncthreads();
if (tid == 0) { tma_load(smem, gmem); }
```

- **Ordering:** "fence first, syncthreads second".
- **Observed:** "spurious wrong outputs"; no GPU named. Fixed in FBGEMM and torchao.
- **What it excludes:** GEMMs are said to be fine because their tiles are consumed by `wgmma` / `tcgen05`, which read
  through the async proxy.
- **What it does not cover:** the release in the post is `__syncthreads()`. It does not discuss mbarrier
  empty / full pipelines or CUTLASS, and cites no PTX text or NVIDIA confirmation.

## 4. Our release pattern (`nvfp4_experts.cuh` in snap-X9; V)

**The three release points.** Each ends with `mbar_arrive_lane0(empty)`:
- **L1455, the A path:** weights read with `ld.shared` and dequantized, the token tile read with `ldmatrix`
  (generic proxy), consumed by `mma.sync`, then the arrive.
- **L1484, the wide stage:** `wgmma` with smem descriptors (async-proxy reads), then `wg_wait<0>()`, then the
  arrive. Its register A-operands come from earlier generic reads that the `wgmma` issue consumed.
- **L1565, the W path:** the same shape as L1484.

The producer waits on that barrier (L893, L947) and refills the slot by TMA.

**The arrive is `mbarrier.arrive.relaxed.cta`** (`nvfp4_experts_ptx.cuh` L28-33): not even a release, and no proxy
fence before it.

**Verdict:**
- **Formally (PTX §8.6):** the A path's generic `ld.shared` / `ldmatrix` reads followed by the producer's TMA write
  are a cross-proxy pair with no proxy fence on the path. Our pattern **does match a documented requirement**. The
  wide and W paths' `wgmma` operand reads are async-proxy and need nothing beyond `wg_wait<0>`.
- **In practice, the window is closed by data dependence.** On every path, each generic read of the slot has its
  value consumed (by `mma.sync`, the dequant, or a `wgmma` issue) before the warp issues the arrive. Instructions
  issue in order and a consumer cannot issue before its operands have returned, so no read is still in flight when
  the producer can start the next TMA.
- **This is the difference from the post's example**, where `my_val` is not used before the barrier and the load can
  still be pending. It also matches what CUTLASS's mixed-input mainloop relies on.

**Evidence:** your 630K-call fuzzer with 63K bit-identical replays would have shown a frequent failure. It cannot
rule out a rare one, but the dependence argument says there is no window to be rare in.

**Recommendation:**
- No action for the Nov 17 / 18 trees.
- In a later tree, if wanted: `fence.proxy.async.shared::cta` (or the lighter
  `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster`) before each `mbar_arrive_lane0` on the A
  path, executed by every lane before lane 0's arrive. That is three instructions on the release path. Verify the SASS
  diff and time it. That brings it into formal compliance; I expect no measurable change in outputs.

**Sources:**
- PTX ISA §8.6 / §8.9.5: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
- CUTLASS `sm90_pipeline.hpp`: https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/pipeline/sm90_pipeline.hpp
- CUTLASS mixed-input mainloop:
  https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp
- The post: https://dev-discuss.pytorch.org/t/race-conditions-in-persistent-kernels/3355
- Triton Gluon TMA tutorial: https://triton-lang.org/main/getting-started/tutorials/gluon/tma.html
