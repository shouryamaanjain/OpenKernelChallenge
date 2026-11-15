# Batch 48 job 1: review of the two-launch pack (`snap-S1/.../muse_spark/expert_lending.cuh`)

**Verdict:** no race, overflow or edge-case bug (V). Three conventions nits, plus one finding outside this file
(job 2, item 0).

## Correctness (V)
**Shared memory and barriers:**
- `count_kernel`: `warp_taken[w]` is written by lane 0 of each warp (:115). `__syncthreads()` (:116) comes before
  thread 0 sums.
- `pack_kernel`: `warp_taken[warp]` (:162, lane 0 of each warp) and `blocks_before` / `all_taken` (:175-178, lane 0
  of warp 0) are all written before the single `__syncthreads()` (:180), and all reads come after it.
- Each shared word is written once per launch, so there is no write-after-read.
- Every thread reaches both `__ballot_sync(0xffffffff)` calls, because out-of-range rows vote false rather than
  returning (:113, :160-161).

**The two launches agree:** both compute "taken" as `row < num_rows && taken_slot(...) >= 0` with the same
arguments on the same grid (:113 vs :160).

**`block_taken` is read only after the count launch has finished:** same stream, and `LaunchKernel` defaults to
`use_pdl = false` (utils.cuh:392).

**Slots are written exactly once:**
- taken slots by their row's thread (:181-187);
- tail slots `[all_taken, num_slots)` by grid-stride (:188-191);
- the two ranges are disjoint.

**Edge cases:**

| Case | Behaviour |
|---|---|
| rows not a multiple of 256 | the tail threads vote false |
| `num_slots < taken` | the `slot < num_slots` guard drops the excess silently, and the tail loop is empty. This cannot happen while `num_slots = counts[expert]`. An optional device assert would turn a future misuse into a crash rather than lost routes |
| `num_rows == 0`, `num_slots > 0` | one block (:252), `block_taken[0] = 0`, all slots get defaults, `ids` / `weights` never dereferenced |
| `num_slots == 0` | early return (:250) |

**Bounds:**
- Per-block counts are ≤ 256.
- `before` / `all` / slot bases are int32, so they need taken < 2^31.
- Row and element indices are int64 (`row * kTopK`).
- The grid is `uint32(div_ceil(rows, 256))`.
- All of these hold far beyond any pass size.
- The look-back is O(grid) per block, so O(grid²) per launch: 64 blocks at 16K rows. Trivial.

**Workspace lifetime (V, torch semantics plus this repo's allocator path):**
- `ffi::alloc_workspace_tensor` goes through `TVMFFIEnvTensorAlloc`, which is torch's caching allocator, on the
  current stream (`add-jit-kernel` skill, `ffi.h` section). The launches use `TVMFFIEnvGetStream`, i.e. the same
  stream.
- When the launcher returns, the block goes back to that stream's free pool. The caching allocator hands a freed
  block only to a later allocation on the same stream (cross-stream reuse needs `record_stream`). So any reuse is
  stream-ordered after the pack launch.
- `readback` and `pull` have their own pools: `readback` allocates only host memory in `.cpu()`, and `pull`
  allocates nothing.
- `empty_cache()` frees with `cudaFree`, which synchronizes. The `cudaMallocAsync` backend frees stream-ordered.
- Same pattern as the in-tree fp8-blockwise and convrot launchers.
- The comment at :253 is accurate.

## Conventions (`add-jit-kernel` skill)
1. **`__launch_bounds__(kPackThreads)` is missing** on both new kernels. The old pack kernel had it.
   - Both size `warp_taken[kPackWarps]` from the constant, so they are only correct at `blockDim.x == 256`.
   - Add `__launch_bounds__` plus `static_assert(kPackThreads % kWarpThreads == 0 && kPackThreads <= 1024)`.
2. **Lane / warp:** `threadIdx.x % kWarpThreads` / `/ kWarpThreads` (:115, :158). The skill prefers
   `device::get_lane_id()` when the value feeds an address. Here it only feeds masks and shared indices, so this is
   cosmetic.
3. **Tests:** the skill requires them under `test/registered/kernels/ops/moe/` with `register_*_ci`.
   `rig/tests/lending_ops_check.py` (401/0) is outside the tree. For the PR, move a derived-property subset in:
   mask plus pack partition every route exactly once; slot order equals row order; defaults past the last taken row.
- **Fine:** ASCII; Doxygen on the exported kernels and launchers; `const T* __restrict__`; fixed-width ints; validation
  in `TensorMatcher`.
- **Also fine:** the `MAX_LENT_EXPERTS` assert in the wrapper.
