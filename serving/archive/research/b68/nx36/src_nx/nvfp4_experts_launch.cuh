// Host entry points of the routed NVFP4 expert kernel (nvfp4_experts.cuh).
#pragma once

#include "nvfp4_experts.cuh"
#if ROW_SLOTS_N == 1
#include "nvfp4_experts_routes.cuh"
#endif

namespace sglang {

namespace {

// The weights and the per-device scratch every entry point takes.
struct ExpertOperands {
  // The banks: the 32 local experts, then up to RMAX replica rows (copies of other ranks' experts).
  tvm::ffi::TensorView w13;               // [rows, 512, 32, 1152] uint8 packed gate/up weights
  tvm::ffi::TensorView w2;                // [rows, 256, 32, 1152] uint8 packed down weights
  tvm::ffi::TensorView w13_scale;         // [rows] fp32, 128 x the BF16 global scale of the gate/up weights
  tvm::ffi::TensorView w2_scale;          // [rows] fp32, 128 x the BF16 global scale of the down weights
  tvm::ffi::TensorView post_norm_weight;  // [4096] fp32, applied before the post-expert norm
  tvm::ffi::TensorView inter;             // [2 * (SCRATCH_PAIRS + 1), 4096] bf16 scratch, 0xFFFF between calls
  tvm::ffi::TensorView zbuf;              // as inter
  tvm::ffi::TensorView token_tiles;       // uint8 scratch for the packed operand tiles
  tvm::ffi::TensorView inter_tiles;       // as token_tiles
  tvm::ffi::TensorView prev_routes;       // [2 * SCRATCH_PAIRS] uint8 scratch
  tvm::ffi::TensorView ctrl;              // [1024] int32 scratch, zero at first use
};

// Checks the operands and fills what every launch of a call shares; maps: the [4] tensor maps of the two weight
// banks, for normal and wide W units.
inline Params shared_params(
    const ExpertOperands& ops,
    host::SymbolicDevice& device,
    int64_t local_start,
    int64_t num_blocks,
    CUtensorMap* maps) {
  using namespace host;

  auto tile_bytes = SymbolicSize{"tile_bytes"};
  auto bank_rows = SymbolicSize{"bank_rows"};
  TensorMatcher({bank_rows, NMT1, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(ops.w13);
  TensorMatcher({bank_rows, NMT2, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(ops.w2);
  TensorMatcher({bank_rows}).with_dtype<fp32_t>().with_device(device).verify(ops.w13_scale).verify(ops.w2_scale);
  const int64_t rows = bank_rows.unwrap();
  CHECK_HOST(rows >= NEXP && rows <= NEXP + RMAX) << "bank rows = " << rows;
  TensorMatcher({HD}).with_dtype<fp32_t>().with_device(device).verify(ops.post_norm_weight);
  TensorMatcher({2 * (SCRATCH_PAIRS + 1), HD})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(ops.inter)
      .verify(ops.zbuf);
  TensorMatcher({tile_bytes}).with_dtype<uint8_t>().with_device(device).verify(ops.token_tiles).verify(ops.inter_tiles);
  TensorMatcher({2 * SCRATCH_PAIRS}).with_dtype<uint8_t>().with_device(device).verify(ops.prev_routes);
  TensorMatcher({1024}).with_dtype<int32_t>().with_device(device).verify(ops.ctrl);
  CHECK_HOST(tile_bytes.unwrap() >= static_cast<int64_t>(MAXPAIRS + TILE_PAD_ROWS) * 2 * HD)
      << "tile scratch too small: " << tile_bytes.unwrap();
  CHECK_HOST(num_blocks > 0 && num_blocks <= MAX_CTAS) << "num_blocks = " << num_blocks;

  static const auto encode_tiled = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  // Not behind a static: a function-local static here is one object for every build in the process.
  RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  // [m-tile row][granule][1152 B] views of the two weight banks (8-byte elements); a box is one granule of a W
  // unit's m-tile rows: 16 (maps 0, 1) or, for wide units, 8 (maps 2, 3).
  for (int i = 0; i < 4; i++) {
    const int b = i & 1;
    const auto& bank = b == 0 ? ops.w13 : ops.w2;
    const cuuint64_t dims[3] = {GRAN / 8, 32, static_cast<cuuint64_t>(rows) * (b == 0 ? NMT1 : NMT2)};
    const cuuint64_t strides[2] = {GRAN, 32 * GRAN};
    const cuuint32_t box[3] = {GRAN / 8, 1, static_cast<cuuint32_t>(i < 2 ? WMT : WMT_WIDE)};
    const cuuint32_t elem_strides[3] = {1, 1, 1};
    const CUresult res = encode_tiled(
        &maps[i],
        CU_TENSOR_MAP_DATA_TYPE_UINT64,
        3,
        bank.data_ptr(),
        dims,
        strides,
        box,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }

  Params p{};
  p.xp = static_cast<uint8_t*>(ops.token_tiles.data_ptr());
  p.ip = static_cast<uint8_t*>(ops.inter_tiles.data_ptr());
  p.local_start = static_cast<int>(local_start);
  p.rr = 0;
  p.w1 = static_cast<const uint8_t*>(ops.w13.data_ptr());
  p.w2 = static_cast<const uint8_t*>(ops.w2.data_ptr());
  p.gs1 = static_cast<const float*>(ops.w13_scale.data_ptr());
  p.gs2 = static_cast<const float*>(ops.w2_scale.data_ptr());
  p.postw = static_cast<const float*>(ops.post_norm_weight.data_ptr());
  p.inter = static_cast<__nv_bfloat16*>(ops.inter.data_ptr());
  p.zbuf = static_cast<__nv_bfloat16*>(ops.zbuf.data_ptr());
  p.ctrl = static_cast<int*>(ops.ctrl.data_ptr());
  p.prevr = static_cast<uint8_t*>(ops.prev_routes.data_ptr());
  return p;
}

#if NBORROW_N
// The borrow tables (rows j: slot NEXP + j) and their four maps, encoded as the banks' are.
inline void borrow_params(
    tvm::ffi::TensorView bw13,
    tvm::ffi::TensorView bw2,
    tvm::ffi::TensorView bw13_scale,
    tvm::ffi::TensorView bw2_scale,
    host::SymbolicDevice& device,
    Params& p,
    CUtensorMap* maps) {
  using namespace host;
  auto rows = SymbolicSize{"borrow_rows"};
  TensorMatcher({rows, NMT1, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(bw13);
  TensorMatcher({rows, NMT2, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(bw2);
  TensorMatcher({rows}).with_dtype<fp32_t>().with_device(device).verify(bw13_scale).verify(bw2_scale);
  const int64_t n = rows.unwrap();
  CHECK_HOST(n >= 1 && n <= NBORROW) << "borrow rows = " << n;
  void* sym = nullptr;
  cudaDriverEntryPointQueryResult status;
  RuntimeDeviceCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
  const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  for (int i = 0; i < 4; i++) {
    const int b = i & 1;
    const auto& bank = b == 0 ? bw13 : bw2;
    const cuuint64_t dims[3] = {GRAN / 8, 32, static_cast<cuuint64_t>(n) * (b == 0 ? NMT1 : NMT2)};
    const cuuint64_t strides[2] = {GRAN, 32 * GRAN};
    const cuuint32_t box[3] = {GRAN / 8, 1, static_cast<cuuint32_t>(i < 2 ? WMT : WMT_WIDE)};
    const cuuint32_t elem_strides[3] = {1, 1, 1};
    const CUresult res = encode(&maps[i], CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, bank.data_ptr(), dims, strides, box,
        elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }
  p.bw1 = static_cast<const uint8_t*>(bw13.data_ptr());
  p.bw2 = static_cast<const uint8_t*>(bw2.data_ptr());
  p.bgs1 = static_cast<const float*>(bw13_scale.data_ptr());
  p.bgs2 = static_cast<const float*>(bw2_scale.data_ptr());
}
#endif

}  // namespace

#if ROW_SLOTS_N == 1

/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, for calls of several
/// launches: a launch is filled with local routes (one row each), not with tokens.
/// \param hidden_states [T, 4096] bf16, already through the pre-expert norm.
/// \param topk_ids [T, 8] int32 global expert ids.
/// \param topk_weights [T, 8] fp32 routing weights.
/// \param route_table int32 scratch of RouteTable::ints(T) elements.
/// \param w13, w2, w13_scale, w2_scale, post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl
/// see ExpertOperands.
/// \param out [T, 4096] bf16; tokens without a local route get zeros.
/// \param local_start first global expert id of this rank.
/// \param num_blocks persistent grid size: the device's SM count, at most MAX_CTAS.
inline void muse_spark_nvfp4_experts_route_rows_forward(
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView route_table,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView post_norm_weight,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView zbuf,
    tvm::ffi::TensorView token_tiles,
    tvm::ffi::TensorView inter_tiles,
    tvm::ffi::TensorView prev_routes,
    tvm::ffi::TensorView ctrl,
    tvm::ffi::TensorView out,
    int64_t local_start,
#if NBORROW_N
    int64_t num_blocks,
    tvm::ffi::TensorView borrowed_w13,
    tvm::ffi::TensorView borrowed_w2,
    tvm::ffi::TensorView borrowed_w13_scale,
    tvm::ffi::TensorView borrowed_w2_scale) {
#else
    int64_t num_blocks) {
#endif
  using namespace host;

  auto num_tokens = SymbolicSize{"num_tokens"};
  auto table_ints = SymbolicSize{"route_table"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_tokens, HD}).with_dtype<bf16_t>().with_device(device).verify(hidden_states).verify(out);
  TensorMatcher({num_tokens, TOPK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({num_tokens, TOPK}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
  TensorMatcher({table_ints}).with_dtype<int32_t>().with_device(device).verify(route_table);
  const int64_t total_tokens = num_tokens.unwrap();
  CHECK_HOST(total_tokens > 0) << "no tokens";
  CHECK_HOST(table_ints.unwrap() == RouteTable::ints(total_tokens))
      << "route_table has " << table_ints.unwrap() << " elements, need " << RouteTable::ints(total_tokens);
  const RouteTable table(static_cast<int*>(route_table.data_ptr()), total_tokens);

  CUtensorMap maps[4];
  Params p = shared_params(
      {w13, w2, w13_scale, w2_scale, post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl},
      device,
      local_start,
      num_blocks,
      maps);
#if NBORROW_N
  CUtensorMap bmaps[4];
  borrow_params(borrowed_w13, borrowed_w2, borrowed_w13_scale, borrowed_w2_scale, device, p, bmaps);
#endif
  const auto* ids = static_cast<const int*>(topk_ids.data_ptr());
  const auto* weights = static_cast<const float*>(topk_weights.data_ptr());
  const int layout_tokens = static_cast<int>(total_tokens), layout_start = static_cast<int>(local_start);
  const auto chunks = static_cast<uint32_t>(table.num_chunks);
  LaunchKernel(chunks, CHUNK_TOKENS, device.unwrap())(route_counts_kernel, ids, layout_tokens, layout_start, table);
  LaunchKernel(1, 32, device.unwrap())(route_chunks_kernel, layout_tokens, table);  // one warp: slots e, NEXP + e
  LaunchKernel(chunks, CHUNK_TOKENS, device.unwrap())(route_starts_kernel, ids, layout_tokens, layout_start, table);
  LaunchKernel(1, 32, device.unwrap())(route_experts_kernel, table);
  LaunchKernel(chunks, CHUNK_TOKENS, device.unwrap())(
      route_rows_kernel, ids, weights, layout_tokens, layout_start, table);
  p.M = MAXM;
  p.dqgrab = 2;  // as the 8-slot builds above one token
  p.x = static_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.token_rows = table.token_rows;
  p.launch_tokens = table.launch_tokens;
  p.launch_counts = table.launch_counts;
  for (int64_t launch = 0; launch < table.num_launches; launch++) {
    p.launch = static_cast<int>(launch);
    p.ids = table.row_ids + launch * MAXM;
    p.topw = table.row_weights + launch * MAXM;
    p.row_token = table.row_token + launch * MAXM;
#if NBORROW_N
    LaunchKernel(static_cast<uint32_t>(num_blocks), NTHREADS, device.unwrap(), SMEM_BYTES)(
        moe_kernel, p, maps[0], maps[1], maps[2], maps[3], bmaps[0], bmaps[1], bmaps[2], bmaps[3]);
#else
    LaunchKernel(static_cast<uint32_t>(num_blocks), NTHREADS, device.unwrap(), SMEM_BYTES)(
        moe_kernel, p, maps[0], maps[1], maps[2], maps[3]);
#endif
  }
}

#else

/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts.
/// \param hidden_states [M, 4096] bf16, already through the pre-expert norm; M <= MAXM (MAX_CALL_TOKENS in the
/// A-only builds): larger calls take the route-row build.
/// \param topk_ids [M, 8] int32 global expert ids.
/// \param topk_weights [M, 8] fp32 routing weights.
/// \param w13, w2, w13_scale, w2_scale, post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl
/// see ExpertOperands.
/// \param out [M, 4096] bf16.
/// \param replica_table [33] int32, see replica_moves; its entries name rows of the banks past the first 32.
/// \param local_start first global expert id of this rank.
/// \param num_blocks persistent grid size: the device's SM count, at most MAX_CTAS.
inline void muse_spark_nvfp4_experts_forward(
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView replica_table,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView post_norm_weight,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView zbuf,
    tvm::ffi::TensorView token_tiles,
    tvm::ffi::TensorView inter_tiles,
    tvm::ffi::TensorView prev_routes,
    tvm::ffi::TensorView ctrl,
    tvm::ffi::TensorView out,
    int64_t local_start,
    int64_t num_blocks) {
  using namespace host;

  auto num_tokens = SymbolicSize{"num_tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_tokens, HD}).with_dtype<bf16_t>().with_device(device).verify(hidden_states).verify(out);
  TensorMatcher({num_tokens, ROW_SLOTS}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({num_tokens, ROW_SLOTS}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
  TensorMatcher({1 + MAXRANKS * RMAX}).with_dtype<int32_t>().with_device(device).verify(replica_table);
  const int64_t total_tokens = num_tokens.unwrap();
  // One launch: the route lists live in shared memory (MAXM tokens), and the A-only builds hold fewer.
#ifdef A_PATH_ONLY
  constexpr int64_t max_tokens = MAX_CALL_TOKENS;
#else
  constexpr int64_t max_tokens = MAXM;
#endif
  CHECK_HOST(total_tokens <= max_tokens) << "this build takes at most " << max_tokens << " tokens";
  if (total_tokens == 0) {
    return;
  }

  CUtensorMap maps[4];
  Params p = shared_params(
      {w13, w2, w13_scale, w2_scale, post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl},
      device,
      local_start,
      num_blocks,
      maps);
  p.M = static_cast<int>(total_tokens);
  p.dqgrab = p.M == 1 ? 1 : 2;
  p.x = static_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
  p.ids = static_cast<const int*>(topk_ids.data_ptr());
  p.topw = static_cast<const float*>(topk_weights.data_ptr());
  p.rep = static_cast<const int*>(replica_table.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  LaunchKernel(static_cast<uint32_t>(num_blocks), NTHREADS, device.unwrap(), SMEM_BYTES)(
      moe_kernel, p, maps[0], maps[1], maps[2], maps[3]);
}

#endif

}  // namespace sglang
