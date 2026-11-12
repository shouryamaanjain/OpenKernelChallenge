"""Generate the SGLang JIT kernel source from the stripped kernel-track source.

    python3 mk_cuh.py   ->  wt-moe/python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh
Input: moe_sf_stripped.cu (mk_sf.py + unifdef). Replaces the torch-extension includes and the
host wrapper with SGLang JIT ones; the device code is unchanged.
"""
src = open("moe_sf_stripped.cu").read().lstrip("\n")
OUT = "/home/ubuntu/okc-work/serving/wt-moe/python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"

inc_old = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
"""
assert src.startswith(inc_old)
inc_new = """// Routed NVFP4 experts of one Muse Spark expert-parallel rank as one persistent kernel.
//
// Replaces align + Marlin gate/up GEMM + SiLU + Marlin down GEMM + post-expert finalize
// for the W4A16 path on Hopper. Weights stay NVFP4 (repacked by pack_muse_spark_nvfp4_experts);
// every BF16 rounding point of that chain is kept, so results differ only by fp32 sum order.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

// Measured on H200 (kernel-track labs); re-tune when the pipeline changes.
#define DEPTHF 2
#define DQ_GRAB 1
#define DQ_PER_CTA 6
#define DQ1_PER_CTA 1
#define STAG2 300
#define MPL2
#define IDXORD
#define FASTD1
"""
src = inc_new + src[len(inc_old):]
assert src.count("\nnamespace {\n") == 1
src = src.replace("\nnamespace {\n", "\nnamespace sglang {\n// Internal linkage: several builds of this file are loaded into one process.\nnamespace {\n")
i = src.index("}  // namespace\n\nvoid moe_forward(")
src = src[:i] + r"""}  // namespace

/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts.
/// \param hidden_states [M, 4096] bf16, already through the pre-expert norm.
/// \param topk_ids [M, 8] int32 global expert ids.
/// \param topk_weights [M, 8] fp32 routing weights.
/// \param w13 [32, 512, 32, 1152] uint8 packed gate/up weights of the local experts.
/// \param w2 [32, 256, 32, 1152] uint8 packed down weights.
/// \param w13_scale [32] fp32, 128 x the BF16 global scale of the gate/up weights.
/// \param w2_scale [32] fp32, 128 x the BF16 global scale of the down weights.
/// \param post_norm_weight [4096] fp32 post-expert norm weight (applied before the norm).
/// \param inter, zbuf [2 * (kMaxPairs + 1), 4096] bf16 scratch, 0xFFFF between calls.
/// \param token_tiles, inter_tiles uint8 scratch for the packed operand tiles.
/// \param prev_routes [2 * kMaxPairs] uint8 scratch; ctrl [1024] int32 scratch, zero at first use.
/// \param out [M, 4096] bf16.
/// \param local_start first global expert id of this rank.
/// \param num_blocks persistent grid size, the device's SM count.
inline void muse_spark_nvfp4_experts_forward(
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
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
  auto tile_bytes = SymbolicSize{"tile_bytes"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_tokens, HD}).with_dtype<bf16_t>().with_device(device).verify(hidden_states).verify(out);
  TensorMatcher({num_tokens, TOPK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({num_tokens, TOPK}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
  TensorMatcher({NEXP, NMT1, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(w13);
  TensorMatcher({NEXP, NMT2, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(w2);
  TensorMatcher({NEXP}).with_dtype<fp32_t>().with_device(device).verify(w13_scale).verify(w2_scale);
  TensorMatcher({HD}).with_dtype<fp32_t>().with_device(device).verify(post_norm_weight);
  TensorMatcher({2 * (MAXPAIRS + 1), HD}).with_dtype<bf16_t>().with_device(device).verify(inter).verify(zbuf);
  TensorMatcher({tile_bytes}).with_dtype<uint8_t>().with_device(device).verify(token_tiles).verify(inter_tiles);
  TensorMatcher({2 * MAXPAIRS}).with_dtype<uint8_t>().with_device(device).verify(prev_routes);
  TensorMatcher({1024}).with_dtype<int32_t>().with_device(device).verify(ctrl);
  CHECK_HOST(tile_bytes.unwrap() >= static_cast<int64_t>(MAXPAIRS + WMAXN * 160) * 2 * HD)
      << "tile scratch too small: " << tile_bytes.unwrap();
  CHECK_HOST(num_blocks > 0) << "num_blocks = " << num_blocks;
  const int64_t total_tokens = num_tokens.unwrap();
  if (total_tokens == 0) {
    return;
  }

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
  // [m-tile row][granule][1152 B] views of the two weight banks (8-byte elements); a box is 16 rows x 1 granule.
  CUtensorMap maps[2];
  for (int b = 0; b < 2; b++) {
    const auto& bank = b == 0 ? w13 : w2;
    const cuuint64_t dims[3] = {GRAN / 8, 32, static_cast<cuuint64_t>(NEXP) * (b == 0 ? NMT1 : NMT2)};
    const cuuint64_t strides[2] = {GRAN, 32 * GRAN};
    const cuuint32_t box[3] = {GRAN / 8, 1, WMT};
    const cuuint32_t elem_strides[3] = {1, 1, 1};
    const CUresult res = encode_tiled(
        &maps[b],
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

  Params p;
  p.xp = static_cast<uint8_t*>(token_tiles.data_ptr());
  p.ip = static_cast<uint8_t*>(inter_tiles.data_ptr());
  p.local_start = static_cast<int>(local_start);
  p.rr = 0;
  p.w1 = static_cast<const uint8_t*>(w13.data_ptr());
  p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
  p.gs1 = static_cast<const float*>(w13_scale.data_ptr());
  p.gs2 = static_cast<const float*>(w2_scale.data_ptr());
  p.postw = static_cast<const float*>(post_norm_weight.data_ptr());
  p.inter = static_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = static_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.ctrl = static_cast<int*>(ctrl.data_ptr());
  p.prevr = static_cast<uint8_t*>(prev_routes.data_ptr());
  // The route lists live in shared memory: at most MAXM tokens per launch.
  for (int64_t t0 = 0; t0 < total_tokens; t0 += MAXM) {
    p.M = static_cast<int>(std::min<int64_t>(MAXM, total_tokens - t0));
    p.x = static_cast<const __nv_bfloat16*>(hidden_states.data_ptr()) + t0 * HD;
    p.ids = static_cast<const int*>(topk_ids.data_ptr()) + t0 * TOPK;
    p.topw = static_cast<const float*>(topk_weights.data_ptr()) + t0 * TOPK;
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr()) + t0 * HD;
    p.dqgrab = p.M == 1 ? 1 : 2;
    LaunchKernel(static_cast<uint32_t>(num_blocks), NTHREADS, device.unwrap(), SMEM_BYTES)(
        moe_kernel, p, maps[0], maps[1]);
  }
}

}  // namespace sglang
"""
open(OUT, "w").write(src)
print("wrote", OUT, len(src), "bytes; longest line", max(len(l) for l in src.split("\n")))
