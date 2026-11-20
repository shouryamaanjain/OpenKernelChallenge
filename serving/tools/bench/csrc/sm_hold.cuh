#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

// Rig-only stand-in for a collective's kernel: `blocks` CTAs of 640 threads (NCCL's block shape) that keep
// copying inside their own slice of a buffer for `iters` rounds, so they hold SM resources for a set time
// while a compute kernel runs on another stream.

namespace sglang {

constexpr uint32_t kHoldThreads = 640;

__global__ void sm_hold_kernel(uint32_t* buf, size_t words_per_block, int64_t iters) {
  uint32_t* base = buf + blockIdx.x * words_per_block;
  const size_t half = words_per_block / 2;
  for (int64_t it = 0; it < iters; ++it) {
    for (size_t i = threadIdx.x; i < half; i += blockDim.x) {
      base[half + i] = base[i] + static_cast<uint32_t>(it);
    }
  }
}

void sm_hold(tvm::ffi::TensorView buf, int64_t blocks, int64_t iters) {
  using namespace host;

  auto N = SymbolicSize{"num_words"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLGPU>();
  TensorMatcher({N}).with_strides({1}).with_dtype<int32_t>().with_device(device_).verify(buf);
  RuntimeCheck(blocks > 0 && iters > 0, "blocks and iters must be positive");
  const size_t words_per_block = N.unwrap() / static_cast<size_t>(blocks);
  LaunchKernel(static_cast<size_t>(blocks), kHoldThreads, device_.unwrap())(
      sm_hold_kernel, reinterpret_cast<uint32_t*>(buf.data_ptr()), words_per_block, iters);
}

}  // namespace sglang
