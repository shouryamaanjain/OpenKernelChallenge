// CUTLASS 3.x SM90 bf16 GEMM: out[m, n] = x[m, k] @ W[n, k]^T, cooperative warp-specialized TMA kernel with a
// stream-K (or split-K / data-parallel) tile scheduler. Test-only.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;

template <class TileShape, class ClusterShape>
struct G {
  using ElementA = cutlass::bfloat16_t; using LayoutA = cutlass::layout::RowMajor;     // x [m, k]
  using ElementB = cutlass::bfloat16_t; using LayoutB = cutlass::layout::ColumnMajor;  // W [n, k] row-major = B (k x n) column-major
  using ElementC = cutlass::bfloat16_t; using LayoutC = cutlass::layout::RowMajor;     // out [m, n]
  using ElementAcc = float;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementAcc,
      ElementC, LayoutC, 8, ElementC, LayoutC, 8, cutlass::epilogue::TmaWarpSpecializedCooperative>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, 8, ElementB, LayoutB, 8, ElementAcc,
      TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue,
                                                       cutlass::gemm::StreamKScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

template <class GG>
static void run_t(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t mode, int64_t splits) {
  using Gemm = typename GG::Gemm;
  const int m = x.size(0), k = x.size(1), n = w.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(m, k, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(n, k, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(m, n, 1));
  auto sD = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, cute::make_shape(m, n, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
      {(cutlass::bfloat16_t*)x.data_ptr(), sA, (cutlass::bfloat16_t*)w.data_ptr(), sB},
      {{1.f, 0.f}, (cutlass::bfloat16_t*)out.data_ptr(), sC, (cutlass::bfloat16_t*)out.data_ptr(), sD}};
  using Decomp = typename Gemm::GemmKernel::TileScheduler::RasterOrderOptions;
  args.scheduler.splits = (int)splits;
  using DM = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90StreamKParams::DecompositionMode;
  args.scheduler.decomposition_mode = mode == 0 ? DM::Heuristic : mode == 1 ? DM::StreamK : mode == 2 ? DM::SplitK : DM::DataParallel;
  Gemm gemm;
  size_t wsz = Gemm::get_workspace_size(args);
  TORCH_CHECK((int64_t)wsz <= ws.numel(), "workspace too small ", wsz);
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "cannot implement");
  TORCH_CHECK(gemm.initialize(args, ws.data_ptr(), st) == cutlass::Status::kSuccess, "init failed");
  TORCH_CHECK(gemm.run(st) == cutlass::Status::kSuccess, "run failed");
}

void ct_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t tile, int64_t mode, int64_t splits) {
  if (tile == 0) run_t<G<Shape<_128, _256, _64>, Shape<_1, _1, _1>>>(x, w, out, ws, mode, splits);
  else if (tile == 1) run_t<G<Shape<_128, _128, _64>, Shape<_1, _1, _1>>>(x, w, out, ws, mode, splits);
  else run_t<G<Shape<_128, _256, _64>, Shape<_1, _2, _1>>>(x, w, out, ws, mode, splits);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("ct_run", &ct_run); }
