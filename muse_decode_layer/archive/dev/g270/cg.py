"""CUTLASS 4.x sm90 BF16 GEMM instantiations for the layer's T > 32 projections: out[T, N] = x[T, K] @ W[N, K]^T,
fp32 accumulate, bf16 or fp32 out. A config = (name, TM, TN, TK, CM, CN, kind 0 coop / 1 pingpong, sched 0 persistent /
1 stream-K, swap 0 / 1, out 'bf16' / 'f32'). swap 1: the GEMM runs as out^T[N, T] = W[N, K] x^T (M' = N: big dimension
first). make_src(cfgs) -> (cuda_src, cpp_src, fn names)."""
INC = "/opt/sglang/lib/python3.12/site-packages/flashinfer/data/cutlass/include"

HEAD = r"""
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
using namespace cute;

template <int TM, int TN, int TK, int CM, int CN, int KIND, int SCHED, bool SWAP, typename OutT>
struct GCfg {
  static constexpr bool kSwap = SWAP;
  using EA = cutlass::bfloat16_t;
  using EB = cutlass::bfloat16_t;
  using ED = OutT;
  using EAcc = float;
  using LA = cutlass::layout::RowMajor;
  using LB = cutlass::layout::ColumnMajor;
  using LD = std::conditional_t<SWAP, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  static constexpr int AlA = 8, AlB = 8, AlD = 16 / sizeof(ED);
  using TileShape = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using ClusterShape = Shape<Int<CM>, Int<CN>, _1>;
  using KS = std::conditional_t<KIND == 0, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
                                cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
  using ES = std::conditional_t<KIND == 0, cutlass::epilogue::TmaWarpSpecializedCooperative, cutlass::epilogue::TmaWarpSpecialized>;
  using CollEpi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
      EAcc, EAcc, void, LD, AlD, ED, LD, AlD, ES>::CollectiveOp;
  using CollMain = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, AlA, EB, LB, AlB, EAcc, TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollEpi::SharedStorage))>, KS>::CollectiveOp;
  using Sched = std::conditional_t<SCHED == 1, cutlass::gemm::StreamKScheduler, cutlass::gemm::PersistentScheduler>;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollMain, CollEpi, Sched>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// run one config; returns 0 on success; ws must hold get_workspace_size bytes (returned by the size query: run with x == nullptr)
template <class C>
int64_t grun(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t splits, int64_t mode, int64_t pdl, bool size_only) {
  using Gemm = typename C::Gemm;
  using K = typename Gemm::GemmKernel;
  const int T = (int)x.size(0), Kd = (int)x.size(1), N = (int)w.size(0);
  constexpr bool SWAP = C::kSwap;
  const int M = SWAP ? N : T, Nn = SWAP ? T : N;
  const void* pa = SWAP ? w.data_ptr() : x.data_ptr();
  const void* pb = SWAP ? x.data_ptr() : w.data_ptr();
  auto sA = cutlass::make_cute_packed_stride(typename K::StrideA{}, make_shape(M, Kd, 1));
  auto sB = cutlass::make_cute_packed_stride(typename K::StrideB{}, make_shape(Nn, Kd, 1));
  auto sD = cutlass::make_cute_packed_stride(typename K::StrideD{}, make_shape(M, Nn, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, Nn, Kd, 1},
                                {(const typename C::EA*)pa, sA, (const typename C::EB*)pb, sB},
                                {{1.f, 0.f}, nullptr, typename K::StrideC{}, (typename C::ED*)out.data_ptr(), sD}};
  if constexpr (std::is_same_v<typename C::Sched, cutlass::gemm::StreamKScheduler>) {
    args.scheduler.splits = (int)splits;
    using DM = typename K::TileScheduler::DecompositionMode;
    const int dm = (int)(mode & 7);
    args.scheduler.decomposition_mode = dm == 0 ? DM::Heuristic : dm == 1 ? DM::SplitK : dm == 2 ? DM::StreamK : DM::DataParallel;
    using RM = typename K::TileScheduler::ReductionMode;
    args.scheduler.reduction_mode = (mode & 8) ? RM::Nondeterministic : RM::Deterministic;
    args.scheduler.max_swizzle_size = (int)((mode >> 4) & 15) ? (int)((mode >> 4) & 15) : 1;
  }
  const size_t need = Gemm::get_workspace_size(args);
  if (size_only) return (int64_t)need;
  if ((size_t)ws.numel() < need) return -2;
  Gemm gemm;
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return -3;
  auto st = at::cuda::getCurrentCUDAStream();
  if (gemm.initialize(args, ws.data_ptr(), st) != cutlass::Status::kSuccess) return -4;
  if (gemm.run(st, nullptr, pdl != 0) != cutlass::Status::kSuccess) return -5;
  return 0;
}
"""


def make_src(cfgs):
    body, cpp, fns = [HEAD], [], []
    for (name, TM, TN, TK, CM, CN, kind, sched, swap, out) in cfgs:
        ot = "cutlass::bfloat16_t" if out == "bf16" else "float"
        cfg = f"GCfg<{TM}, {TN}, {TK}, {CM}, {CN}, {kind}, {sched}, {'true' if swap else 'false'}, {ot}>"
        body.append(f"int64_t {name}(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t splits, int64_t mode, int64_t pdl, int64_t size_only) "
                    f"{{ return grun<{cfg}>(x, w, out, ws, splits, mode, pdl, size_only != 0); }}\n")
        cpp.append(f"int64_t {name}(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t splits, int64_t mode, int64_t pdl, int64_t size_only);")
        fns.append(name)
    return "".join(body), "\n".join(cpp), fns
