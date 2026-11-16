#include "/work/serving/research/b77/w16/src_x13/nvfp4_experts_launch.cuh"
namespace sglang {
namespace {
template <int SMEM_BYTES_, int SIZEOF_SCHED_, int NSLOT_, int SLOT_, int PART_OFF_, int BAR_OFF_, int SCHED_OFF_>
struct Show;
Show<SMEM_BYTES, (int)sizeof(Sched), NSLOT, SLOT, PART_OFF, BAR_OFF, SCHED_OFF> show_layout;
}  // namespace
}  // namespace sglang
