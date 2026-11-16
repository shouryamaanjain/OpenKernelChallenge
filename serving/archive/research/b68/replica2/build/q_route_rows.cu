#include <cstdio>
#include "/work/serving/research/b68/replica2/src_m/nvfp4_experts.cuh"
int main() {
  using namespace sglang;
  printf("route_rows: SLOT=%d NSLOT=%d RING=%d PART_OFF=%d BAR_OFF=%d DESC_OFF=%d SCHED_OFF=%d sizeof(Sched)=%d SMEM_BYTES=%d spare=%d STAGE2=%d\n",
    SLOT, NSLOT, NSLOT*SLOT, PART_OFF, BAR_OFF, DESC_OFF, SCHED_OFF, (int)sizeof(Sched), SMEM_BYTES, 232448-SMEM_BYTES, 2*NCW*TOPK*64*16);
  return 0;
}
