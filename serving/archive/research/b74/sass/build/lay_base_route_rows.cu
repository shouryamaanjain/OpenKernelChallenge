#include <cstdio>
#include <cstddef>
#include "/work/serving/research/b74/sass/src_base/nvfp4_experts.cuh"
int main() {
  using namespace sglang;
  printf("route_rows: sizeof(Sched)=%d SCHED_OFF=%d SMEM_BYTES=%d sizeof(Params)=%d sizeof(Desc)=%d NBARS=%d\n",
         (int)sizeof(Sched), SCHED_OFF, SMEM_BYTES, (int)sizeof(Params), (int)sizeof(Desc), NBARS);
  return 0;
}
