// Host-side dump of the shared-memory layout constants of nvfp4_experts.cuh (one build per -D set).
// Compile: nvcc -std=c++20 -arch=sm_90a -I<snap>/kernels/jit/csrc -I<snap>/kernels/jit/include -I<tvm_ffi>/include
//          -DROW_SLOTS_N=1 -DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 dump_layout.cu
#include <cstddef>
#include <cstdio>
#include KFILE
using namespace sglang;
#define OFF(m) (int)offsetof(Sched, m)
int main() {
#ifdef FORCE_KERNEL
  printf("kernel at %p\n", (void*)moe_kernel);  // forces the kernel's device code (ptxas -v)
#endif
  printf("ROUTE_ROWS=%d HAS_W_PATH=%d MAXM=%d MAXPAIRS=%d NSLOT=%d NPART=%d\n", (int)ROUTE_ROWS, (int)HAS_W_PATH, MAXM,
         MAXPAIRS, NSLOT, NPART);
  printf("GRAN=%d STAGE=%d WMT=%d WMT_WIDE=%d WMAXN=%d wst(64)=%d wst(128)=%d SLOT=%d\n", GRAN, STAGE, WMT, WMT_WIDE,
         WMAXN, wst(64), wst(128), SLOT);
  printf("RING_OFF=%d ring=%d PART_OFF=%d part=%d BAR_OFF=%d NBARS=%d bars=%d DESC_OFF=%d descs=%d sizeof(Desc)=%d\n",
         RING_OFF, NSLOT * SLOT, PART_OFF, NPART * NCW * 32 * 16, BAR_OFF, NBARS, NBARS * 8, DESC_OFF,
         NSLOT * (int)sizeof(Desc), (int)sizeof(Desc));
  printf("SCHED_OFF=%d sizeof(Sched)=%d alignof(Sched)=%d SMEM_BYTES=%d limit=232448 spare=%d\n", SCHED_OFF,
         (int)sizeof(Sched), (int)alignof(Sched), SMEM_BYTES, 232448 - SMEM_BYTES);
  printf("Sched offsets: cdiff=%d tscr=%d wcnt=%d wpos=%d cred=%d ctopw=%d pdesc=%d gs1=%d postw=%d ready1=%d pairs=%d eid=%d amap=%d rep=%d end=%d\n",
         OFF(cdiff), OFF(tscr), OFF(wcnt), OFF(wpos), OFF(cred), OFF(ctopw), OFF(pdesc), OFF(gs1), OFF(postw), OFF(ready1),
         OFF(pairs), OFF(eid), OFF(amap), OFF(rep), (int)sizeof(Sched));
  printf("TILE_PAD_ROWS=%d tile bytes needed=%lld\n", TILE_PAD_ROWS, (long long)(MAXPAIRS + TILE_PAD_ROWS) * 2 * HD);
  printf("PART_BYTES=%d\n", (int)(BAR_OFF - PART_OFF));
  return 0;
}
