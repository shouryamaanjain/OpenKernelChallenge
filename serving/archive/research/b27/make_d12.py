"""d12 = Batch 26 D1 + D2 composed, against wt-b (snapshot in base/). Writes diffs/d12_pack_blocks_with_consumers.diff
and variants/d12/ (all headers) for CPU compiles. Run: python3 -I make_d12.py"""
import difflib
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
SRC = (HERE / "base" / "nvfp4_experts.cuh").read_text()

EDITS = [
    ("constexpr int XPREP_PER_CTA = 1;\n",
     "// Warps per CTA that pack the W13 token tiles: the helper, and in route-row launches (almost all W units, whose\n"
     "// first stages wait for the packing) the consumer warps too.\n"
     "constexpr int XPREP_PER_CTA = ROUTE_ROWS ? NCW + 1 : 1;\n"
     "// Route-row launches release the packing per block of rounds (set-relative ctrl words [C_XBLK, C_XBLK + XBLOCKS)):\n"
     "// a block is packed once every packer of every CTA has released it, and a W13 unit waits only for the block that\n"
     "// holds its pass's last item.\n"
     "constexpr int C_XBLK = 16, XBLOCKS = 32;\n"
     "// Items per packing round: one per lane of every packer warp of every CTA.\n"
     "__device__ __forceinline__ int pack_round_items() {\n"
     "  return (int)gridDim.x * XPREP_PER_CTA * 32;\n"
     "}\n"
     "__device__ __forceinline__ int pack_rounds_per_block(int total) {\n"
     "  const int rounds = (total + pack_round_items() - 1) / pack_round_items();\n"
     "  return (rounds + XBLOCKS - 1) / XBLOCKS;\n"
     "}\n"),
    ("""  bool xready = false;
""", """  bool xready = false;
  int xready_blk = -1;  // route-row launches: packing blocks known complete
"""),
    ("""      const bool w13 = d.kind == 3;
      if (!w13 || !xready) {""",
     """      const bool w13 = d.kind == 3;
      if (ROUTE_ROWS && w13) {
        // the packing block that holds this pass's last item (prepack_x_blocks)
        int o = 0;
        while (S.order[o] != d.e)
          o++;
        const int last = S.xpre[o] + 64 * (d.col0 + d.ncols) - 1;
        const int blk = last / pack_round_items() / pack_rounds_per_block(S.xpre[S.nwe]);
        if (blk > xready_blk) {
          int ns = 64;
          while (ld_acquire(p.ctrl + S.cbase + C_XBLK + blk) < (int)gridDim.x * XPREP_PER_CTA) {
            __nanosleep(ns);
            ns = min(ns * 2, 512);
          }
          fence_proxy_async_global();
          xready_blk = blk;
        }
      } else if (!w13 || !xready) {"""),
    ("""__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    const int o = wfind(S.xpre, S.nwe, i);""",
     """__device__ __forceinline__ void pack_item(const Params& p, const Sched& S, int i) {
  {
    const int o = wfind(S.xpre, S.nwe, i);"""),
    ("""        *reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
      }
  }
}
""",
     """        *reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
      }
  }
}

__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    pack_item(p, S, i);
  }
}

// Route-row launches: packer `packer` of this CTA packs its item of every round and releases each block once its
// items of the block's rounds are stored. Every packer releases every block, in order, items or not.
__device__ void prepack_x_blocks(const Params& p, const Sched& S, int lane, int packer) {
  const int total = S.xpre[S.nwe], per_block = pack_rounds_per_block(total);
  const int rounds = (total + pack_round_items() - 1) / pack_round_items();
  const int first = ((int)blockIdx.x * XPREP_PER_CTA + packer) * 32 + lane;
#pragma unroll 1
  for (int k = 0; k < rounds; k++) {
    const int i = k * pack_round_items() + first;
    if (i < total) pack_item(p, S, i);
    if ((k + 1) % per_block == 0 || k + 1 == rounds) {
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
    }
  }
}
"""),
    ("""    prepack_x(p, S, lane);
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
""",
     """    if (ROUTE_ROWS) {
      prepack_x_blocks(p, S, lane, NCW);
    } else {
      prepack_x(p, S, lane);
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    }
"""),
    ("""    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
""",
     """    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
    // route-row launches: the consumer warps pack too (XPREP_PER_CTA)
    if (ROUTE_ROWS && S.nwe > 0) prepack_x_blocks(p, S, lane, warp);
"""),
]


def main():
    new = SRC
    for old, nw in EDITS:
        assert new.count(old) == 1, old[:80]
        new = new.replace(old, nw)
    d = "".join(difflib.unified_diff(SRC.splitlines(True), new.splitlines(True), "a/" + K, "b/" + K, n=3))
    (HERE / "diffs" / "d12_pack_blocks_with_consumers.diff").write_text(d)
    v = HERE / "variants" / "d12"
    v.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "base").glob("nvfp4_experts*.cuh"):
        shutil.copy(f, v / f.name)
    (v / "nvfp4_experts.cuh").write_text(new)
    print("d12:", len(d.splitlines()), "diff lines")


main()
