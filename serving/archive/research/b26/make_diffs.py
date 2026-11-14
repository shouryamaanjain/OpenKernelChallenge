"""Batch 26 proposed diffs against the tmp-L2 snapshot in base/ (nvfp4_experts.cuh). Each diff is independent.
Writes diffs/<name>.diff and variants/<name>/nvfp4_experts.cuh (+ unchanged siblings) for CPU compiles.
Run: python3 -I make_diffs.py"""
import difflib
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
SRC = (HERE / "base" / "nvfp4_experts.cuh").read_text()


def rep(text, old, new):
    assert text.count(old) == 1, old[:90]
    return text.replace(old, new)


D = {}

# D1: in route-row launches the consumer warps help the helper pack the W13 token tiles
D["d1_pack_with_consumers"] = [
    ("constexpr int XPREP_PER_CTA = 1;\n",
     "// Warps per CTA that pack the W13 token tiles: the helper, and in route-row launches (almost all W units, whose\n"
     "// first stages wait for every CTA's packing) the consumer warps too.\n"
     "constexpr int XPREP_PER_CTA = ROUTE_ROWS ? NCW + 1 : 1;\n"),
    ("""__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {""",
     """__device__ void prepack_x(const Params& p, const Sched& S, int lane, int packer) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x * XPREP_PER_CTA;
  const int first = XPREP_PER_CTA == 1 ? (int)blockIdx.x : (int)blockIdx.x * XPREP_PER_CTA + packer;
#pragma unroll 1
  for (int base = first * 32; base < total; base += nw * 32) {"""),
    ("    prepack_x(p, S, lane);\n", "    prepack_x(p, S, lane, NCW);\n"),
    ("""    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
""",
     """    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
    // route-row launches: the consumer warps pack too (XPREP_PER_CTA)
    if (ROUTE_ROWS && S.nwe > 0) {
      prepack_x(p, S, lane, warp);
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    }
"""),
]

# D3: route-row launches look up the next item's token one item ahead (two dependent round trips -> one)
D["d3_prefetch_row_token"] = [
    ("""__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    const int o = wfind(S.xpre, S.nwe, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    // the pass holding route t: passes end at (ps + 1) cnt / P, rounded down
    const int ps = ((t + 1) * P + cnt - 1) / cnt - 1;
    const int nn = t - ps * cnt / P;
    const int pair = S.pairs[S.off[e] + t];
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)pair_token(p.row_token, pair) * HD + j * 64);""",
     """// The hidden-state row of packing item i (route t of its W expert, 64-K chunk j).
__device__ __forceinline__ int item_token(const Params& p, const Sched& S, int i) {
  const int o = wfind(S.xpre, S.nwe, i);
  return pair_token(p.row_token, S.pairs[S.off[S.order[o]] + ((i - S.xpre[o]) >> 6)]);
}

__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
  // route-row launches: the next item's token is requested one item ahead (its row_token entry is a global load)
  int tok = ROUTE_ROWS && (int)blockIdx.x * 32 + lane < total ? item_token(p, S, (int)blockIdx.x * 32 + lane) : 0;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    const int o = wfind(S.xpre, S.nwe, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    // the pass holding route t: passes end at (ps + 1) cnt / P, rounded down
    const int ps = ((t + 1) * P + cnt - 1) / cnt - 1;
    const int nn = t - ps * cnt / P;
    const int row = ROUTE_ROWS ? tok : pair_token(p.row_token, S.pairs[S.off[e] + t]);
    if (ROUTE_ROWS && i + nw * 32 < total) tok = item_token(p, S, i + nw * 32);
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)row * HD + j * 64);"""),
]


# D2: route-row launches release the packing per block of rounds; a W13 unit waits only for its pass's block
D["d2_pack_in_blocks"] = [
    ("constexpr int XPREP_PER_CTA = 1;\n",
     "constexpr int XPREP_PER_CTA = 1;\n"
     "// Route-row launches release the token-tile packing per block of packing rounds (set-relative ctrl words\n"
     "// [C_XBLK, C_XBLK + XBLOCKS)), so a W13 unit waits only for the block holding its pass's last item.\n"
     "constexpr int C_XBLK = 16, XBLOCKS = 32;\n"
     "// Packing rounds per readiness block: round k is items [32 G k, 32 G (k + 1)), one per lane of every CTA.\n"
     "__device__ __forceinline__ int pack_rounds_per_block(int total) {\n"
     "  const int rounds = (total + gridDim.x * 32 - 1) / (gridDim.x * 32);\n"
     "  return (rounds + XBLOCKS - 1) / XBLOCKS;\n"
     "}\n"),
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

// Route-row launches: the same items in rounds, each CTA releasing a block once its rounds of the block are packed.
__device__ void prepack_x_blocks(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe], nw = gridDim.x, per_block = pack_rounds_per_block(total);
  const int rounds = (total + nw * 32 - 1) / (nw * 32);
#pragma unroll 1
  for (int k = 0; k < rounds; k++) {
    const int i = (k * nw + (int)blockIdx.x) * 32 + lane;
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
      prepack_x_blocks(p, S, lane);
    } else {
      prepack_x(p, S, lane);
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    }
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
        const int blk = last / ((int)gridDim.x * 32) / pack_rounds_per_block(S.xpre[S.nwe]);
        if (blk > xready_blk) {
          int ns = 64;
          while (ld_acquire(p.ctrl + S.cbase + C_XBLK + blk) < (int)gridDim.x) {
            __nanosleep(ns);
            ns = min(ns * 2, 512);
          }
          fence_proxy_async_global();
          xready_blk = blk;
        }
      } else if (!w13 || !xready) {"""),
    ("""  bool xready = false;
""", """  bool xready = false;
  int xready_blk = -1;  // route-row launches: packing blocks known complete
"""),
]


def udiff(a, b):
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), "a/" + K, "b/" + K, n=3))


for name, edits in D.items():
    new = SRC
    for old, nw in edits:
        new = rep(new, old, nw)
    (HERE / "diffs" / f"{name}.diff").write_text(udiff(SRC, new))
    v = HERE / "variants" / name
    v.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "base").glob("nvfp4_experts*.cuh"):
        shutil.copy(f, v / f.name)
    (v / "nvfp4_experts.cuh").write_text(new)
    print(name, "ok")
