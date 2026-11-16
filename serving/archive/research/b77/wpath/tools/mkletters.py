#!/usr/bin/env python3
"""mkletters.py: hardwired single-option copies of src_w16 (src_w16_<letter>/) for the per-letter diffs
w16_<letter>.diff; each must compile to the same SASS as the src_w16x macro build of that option."""
import os
import shutil
import subprocess

W = "/home/ubuntu/okc-work/serving/research/b77/wpath"
F = "nvfp4_experts.cuh"

STAGE_TOP_OLD = """      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
"""
STAGE_TOP_NEW = """      // b77 w16 (b): 80..128-token passes load the code words and the scale word per jj (below)
      constexpr bool JJL = NV > 64;
      uint32_t sa = 0, sb = 0;
      uint4 qa[2], qb[2];
      if constexpr (!JJL) {
        sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
        sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
          qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
        }
      }
"""
JJ_OLD = """#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s0 = 0; s0 < 4; s0 += GS) {"""
JJ_NEW = """#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          if constexpr (JJL) {
            sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
            sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
            qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
            qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
          }
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s0 = 0; s0 < 4; s0 += GS) {"""
NI_ANCHOR = "// Wide W unit: 8 m-tiles, full K in 32 stages;"
NI_FUNC = """// b77 w16 (d): the 80..128-token W unit as a called function, so the caller's persistent state is saved around
// the call (once per unit) instead of inside the stage loop
template <int NV>
__device__ __noinline__ void run_w_ni(
    const Params& p,
    const Sched& S,
    const Desc& d,
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int n0,
    int warp,
    int lane,
    float4* part,
    int na) {
  run_w<NV>(p, S, d, ring, ring_s, bars_s, n0, warp, lane, part, na);
}

"""
EPI_OLD = """  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);"""
EPI_NEW = """  {
    // b77 w16 (e, Desc): the descriptor comes back from shared memory (the stage loop's asm volatile memory
    // clobbers force the load), so the caller's Desc need not stay in registers across the loop
    const Desc d = S.wdesc[warp];
  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);"""
EPI_END_OLD = """    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
}
"""
EPI_END_NEW = """    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
  }
}
"""


def rep(s, old, new, count=1):
    assert s.count(old) == count, (old[:60], s.count(old))
    return s.replace(old, new)


def letter_a(s):
    return rep(s, "#define W16_GS_WIDE 2\n", "#define W16_GS_WIDE 1  // b77 w16 (a): one k-step per commit group\n")


def letter_b(s):
    return rep(rep(s, STAGE_TOP_OLD, STAGE_TOP_NEW), JJ_OLD, JJ_NEW)


def letter_c(s):
    return rep(
        s,
        "    constexpr int WUR = 2;\n",
        "    constexpr int WUR = NV > 64 ? 1 : 2;  // b77 w16 (c): no two-stage unroll for 80..128 tokens\n",
    )


def letter_d(s):
    s = rep(s, NI_ANCHOR, NI_FUNC + NI_ANCHOR)
    for nv in (80, 96, 112, 128):
        s = rep(
            s,
            f"        run_w<{nv}>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);",
            f"        run_w_ni<{nv}>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);",
        )
    return s


def letter_e(s):  # the fix: no undefined B fragments in the A path
    return rep(
        s,
        "      uint4 bq[8][2];\n",
        "      uint4 bq[8][2] = {};  // b77 w16 (e): no undefined B fragments (ptxas keeps undefined registers live)\n",
    )


def letter_edesc(s):  # (e) Desc parked in shared memory, tested alone (no effect on the loop's spills)
    s = rep(
        s,
        "  Desc pdesc[NPART];            // descriptor of the item in each partial-sum buffer (consumers -> reducer)\n",
        "  Desc pdesc[NPART];            // descriptor of the item in each partial-sum buffer (consumers -> reducer)\n"
        "  Desc wdesc[NCW];              // b77 w16 (e, Desc): each consumer warp's current W unit descriptor\n",
    )
    s = rep(s, EPI_OLD, EPI_NEW)
    s = rep(s, EPI_END_OLD, EPI_END_NEW, count=1)
    s = rep(
        s,
        "    // a W unit (32 stages)\n#ifndef A_PATH_ONLY\n",
        "    // a W unit (32 stages)\n#ifndef A_PATH_ONLY\n"
        "    // b77 w16 (e, Desc): park the unit's descriptor; it is read back after the unit (here and in run_w)\n"
        "    if (lane == 0) S.wdesc[warp] = d;\n    __syncwarp();\n",
    )
    s = rep(
        s,
        "    n += WSTAGES;\n",
        "    n += WSTAGES;\n#ifndef A_PATH_ONLY\n    d = S.wdesc[warp];  // b77 w16 (e, Desc)\n#endif\n",
    )
    return s


for name, fn in [("a", letter_a), ("b", letter_b), ("c", letter_c), ("d", letter_d), ("e", letter_e),
                 ("e_desc", letter_edesc)]:
    d = f"{W}/src_w16_{name}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(f"{W}/src_w16"):
        shutil.copy(f"{W}/src_w16/{f}", d)
    src = open(f"{d}/{F}").read()
    open(f"{d}/{F}", "w").write(fn(src))
    with open(f"{W}/w16_{name}.diff", "w") as out:
        subprocess.run(["diff", "-ru", "src_w16", f"src_w16_{name}"], cwd=W, stdout=out)
    print(name, "ok")
