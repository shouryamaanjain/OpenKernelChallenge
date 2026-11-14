"""Batch 30: the W epilogue overlap (route-row build, wide units) against the wt-b snapshot in ../b29/base/.
Writes diffs/o2_wide_epilogue_overlap.diff and variants/o2/ (the four headers) for CPU compiles.
Run: python3 -I make_ovl.py"""
import difflib
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent / "b29" / "base"
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
SRC = (BASE / "nvfp4_experts.cuh").read_text()


def rep(text, old, new):
    assert text.count(old) == 1, old[:90]
    return text.replace(old, new)


NEW_CODE = r'''
// Route-row build: wide W units back to back. A unit's epilogue runs one iteration per stage of the next unit, in
// the middle of the stage (after its second wgmma group's commit, while two groups run). Each route's arithmetic is
// run_wide's: the epilogue's first step on every accumulator is the BF16 rounding rb, so the finished unit's values
// are kept as BF16 pairs (half the registers), then go through epilogue_w13c / epilogue_wc's expressions.
template <int NV>
struct WideEpi {
  uint32_t v[NV / 4];  // rb of the finished unit's accumulators as BF16 pairs, shifted down by 4 per iteration
  float gsc;
  int base;              // W2: the unit's first pair-list entry
  uint32_t t13;          // W13: this lane's first element in the staging tile (shared address)
  __nv_bfloat16* zb;     // W2: this lane's zbuf feature column
  __device__ __forceinline__ void
  begin(const Params& p, const Sched& S, const Desc& d, int warp, int lane, unsigned char* T, const float (&acc)[NV / 2]) {
    const int g = lane >> 2, c = lane & 3;
#pragma unroll
    for (int i = 0; i < NV / 4; i++) {
      const __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      v[i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    if (d.kind == 3) {
      gsc = S.gs1[d.e];
      const int k = 8 * ((d.mt & (WMT - 1)) + warp) + g;
      const int ks = (4 * (k >> 6) + (k >> 2 & 3)) & 3;
      t13 = smem_u32(T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16);
    } else {
      gsc = S.gs2[d.e];
      base = S.off[d.e] + d.col0;
      zb = p.zbuf + S.coff + 16 * (d.mt + warp) + g;
    }
  }
  __device__ __forceinline__ float el(int i) const {  // rb(acc[i]) for the current iteration's 8 values
    return __uint_as_float(i & 1 ? v[i >> 1] & 0xFFFF0000u : v[i >> 1] << 16);
  }
  __device__ __forceinline__ void iter(const Sched& S, const Desc& d, int lane, int j) {
    const int c = lane & 3;
    if (d.kind == 3) {  // epilogue_w13c's iteration j
#pragma unroll
      for (int q = 0; q < 2; q++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const float ga = rb(el(4 * q + h) * gsc), ua = rb(el(4 * q + 2 + h) * gsc);
          const __nv_bfloat16 y = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
          asm volatile("st.shared.b16 [%0], %1;" ::"r"(t13 + (j + q) * 256 + h * 16), "h"(__bfloat16_as_ushort(y))
                       : "memory");
        }
    } else {  // epilogue_wc's iteration j
#pragma unroll
      for (int q = 0; q < 2; q++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int col = 8 * (j + q) + 2 * c + h;
          const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : MAXPAIRS) * HD;
          zb[row] = to_bf16(el(4 * q + h) * gsc);
          zb[row + 8] = to_bf16(el(4 * q + 2 + h) * gsc);
        }
    }
#pragma unroll
    for (int i = 0; i < NV / 4 - 4; i++)
      v[i] = v[i + 4];
  }
};

// Stage n of a wide unit into acc (run_wide's stage body); EPI: epilogue iteration j after the second group's commit.
template <int NV, bool EPI>
__device__ __forceinline__ void wide_stage(
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int n,
    int warp,
    int lane,
    float (&acc)[NV / 2],
    WideEpi<NV>& ep,
    const Sched& S,
    const Desc& d,
    int j) {
  const int slot = n % NSLOT;
  mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
  const uint64_t d0 = bdesc(ring_s + slot * SLOT + wst(NV));
  const unsigned char* ga = ring + slot * SLOT + warp * GRAN;
  const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
  uint4 qa[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++)
    qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
  constexpr int GS = 2;
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
#pragma unroll
    for (int s0 = 0; s0 < 4; s0 += GS) {
      uint32_t A[GS][4];
#pragma unroll
      for (int u = 0; u < GS; u++)
        dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
      wg_fence();
#pragma unroll
      for (int u = 0; u < GS; u++) {
        const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                              (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
        wgmma<NV>(acc, A[u][0], A[u][1], A[u][2], A[u][3], desc);
      }
      wg_commit();
      if constexpr (EPI)
        if (jj == 0 && s0 == GS) ep.iter(S, d, lane, j);
      wg_wait<1>();
    }
  }
  wg_wait<0>();
  mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
}

// Wide units of one token variant from n on; returns at the first unit it does not overlap into (n, na, nw13 past
// every unit it ran, markers posted). The next unit is overlapped only if it is a wide unit of the same NV and kind
// and its first stage has landed in every consumer warp (a test, not a wait: a W2 unit's first stage may wait for
// this very unit's W13 count; and wgmma is warpgroup-collective, so the warps vote on barrier 6).
template <int NV>
__device__ __forceinline__ void run_wide_chain(
    const Params& p,
    Sched& S,
    Desc d,
    const Desc* descs,
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int& n,
    int warp,
    int lane,
    float4* part,
    int& na,
    int& nw13) {
  float acc[NV / 2];
  WideEpi<NV> ep;
#pragma unroll
  for (int i = 0; i < NV / 2; i++)
    acc[i] = 0.f;
  unsigned char* T = reinterpret_cast<unsigned char*>(part);
  for (int st0 = 0;; st0 = NV / 16) {
#pragma unroll 1
    for (int st = st0; st < WSTAGES; st++)
      wide_stage<NV, false>(ring, ring_s, bars_s, n + st, warp, lane, acc, ep, S, d, 0);
    const int nn = n + WSTAGES;
    bool ovl = mbar_try(bars_s + (nn % NSLOT) * 8, (nn / NSLOT) & 1);
    if (ovl) ovl = descs[nn % NSLOT].kind == d.kind && descs[nn % NSLOT].nv == NV;
    {
      uint32_t all;
      asm volatile(
          "{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.and.pred q, 6, %2, p;\nselp.u32 %0, 1, 0, q;\n}\n"
          : "=r"(all)
          : "r"((uint32_t)ovl), "n"(NCW * 32)
          : "memory");
      ovl = all != 0;
    }
    if (d.kind == 3) {  // the staging tile is the partial-sum buffers (run_wide)
#pragma unroll
      for (int i = 1; i <= NPART; i++) {
        const int k = na - i;
        if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
      }
    }
    ep.begin(p, S, d, warp, lane, T, acc);
#pragma unroll
    for (int i = 0; i < NV / 2; i++)
      acc[i] = 0.f;
    if (ovl) {  // the next unit's first NV / 16 stages, one epilogue iteration in each
#pragma unroll 1
      for (int k = 0; k < NV / 16; k++)
        wide_stage<NV, true>(ring, ring_s, bars_s, nn + k, warp, lane, acc, ep, S, d, 2 * k);
    } else {
#pragma unroll 1
      for (int k = 0; k < NV / 16; k++)
        ep.iter(S, d, lane, 2 * k);
    }
    if (d.kind == 3) {
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
      const uint4* src = reinterpret_cast<const uint4*>(T);
      uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT_WIDE) * NV * 128);
      for (int i = warp * 32 + lane; i < NV * 8; i += NCW * 32)
        dst[i] = src[i];
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
      while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13)
        __nanosleep(32);
      nw13++;
      asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    post(S, part, bars_s, na++, d, nullptr, warp, lane);
    n = nn;
    if (!ovl) return;
    {  // the next unit's descriptor, from the slot of its first stage not run yet (not kept through the overlap)
      const int m = n + NV / 16;
      mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
      d = descs[m % NSLOT];
    }
  }
}
'''

out = SRC
anchor = """__device__ void consumer(
    const Params& p,"""
out = rep(out, anchor, NEW_CODE.lstrip("\n") + "\n" + anchor)
out = rep(out, """    // a W unit (32 stages)
#ifndef A_PATH_ONLY
""", """    // a W unit (32 stages)
#ifndef A_PATH_ONLY
    if constexpr (ROUTE_ROWS) {
      if (d.nv > 64) {  // wide units, each epilogue under the next unit's first stages
        if (d.nv == 80)
          run_wide_chain<80>(p, S, d, descs, ring, ring_s, bars_s, n, warp, lane, part, na, nw13);
        else if (d.nv == 96)
          run_wide_chain<96>(p, S, d, descs, ring, ring_s, bars_s, n, warp, lane, part, na, nw13);
        else if (d.nv == 112)
          run_wide_chain<112>(p, S, d, descs, ring, ring_s, bars_s, n, warp, lane, part, na, nw13);
        else
          run_wide_chain<128>(p, S, d, descs, ring, ring_s, bars_s, n, warp, lane, part, na, nw13);
        continue;
      }
    }
""")
# the route-row build reaches the wide cases of the switch no more (run_wide_chain above): no dead copies of run_wide
for nv in (80, 96, 112, 128):
    call = f"run_wide<{nv}>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);"
    out = rep(out, f"        {call}\n", f"        if constexpr (!ROUTE_ROWS) {call}\n")
var = HERE / "variants" / "o2"
var.mkdir(parents=True, exist_ok=True)
for f in BASE.glob("nvfp4_experts*.cuh"):
    shutil.copy(f, var / f.name)
(var / "nvfp4_experts.cuh").write_text(out)
CF = HERE.parent / "b25" / "venv" / "bin" / "clang-format"
STYLE = HERE.parent.parent / "wt-b" / "python" / "sglang" / "kernels" / "jit" / ".clang-format"
if CF.exists() and STYLE.exists():
    import subprocess
    out = subprocess.run([str(CF), f"--style=file:{STYLE}", str(var / "nvfp4_experts.cuh")], capture_output=True,
                         text=True, check=True).stdout
    (var / "nvfp4_experts.cuh").write_text(out)
(HERE / "diffs").mkdir(exist_ok=True)
diff = difflib.unified_diff(SRC.splitlines(True), out.splitlines(True), f"a/{K}", f"b/{K}", n=3)
(HERE / "diffs" / "o2_wide_epilogue_overlap.diff").write_text("".join(diff))
print("wrote diffs/o2_wide_epilogue_overlap.diff and variants/o2/")
