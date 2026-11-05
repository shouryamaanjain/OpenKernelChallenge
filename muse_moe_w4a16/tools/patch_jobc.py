"""JOBC: a per-job start cost in the external WGS kernel's stream-K cost model (on top of RTCOST).

The stream-K ranges give every CTA the same summed per-stage cost, but a CTA whose range starts a new job (above all a
new token variant: its first segment runs cold code behind the weight stream, H200 first-NTT stages +10-25%) is slower
than its cost says: H200 phase-A end spread 15-18 us at bs256 (corr(end, stage sum) 0.9+), inherited by phase B.
-DOKC_JOBC=1: every job j >= 1 adds JC cost units (stage-cost units) at its start; =2: only when its n-tile count differs
from job j-1's. JC per phase and batch bucket is a launch parameter (p.wgsJC = JCA | JCB << 16, copied to lut[251];
okc_set_jobc(bucket, jca, jcb), Python _X_JOBC = {bucket: (jca, jcb)}); 0 = off. The leading JC interval of a job maps
to its stage 0 (wgs_stage_at) and wgs_cta_of counts it, so every user of the ranges agrees.
Hybrid file (needs patch_rtcost.py applied first); default 0: compiles as before.
usage: python tools/patch_jobc.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_JOBC\n#define OKC_JOBC 0  // tools/patch_jobc.py (needs RTCOST)\n#endif\n"
    "#if OKC_JOBC && !OKC_RTCOST\n#undef OKC_JOBC\n#define OKC_JOBC 0\n#endif")
rep("""  unsigned long long wgsPA, wgsPB;  // RTCOST: this launch's stream-K cost tables (packed bytes, n-tiles 1..8)""",
    """  unsigned long long wgsPA, wgsPB;  // RTCOST: this launch's stream-K cost tables (packed bytes, n-tiles 1..8)
  uint32_t wgsJC;  // JOBC: per-job start cost (JCA | JCB << 16, stage-cost units)""")
# job start cost helper (after the WGS_COST macro)
rep("""#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif""", """#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif
#if OKC_JOBC
// JOBC: job j's start cost in phase pb (0 for job 0; mode 2: only where the n-tile count changes)
__device__ __forceinline__ uint32_t wgs_jc(const Smem& S, int pb, int j) {
  if (j == 0) return 0u;
  if (OKC_JOBC == 2 && ((S.jC[j] + 7) >> 3) == ((S.jC[j - 1] + 7) >> 3)) return 0u;
  return (S.lut[251] >> (pb ? 16 : 0)) & 0xFFFFu;
}
#else
#define wgs_jc(S_, pb_, j_) 0u
#endif""")
# kernel entry: the job costs into the LUT
rep("""    reinterpret_cast<unsigned long long*>(S.lut + 252)[1] = p.wgsPB;
#endif""", """    reinterpret_cast<unsigned long long*>(S.lut + 252)[1] = p.wgsPB;
#if OKC_JOBC
    S.lut[251] = p.wgsJC;
#endif
#endif""")
# prefix: the job's start cost before its stages
rep("""    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
    accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;""", """    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += ((uint32_t)WGS_COST(S, 0, S.jC[j]) << 9) + wgs_jc(S, 0, j);
    accB += ((uint32_t)WGS_COST(S, 1, S.jC[j]) << 8) + wgs_jc(S, 1, j);""")
# stage at cost position x: the leading JC interval is stage 0 of the job
rep("""  const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);""", """  const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);
  const uint32_t jc = wgs_jc(S, pb, lo);
  const uint32_t dx = x - (uint32_t)pre[lo];
  return (lo << (9 - pb)) + (dx < jc ? 0 : (int)((dx - jc) / cs));""")
# the CTA holding stage s: end cost of stage s includes the job's start cost
rep("""  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);""",
    """  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + wgs_jc(S, pb, j) + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);""")
# launcher: per-bucket job costs
rep("""static inline int okc_cost_bucket(int64_t M) { return M <= 48 ? 0 : M <= 96 ? 1 : M <= 192 ? 2 : 3; }""",
    """static inline int okc_cost_bucket(int64_t M) { return M <= 48 ? 0 : M <= 96 ? 1 : M <= 192 ? 2 : 3; }
static uint32_t g_okc_jc[4] = {0u, 0u, 0u, 0u};  // JOBC: JCA | JCB << 16 per bucket
void okc_set_jobc(int64_t bucket, int64_t jca, int64_t jcb) {
  if (bucket < 0 || bucket > 3) return;
  g_okc_jc[bucket] = (uint32_t)(jca & 0xFFFF) | ((uint32_t)(jcb & 0xFFFF) << 16);
}""")
rep("""  p.wgsPB = g_okc_costB[okc_cost_bucket(x.size(0))];""", """  p.wgsPB = g_okc_costB[okc_cost_bucket(x.size(0))];
  p.wgsJC = g_okc_jc[okc_cost_bucket(x.size(0))];""")
out = full[:_a] + src + full[_b:]
assert out.count("void okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk);\n'''") == 1
out = out.replace("void okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk);\n'''",
                  "void okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk);\nvoid okc_set_jobc(int64_t bucket, int64_t jca, int64_t jcb);\n'''")
assert out.count('functions=["okc_run", "okc_set_pdl", "okc_set_costs"],') == 1
out = out.replace('functions=["okc_run", "okc_set_pdl", "okc_set_costs"],', 'functions=["okc_run", "okc_set_pdl", "okc_set_costs", "okc_set_jobc"],')
old_py = """            if hasattr(_m, "okc_set_costs"):
                _m.okc_set_costs(_b, _X__pack8s(_ta), _X__pack8s(_tb))"""
assert out.count(old_py) == 1
out = out.replace(old_py, old_py + """
        for _b, (_ja, _jb) in globals().get("_X_JOBC", {}).items():  # JOBC: per-job start costs per batch bucket
            if hasattr(_m, "okc_set_jobc"):
                _m.okc_set_jobc(_b, int(_ja), int(_jb))""")
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
