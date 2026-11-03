"""v427 EP: the moe session's EREL / PFL2 (their tools/patch_erel.py) in our XMOE embed, RUN-TIME switchable so one
build serves in-job A/B probes. The WGS consumer frees a weight slot only when the stage's last code group starts
(~3/4 into the stage): of the 3 x 36 KB ring only ~2.3 stages are in flight per SM and narrow-N SMs cap near the fair
DRAM share, unable to use the slack of tensor-bound wide-N SMs.
EREL (compiled for NTT <= OKC_EREL, default 2; on when p.erel): the stage loads all four code groups up front and frees
the weight slot before any decode. PFL2 (compiled with -DOKC_PFL2=1; on when p.pfl2 = K > 0): the weight producer also
issues cp.async.bulk.prefetch.L2 for the stage K positions ahead in its phase order (from its p.pfl2f-th issued stage).
Python: _XEREL / _XPFL2 / _XPFL2F -> okc_set_xopt() before every launch (captured per graph). Needs v424 (RTC).
usage: python dev/build_v427.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
full = open(src_f).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1, where="cuda"):
    global src, full
    if where == "cuda":
        n = src.count(old); assert n == cnt, (n, cnt, old[:120]); src = src.replace(old, new)
    else:
        n = full.count(old); assert n == cnt, (n, cnt, old[:120]); full = full.replace(old, new)


rep("#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n",
    "#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n#ifndef OKC_EREL\n#define OKC_EREL 0\n#endif\n#ifndef OKC_PFL2\n#define OKC_PFL2 0\n#endif\n")
rep("unsigned long long wgsPA, wgsPB;\n", "unsigned long long wgsPA, wgsPB;\nint erel, pfl2, pfl2f;\n")
rep("unsigned long long wgsP[2];\n", "unsigned long long wgsP[2];\nint erel, pfl2, pfl2f;\n")
rep("S.wgsP[0] = p.wgsPA; S.wgsP[1] = p.wgsPB;\n", "S.wgsP[0] = p.wgsPA; S.wgsP[1] = p.wgsPB;\nS.erel = p.erel; S.pfl2 = p.pfl2; S.pfl2f = p.pfl2f;\n")
rep("""uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
const uint2 scg = scs;
if (lg < 3) {
cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
} else if (lane == 0) {
mbar_arrive1(S.bars + BW_E + ws);
}""", """uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#if OKC_EREL
const bool erel_ = NTT <= OKC_EREL && S.erel;   // v427 EREL (moe session): all code groups up front, slot freed first
#else
constexpr bool erel_ = false;
#endif
uint4 cwe1 = cwn, cwe2 = cwn, cwe3 = cwn;
if (erel_) {
cwe1 = *reinterpret_cast<const uint4*>(pc + ((4 + wp) * 32 + lane) * 16);
cwe2 = *reinterpret_cast<const uint4*>(pc + ((8 + wp) * 32 + lane) * 16);
cwe3 = *reinterpret_cast<const uint4*>(pc + ((12 + wp) * 32 + lane) * 16);
if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);
}
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = !erel_ ? cwn : lg == 0 ? cwn : lg == 1 ? cwe1 : lg == 2 ? cwe2 : cwe3;
const uint2 scg = scs;
if (erel_) {
} else if (lg < 3) {
cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
} else if (lane == 0) {
mbar_arrive1(S.bars + BW_E + ws);
}""")
rep("""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }""", """asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#if OKC_PFL2
if (S.pfl2 > 0 && n >= S.pfl2f && i + S.pfl2 < g1 - g0) {   // v427 PFL2 (moe session): the stage K ahead into L2
int gp = sp + i + S.pfl2;
if (gp >= g1) gp = g0 + (gp - g1);
const int up = gp >> 4, stp = gp & 15, jp = up >> ubl, ubp = up & ((1 << ubl) - 1);
const unsigned char* srcp = base + ((size_t)(((S.jE[jp] << ubl) + ubp) * 16 + stp)) * (size_t)UNIT_BYTES;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\\n" ::"l"(srcp), "r"(UNIT_BYTES) : "memory");
}
#endif
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }""")
rep("void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\n",
    "void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\n"
    "static int g_okc_erel = 0, g_okc_pfl2 = 0, g_okc_pfl2f = 3;   // v427 EP\n"
    "void okc_set_xopt(int64_t erel, int64_t pfl2, int64_t pfl2f) { g_okc_erel = (int)erel; g_okc_pfl2 = (int)pfl2; g_okc_pfl2f = (int)pfl2f; }\n")
rep("p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\n", "p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\np.erel = g_okc_erel; p.pfl2 = g_okc_pfl2; p.pfl2f = g_okc_pfl2f;\n")
full = full[:_a] + src + full[_b:]
rep("void okc_set_costs(int64_t pa, int64_t pb);\n'''", "void okc_set_costs(int64_t pa, int64_t pb);\nvoid okc_set_xopt(int64_t erel, int64_t pfl2, int64_t pfl2f);\n'''", where="py")
rep('"okc_set_ytok", "okc_set_costs"],', '"okc_set_ytok", "okc_set_costs", "okc_set_xopt"],', where="py")
rep('''_XRTC = {}   # v424''', '''_XEREL = int(os.environ.get("MUSE_XEREL", "0"))   # v427: XMOE EREL (early weight-slot release, NTT <= 2) at run time
_XPFL2 = int(os.environ.get("MUSE_XPFL2", "0"))   # v427: XMOE L2 prefetch of the weight stage K ahead (0 = off)
_XPFL2F = int(os.environ.get("MUSE_XPFL2F", "3"))
_XRTC = {}   # v424''', where="py")
rep(''' + (("-DOKC_RTC=1",) if _XRTC_ON else ())''', ''' + (("-DOKC_RTC=1", "-DOKC_EREL=2", "-DOKC_PFL2=1") if _XRTC_ON else ())''', where="py")
rep('''    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
''', '''    xsf = xsf + (("-DOKC_RTC=1", "-DOKC_EREL=2", "-DOKC_PFL2=1") if (_XRTC_ON and xs["sfx"]) else ())   # v424 / v427
''', where="py")
rep('''        xe.okc_set_costs(''', '''        xe.okc_set_xopt(_XEREL, _XPFL2, _XPFL2F)   # v427
        xe.okc_set_costs(''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
