"""v414 moe8 FR fast routing (H200 stamps sub_m8il23: after the PDL wait the routing warp spends 1.28 us in the top-8
sorting network + 5-round butterfly merge and 1.03 us building the T = 1 tables before the first weight TMA):
- top-8 of the 256 scores by 8 thresholded warp maxima (per-lane max of keys below the last pick, one redux.sync.max
  each); keys are unique (expert index in the low byte), so the set AND the order equal the old sort's (bit-identical
  ids / weights).
- T = 1 tables from the local-expert mask (__reduce_or_sync): no match_any / ntok reset / re-read chain.
Runtime switch: grid bit 56 (knob _M8FASTR, default 1); the old path stays for A/B.
usage: python3 dev/build_v414.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
full = open(src_f).read()
a = full.index('\nMOE8_SRC = r"""') + 1
b = full.index('"""', a + 20)
src = full[a:b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:100])
    src = src.replace(old, new)


rep("int froute;\n", "int froute;\nint fastr;\n")
OLD_SORT = """MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k1, k2) MP_CAS(k5, k6)
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k2, k4) MP_CAS(k3, k5)
MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
for (int s = 1; s < 32; s <<= 1) {
const uint32_t o0 = __shfl_xor_sync(FULL, k7, s), o1 = __shfl_xor_sync(FULL, k6, s);
const uint32_t o2 = __shfl_xor_sync(FULL, k5, s), o3 = __shfl_xor_sync(FULL, k4, s);
const uint32_t o4 = __shfl_xor_sync(FULL, k3, s), o5 = __shfl_xor_sync(FULL, k2, s);
const uint32_t o6 = __shfl_xor_sync(FULL, k1, s), o7 = __shfl_xor_sync(FULL, k0, s);
k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
uint32_t mine = k0;
"""
NEW_SORT = """if (p.fastr) {   // v414: the 8 largest keys by thresholded warp maxima (unique keys: same set and order)
uint32_t thr = 0xFFFFFFFFu, t0, t1, t2, t3, t4, t5, t6, t7;
#define M8_TOPR(tk) { const uint32_t a0 = k0 < thr ? k0 : 0u, a1 = k1 < thr ? k1 : 0u, a2 = k2 < thr ? k2 : 0u, \\
a3 = k3 < thr ? k3 : 0u, a4 = k4 < thr ? k4 : 0u, a5 = k5 < thr ? k5 : 0u, a6 = k6 < thr ? k6 : 0u, a7 = k7 < thr ? k7 : 0u; \\
thr = __reduce_max_sync(FULL, max(max(max(a0, a1), max(a2, a3)), max(max(a4, a5), max(a6, a7)))); tk = thr; }
M8_TOPR(t0) M8_TOPR(t1) M8_TOPR(t2) M8_TOPR(t3) M8_TOPR(t4) M8_TOPR(t5) M8_TOPR(t6) M8_TOPR(t7)
#undef M8_TOPR
k0 = t0; k1 = t1; k2 = t2; k3 = t3; k4 = t4; k5 = t5; k6 = t6; k7 = t7;
} else {
""" + OLD_SORT.replace("uint32_t mine = k0;\n", "") + """}
uint32_t mine = k0;
"""
rep(OLD_SORT, NEW_SORT)
rep("""{
const int npairs = p.T * TOPK;
int v0 = p.froute ? (fr_e >= 0 ? fr_e - ls : -1) :""", """if (p.froute && p.fastr) {   // v414: T = 1 tables from the local-expert mask (one route per selected expert)
const unsigned lt = (1u << lane) - 1;
const int vl = (fr_e >= 0 && fr_e - ls >= 0 && fr_e - ls < NEXP) ? fr_e - ls : -1;
const unsigned act = __reduce_or_sync(FULL, vl >= 0 ? (1u << vl) : 0u);
if (vl >= 0) { S.tok[vl][0] = (unsigned char)0; S.route[vl][0] = (unsigned short)lane; }
S.ntok[lane] = (int)((act >> lane) & 1u);
if ((act >> lane) & 1u) S.ex[__popc(act & lt)] = lane;
S.gs1[lane] = g1r;
S.gs2[lane] = g2r;
__syncwarp();
const int E_ = __popc(act), U_ = 64 * E_;
const int u0 = m8_u0(cl, U_, ncl, p.front), u1 = m8_u0(cl + 1, U_, ncl, p.front);
for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
S.unch[lane] = (int)((act >> lane) & 1u);
S.ubase[lane] = 64 * __popc(act & lt);
if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
} else {
const int npairs = p.T * TOPK;
int v0 = p.froute ? (fr_e >= 0 ? fr_e - ls : -1) :""")
rep("""p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
""", """p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
p.fastr = (int)((grid >> 56) & 0x1);
""")
full = full[:a] + src + full[b:]


def rep2(old, new, cnt=1):
    global full
    n = full.count(old)
    assert n == cnt, (n, old[:100])
    full = full.replace(old, new)


rep2("""((1 << 51) if fr else 0)""", """((1 << 51) if fr else 0) | (_M8FASTR << 56)""")
rep2("""_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))
""", """_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))
_M8FASTR = int(os.environ.get("MUSE_M8FASTR", "1"))   # v414: FR top-8 by redux maxima + mask tables
""")
open(out_f, "w").write(full)
compile(full, out_f, "exec")
print("wrote", out_f, len(full.encode()))
