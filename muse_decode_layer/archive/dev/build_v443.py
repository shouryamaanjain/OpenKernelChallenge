# v443 MPFR: moeprep's routing warps use FASTR (8 thresholded warp maxima over unique keys = the same set and order as
# the sort-network + merge rounds, as moe8's v414) when clear bit 16 is set; knob _MPFR.
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
L0 = s.index("__global__ void __launch_bounds__(512, 3) moeprep_kernel")
a = s.index("MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)\nMP_CAS(k0, k2)", L0)
b = s.index("uint32_t mine = k0;", a)
blk = s[a:b]
assert blk.count("for (int s = 1; s < 32; s <<= 1) {") == 1 and b - a < 1200
new = ("if (clear & 16) {   // v443 MPFR\n"
       "uint32_t thr = 0xFFFFFFFFu, t0, t1, t2, t3, t4, t5, t6, t7;\n"
       "#define MP_TOPR(tk) { const uint32_t a0 = k0 < thr ? k0 : 0u, a1 = k1 < thr ? k1 : 0u, a2 = k2 < thr ? k2 : 0u, a3 = k3 < thr ? k3 : 0u, "
       "a4 = k4 < thr ? k4 : 0u, a5 = k5 < thr ? k5 : 0u, a6 = k6 < thr ? k6 : 0u, a7 = k7 < thr ? k7 : 0u; "
       "thr = __reduce_max_sync(0xffffffffu, max(max(max(a0, a1), max(a2, a3)), max(max(a4, a5), max(a6, a7)))); tk = thr; }\n"
       "MP_TOPR(t0) MP_TOPR(t1) MP_TOPR(t2) MP_TOPR(t3) MP_TOPR(t4) MP_TOPR(t5) MP_TOPR(t6) MP_TOPR(t7)\n"
       "#undef MP_TOPR\n"
       "k0 = t0; k1 = t1; k2 = t2; k3 = t3; k4 = t4; k5 = t5; k6 = t6; k7 = t7;\n"
       "} else {\n" + blk + "}\n")
s = s[:a] + new + s[b:]
def rep(old, new_, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new_)
rep("""                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)""",
    """                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (16 if _MPFR else 0), rfl, 132)""")
rep("""        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4, st["nozi"], 0)""",
    """        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, (0 if _MPDRY32 else 4) | (16 if _MPFR else 0), st["nozi"], 0)""")
rep('_UZK = int(os.environ.get("MUSE_UZK", "0"))', '_MPFR = int(os.environ.get("MUSE_MPFR", "0"))   # v443: FASTR routing in moeprep\n_UZK = int(os.environ.get("MUSE_UZK", "0"))')
open(out, "w").write(s)
print(out, len(s.encode()))
