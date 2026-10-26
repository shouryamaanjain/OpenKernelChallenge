"""T <= 8 sliding: the o-proj GEMV on fewer, bigger CTAs that hold all their weight tiles (10 stages, prefetched before
the PDL wait) and cannot co-reside with an attention CTA, so the attention's SMs carry no o-proj weight traffic.
python build_ogrid.py base.py out.py tag   (knobs: _OGRID (0 off), _OGRID_FULL (also full layers))"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:120])
    s = s.replace(old, new)


# kernel: delay in bits 16-23 only (bits 24-31 carry the host's grid override)
rep("            if (prew >> 16) __nanosleep((prew >> 16) * 1000);\n            const int nw0 = npre < (prew & 0xffff) ? npre : (prew & 0xffff);",
    "            if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);\n            const int nw0 = npre < (prew & 0xffff) ? npre : (prew & 0xffff);")
# launcher: grid parameter
rep("""static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew) {""", """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, int grid = 132) {""")
rep("    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);",
    "    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);")
rep("""    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);""",
    """    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);""")
# python: knob and call
rep("\ndef kernel_fn(data, st):\n", "\n_OGRID = 116   # T <= 8 sliding: o-proj CTAs (0: all SMs, 6 stages)\n_OGRID_FULL = 0\n\ndef kernel_fn(data, st):\n")
rep("""        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((_ODELAY << 16) if (T <= 8 and window) else 0))""",
    """        og_ = _OGRID if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else 0
        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | ((_ODELAY << 16) if (T <= 8 and window) else 0) | (og_ << 24))""")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
