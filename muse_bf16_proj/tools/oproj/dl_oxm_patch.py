#!/usr/bin/env python3
"""Layer patch OXM: the T <= 8 o-proj on wgemmc's XM consumer with 12-bit CT weights (st["o_c"] = _ct_compress(o)).

The H200 TL shows the d1 o-proj DRAM-bound after its PDL wait (stages land up to +4.6 us after the attention). 12-bit tiles
cut its stream from 16.8 MB to 12.6 MB (+~0.2 MB escape records, ~770 escapes). The earlier 12-bit o-proj (_OPC, Nov 3)
used the RS-wgmma consumer, which is issue-bound on the H200; XM (per-warp mma.sync, own-slot release) is the consumer that
made the 12-bit pooler win on Nov 4. Call: wgemmc(*o_c, og, a, a, 8192, 8192, 1, zbuf, prew, nozi) with XU + XM, all units
pre-wait (nw0 MUSE_OXM_NW0, default 8), pacing = the o-proj's own _opc_field(T). Knob MUSE_OXM: bit 0 T = 1, bit 1 T 2..8
(default 0). Applies on final56 or on top of dl_ofk_patch.py (OXM is checked first).
usage: dl_oxm_patch.py BASE OUT [--rename SFX] [--default MASK]"""
import sys
base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
rename, dflt = arg("--rename"), arg("--default", "0")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


a0 = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
a1 = s.index('"""', a0)
cu = s[a0:a1]
cu = rep1(cu, "launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, g_cdr);",
          "launch_pdl(k, dim3(g_wgc_grid > 0 ? g_wgc_grid : 132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, g_cdr);")
cu = rep1(cu, "template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>\nstatic void wgemmc_launch(",
          "static int g_wgc_grid = 0;\nvoid wgc_grid(int64_t g) { g_wgc_grid = (int)g; }\ntemplate <int TN, int S, bool MS = false, bool XU = false, int XM = 0>\nstatic void wgemmc_launch(")
s = s[:a0] + cu + s[a1:]
s = rep1(s, '''functions=["cdr_set", "wgemmc", ''', '''functions=["cdr_set", "wgc_grid", "wgemmc", ''')
c0 = s.index('CPP_SRC = """') + len('CPP_SRC = """')
s = s[:c0] + "\nvoid wgc_grid(int64_t g);" + s[c0:]
s = rep1(s, '''        "o_t": _pack_tiles(weights["o"].contiguous()),''', '''        "o_t": _pack_tiles(weights["o"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),''')
call = '''        ext.wgc_grid(_OXM_GRID1 if T == 1 else _OXM_GRID8)
        ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0],
                   _OXM_NW0 | (_opc_field(T) << 8) | (1 << 16) | (1 << 21) | (1 << 22) | (1 << 28) | (1 << 29), st["nozi"])
        ext.wgc_grid(0)
'''
if '    if T <= GEMV_MAX_T and (_OFK >> _ofk_bit(T)) & 1:' in s:
    s = rep1(s, '    if T <= GEMV_MAX_T and (_OFK >> _ofk_bit(T)) & 1:',
             '    if T <= 8 and (_OXM >> (0 if T == 1 else 1)) & 1 and st.get("o_c") is not None:\n' + call +
             '    elif T <= GEMV_MAX_T and (_OFK >> _ofk_bit(T)) & 1:')
else:
    s = rep1(s, '''    if T <= GEMV_MAX_T:
        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID)''', '    if T <= 8 and (_OXM >> (0 if T == 1 else 1)) & 1 and st.get("o_c") is not None:\n' + call + '''    elif T <= GEMV_MAX_T:
        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID)''')
s = rep1(s, '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n', '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n'
         '_OXM = int(os.environ.get("MUSE_OXM", "%s"))\n_OXM_NW0 = int(os.environ.get("MUSE_OXM_NW0", "8"))\n'
         '_OXM_GRID1 = int(os.environ.get("MUSE_OXM_GRID1", "116"))\n_OXM_GRID8 = int(os.environ.get("MUSE_OXM_GRID8", "132"))\n' % dflt)
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
