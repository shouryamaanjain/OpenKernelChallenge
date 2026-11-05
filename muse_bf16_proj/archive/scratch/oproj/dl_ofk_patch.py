#!/usr/bin/env python3
"""Layer patch: OFK = the T <= 32 o-proj on full-K 64-row CTAs (scratch/oproj/ofk.cu).

final56's o-proj (wgemm on 128-row x 64-k BF16 tiles) splits K across 2 CTAs per row block: 8-ish x TMAs after the PDL
wait, one 4-wgmma group per stage, and a split-K flush (smem staging + red.add.v4 of 128 x TN partials into the
zero-at-rest accumulator). OFK gives each of 128 CTAs 64 rows x all 16 k-chunks of the SAME tiles (the 8 KB row halves):
all W issued before the wait (pcap > 0: at most pcap 8 KB chunks in flight, unpaced once the wait releases), x in one 3D
TMA after it, 4 warpgroups x 4 k-chunks, partials summed in smem, plain float4 stores into the same accumulator a (every
element written; bnd4 still re-zeroes a after reading it, which OFK does not need but does not mind). zbuf zeroing kept.
Knobs: MUSE_OFK (bit 0 T = 1, bit 1 T 2..8, bit 2 T 9..16, bit 3 T 17..32; default %s), MUSE_OFK_PC (pcap for the four
ranges, comma list, default 4,4,4,4).
usage: dl_ofk_patch.py BASE OUT [--rename SFX] [--default MASK]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
rename, dflt = arg("--rename"), arg("--default", "0")
s = open(base).read()
a0 = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
a1 = s.index('"""', a0)
cu = s[a0:a1]


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


ofk = open(os.path.join(HERE, "ofk_min.cu")).read() + "".join(l + "\n" for l in open(os.path.join(HERE, "ofkr.cu")).read().split("\n") if not l.startswith("//"))
anchor = "template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel("
cu = rep1(cu, anchor, ofk + anchor)
s = s[:a0] + cu + s[a1:]
s = rep1(s, '''functions=["cdr_set", "wgemmc", "wgemm", ''', '''functions=["cdr_set", "wgemmc", "wgemm", "ofk", "ofkr", ''')
c0 = s.index('CPP_SRC = """') + len('CPP_SRC = """')
s = s[:c0] + "\nvoid ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\nvoid ofkr(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);" + s[c0:]
s = rep1(s, '''    if T <= GEMV_MAX_T:
        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID) if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else (_OGRID16 if T <= _OGT else 0)
        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1,''', '''    if T <= GEMV_MAX_T and (_OFK >> _ofk_bit(T)) & 1:
        (ext.ofkr if (_OFK_RING >> _ofk_bit(T)) & 1 else ext.ofk)(st["o_t"], og, a, qz if qz is not None else _NOZERO[0], _OFK_PC[_ofk_bit(T)] | (_OFK_NWG << 8) | (_OFK_R[_ofk_bit(T)] << 16))
    elif T <= GEMV_MAX_T:
        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID) if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else (_OGRID16 if T <= _OGT else 0)
        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1,''')
s = rep1(s, '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n', '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n'
         '_OFK = int(os.environ.get("MUSE_OFK", "%s"))\n'
         '_OFK_PC = [int(v) for v in os.environ.get("MUSE_OFK_PC", "4,4,4,4").split(",")]\n'
         '_OFK_NWG = int(os.environ.get("MUSE_OFK_NWG", "4"))\n'
         '_OFK_RING = int(os.environ.get("MUSE_OFK_RING", "0"))\n'
         '_OFK_R = [int(v) for v in os.environ.get("MUSE_OFK_R", "0,0,0,0").split(",")]\n'
         'def _ofk_bit(T):\n    return 0 if T == 1 else 1 if T <= 8 else 2 if T <= 16 else 3\n' % dflt)
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
