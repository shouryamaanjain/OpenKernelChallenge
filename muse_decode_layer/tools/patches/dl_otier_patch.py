#!/usr/bin/env python3
"""Layer patch OTIER: tiered unit split for the 1 < T <= 8 sliding o-proj (wgemm<8,10>, grid _OGRID8 132) beside lean8s.

At v1 sliding, lean8s holds 64 SMs (87 KB CTAs) until it ends, and the o-proj's 170 KB CTAs cannot co-reside with it:
only CTAs 0..67 start during the attention; CTAs 68..131 enter at the PDL release and then pre-load all ~8 of their
16 KB tiles (local per-CTA stamps: stage0 max +2.9 us, last consumer +6.3 us after the release vs +4.8 at d1).
OTIER gives the first G CTAs N units each (all pre-wait at N <= 10) and splits the rest evenly over the late CTAs
(N = 10: 5-6 units each). Same additions, different split-K grouping (fp32 red.add order noise only).
Knob MUSE_OTIER = G | (N << 8) (default %s; 2628 = 68 CTAs x 10 units), carried to the kernel in cdr bits 8-23 for the
o-proj launch only (cdr restored right after). Main module renamed muse_layer_v384z62t.
usage: dl_otier_patch.py BASE OUT [--default N]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dflt = arg("--default", "0")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


s = rep1(s, """const int u0 = zk_ ? min(U, (int)blockIdx.x * zk_) : (int)((long)U * blockIdx.x / gridDim.x);
const int u1 = zk_ ? min(U, ((int)blockIdx.x + 1) * zk_) : (int)((long)U * (blockIdx.x + 1) / gridDim.x);
const int nu = u1 - u0;""", """const int tg1_ = ZM ? 0 : (cdr >> 8) & 0xff, tn1_ = ZM ? 0 : (cdr >> 16) & 0xff;
const bool tier_ = tg1_ > 0 && tn1_ > 0 && tg1_ < (int)gridDim.x && tg1_ * tn1_ <= U;
const int tb_ = (int)blockIdx.x - tg1_, tr_ = U - tg1_ * tn1_, tl_ = (int)gridDim.x - tg1_;
const int u0 = tier_ ? (tb_ < 0 ? (int)blockIdx.x * tn1_ : tg1_ * tn1_ + (int)((long)tr_ * tb_ / tl_))
: zk_ ? min(U, (int)blockIdx.x * zk_) : (int)((long)U * blockIdx.x / gridDim.x);
const int u1 = tier_ ? (tb_ < 0 ? ((int)blockIdx.x + 1) * tn1_ : tg1_ * tn1_ + (int)((long)tr_ * (tb_ + 1) / tl_))
: zk_ ? min(U, ((int)blockIdx.x + 1) * zk_) : (int)((long)U * (blockIdx.x + 1) / gridDim.x);
const int nu = u1 - u0;""")
line = """        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24) | (_XFIRST_W << 23))\n"""
s = rep1(s, line, """        otier = (_OTIER << 8) if (_OTIER and 1 < T <= 8 and window and og_) else 0
        if otier:
            ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1) | otier)
""" + line + """        if otier:
            ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))
""")
s = rep1(s, '_OGRID8 = int(os.environ.get("MUSE_OGRID8", "132"))', '_OGRID8 = int(os.environ.get("MUSE_OGRID8", "132"))\n_OTIER = int(os.environ.get("MUSE_OTIER", "%s"))' % dflt)
s = rep1(s, 'load_inline("muse_layer_v384z62c", cpp_sources=CPP_SRC,', 'load_inline("muse_layer_v384z62t", cpp_sources=CPP_SRC,')
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
