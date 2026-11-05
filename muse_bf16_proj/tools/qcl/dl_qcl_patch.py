#!/usr/bin/env python3
"""Layer patch QCL: the T <= 8 qkv GEMV (rd, 144 strips of 16 rows -> 144 CTAs x 16 warps on 132 SMs) as cluster split-K.

The base grid puts 2 CTAs (32 warps) on 12 SMs. When rd is ALU-bound (the H200, see the proj session's issue-bound rd
probes), those 12 SMs set the kernel end. Local H100 proxy with extra ALU work per unit: stress 8: doubled-SM
CTAs end 11.17 vs 10.35 us; stress 24: 19.7 vs 10.9. QCL reuses the T 9-16 packing (st["uk_q16_units"/"uk_q16_esc"],
WK 4, CS 4, KU 8): 576 CTAs x 4 warps, max 20 warps per SM (avg 17.5), K split over a 4-CTA cluster, DSMEM reduce.
Bitwise identical outputs to the base config (local T = 1 and T = 8). H100: +0.3 us unstressed; -0.3 us (stress 8),
-4.8 us (stress 24).
Knob MUSE_QCL (default %s): bit 0 = CS 4 / WK 4 cluster path at T = 1; bit 3 = CS 8 / WK 2 instead (own packing\nst uk_q2_*: 1152 CTAs x 2 warps, max 9 CTAs per SM vs avg 8.7); bit 2 = also at T 2-8; bit 1 = OWNER reduce.
usage: dl_qcl_patch.py BASE OUT [--default N]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dflt = arg("--default", "0")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


old = "RDX(1, 1, 16, 1, 8, 9007199263130213) RDX(1, 1, 16, 1, 8, 9007199263130341)"
s = rep1(s, old, old + " RDX(1, 1, 4, 4, 8, 9007199263130213) RDX(1, 1, 4, 4, 8, 9007199263130341) RDX(1, 1, 2, 8, 8, 9007199263130213) RDX(1, 1, 2, 8, 8, 9007199263130341)")
s = rep1(s, '_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23))}',
         '_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23)), 2: (1, 1, 2, 8, 613 | (1 << 23))}')
s = rep1(s, '''    if b == 8 and _QNEW:
        code = (613 if T == 1 else 741) | (1 << 23) | (1 << 53)''', '''    if b == 8 and _QNEW:
        code = (613 if T == 1 else 741) | (1 << 23) | (1 << 53)
        if (_QCL & 9) and (T == 1 or _QCL & 4):
            q = "uk_q2" if _QCL & 8 else "uk_q16"
            _uk_mod().rd_run(st[q + "_units"], x, out, st[q + "_esc"], st["uk_q_KB"], st["uk_q_base"], 1, 1, 2 if _QCL & 8 else 4, 8 if _QCL & 8 else 4, 1, code | (256 if _QCL & 2 else 0))
            return''')
s = rep1(s, '_QNEW = int(os.environ.get("MUSE_QNEW", "1"))', '_QNEW = int(os.environ.get("MUSE_QNEW", "1"))\n_QCL = int(os.environ.get("MUSE_QCL", "%s"))' % dflt)
s = rep1(s, 'load_inline("muse_layer_v388_uk", cpp_sources=UK_CPP', 'load_inline("muse_layer_v388_ukq", cpp_sources=UK_CPP')
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
