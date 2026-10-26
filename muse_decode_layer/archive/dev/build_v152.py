"""v152 = v151 + a runtime limit of 3 weight stages in flight in the moe kernel's A-only phases (no W units; the W path wants the
deeper ring) for T <= _MOED3 (4 ring slots stay
allocated; the producer issues stage n only once stage n - 3 is consumed, the same rule NSLOT 3 gives). Dependent
loads (counter polls, inter / B rows, cold code) queue behind the SM's in-flight TMA data: H100 NSLOT 3 vs 4 was
d1 -1.9, v1 -0.8, d16 -1.0 us but v16 +2.0, v32 +6.2 (the W path wants the deeper ring), hence per T.
Knob bit 17 of the moe rr word.
python build_v152.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v151.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v152.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v152"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:140])
    s = s.replace(old, new)


rep("  int dqgrab;                // dynamic pool: A units claimed per atomic\n",
    "  int dqgrab;                // dynamic pool: A units claimed per atomic\n"
    "  int depth3;                // layer: at most 3 weight stages in flight (small T: shorter queues for dependent loads)\n")
rep("      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);\n      d.stage = st;\n",
    "      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);\n"
    "      if (p.depth3 && S.nW[ph] == 0 && n >= 3) {   // A-only phase: stage n - 3 consumed (implies n - 4), 3 in flight\n"
    "        const int m = n - 3;\n"
    "        mbar_wait_s(bars_s + (NSLOT + m % NSLOT) * 8, (m / NSLOT) & 1);\n"
    "      }\n"
    "      d.stage = st;\n")
rep("  p.wadapt = (int)((rr >> 16) & 1);\n",
    "  p.wadapt = (int)((rr >> 16) & 1);\n  p.depth3 = (int)((rr >> 17) & 1);\n")
rep("\ndef kernel_fn(data, st):\n",
    "\n_MOED3 = 32   # T <= this: the moe kernel keeps at most 3 weight stages in flight in phases without W units (0: never)\n\ndef kernel_fn(data, st):\n")
# the three moe_forward call sites pass _MOERR: add bit 17 by T
n = s.count("st[\"mgrid\"], _MOERR,")
assert n == 3, n
s = s.replace("st[\"mgrid\"], _MOERR,", "st[\"mgrid\"], _MOERR | ((1 << 17) if T <= _MOED3 else 0),")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
