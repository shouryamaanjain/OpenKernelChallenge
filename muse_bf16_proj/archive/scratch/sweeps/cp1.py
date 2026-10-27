# sweep cp1: m=1/8 rd with in-flight depth from the cp.async W ring (code bits 3-4: CP 2 / 3; 117 / 125 = 229-style
# with CP 2 / 3) and next-early (OPT 8, code 512), all with VE (bit 23), next to the current H200 picks. The H200
# stream probe (probe43b) puts 28.3 MB at ~7.3 us judge vs qkv m=1 9.2: rd ST=1 keeps ~24 KB per CTA in flight.
NAME = "cp1"
V = 1 << 23
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("qkv_gate", 1): [rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 117 | V), rd(1, 1, 16, 1, 125 | V), rd(1, 1, 16, 1, 741 | V),
                      rd(1, 1, 8, 1, 125 | V), rd(1, 1, 16, 1, 101 | 512 | V)],
    ("qkv_gate", 8): [rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 117 | V), rd(1, 1, 16, 1, 125 | V), rd(1, 1, 16, 1, 741 | V)],
    ("pooler", 1): [rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 117 | V), rd(1, 1, 16, 1, 125 | V), rd(1, 1, 16, 1, 741 | V)],
    ("pooler", 8): [rd(1, 1, 16, 1, 37), rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 117 | V), rd(1, 1, 16, 1, 125 | V)],
    ("o", 1): [rd(1, 2, 8, 1, 229 | V), rd(1, 1, 8, 1, 117 | V), rd(1, 1, 8, 1, 125 | V), rd(1, 1, 8, 1, 741 | V)],
    ("o", 8): [rd(1, 2, 8, 1, 229 | V), rd(1, 1, 8, 1, 117 | V), rd(1, 1, 8, 1, 125 | V)],
    ("unpooler", 1): [("r8", 16, 1), rd(1, 2, 8, 4, 101), rd(1, 1, 8, 4, 117 | V), rd(1, 1, 16, 2, 125 | V)],
    ("unpooler", 8): [("r8", 16, 1), rd(1, 2, 8, 4, 101 | V), rd(1, 1, 8, 4, 117 | V), rd(1, 1, 16, 2, 125 | V)],
}
