# rd pick -> template parameters, registers (from cuobjdump --dump-resource-usage), CTAs/SM and warps/SM
#   python3 scratch/runs32/rdocc.py <sub.py> <resource-usage.txt> [layer:m ...]
import ast, re, sys
SUB, RES = sys.argv[1:3]
s = open(SUB).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M).group(1)
ents = [tuple(int(v) for v in e) for e in re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl)]
def code_xj(c): return ((3 if (c >> 17) & 1 else 2 if (c >> 10) & 1 else 1) if (c >> 1) & 1 else 0)
def code_wr(c): return 1 << ((c >> 11) & 3)
def code_cp(c): return (c >> 3) & 3
def code_opt(c):
    b = lambda i: (c >> i) & 1
    return ((b(57) << 26) | (b(56) << 27) | (b(55) << 28) | (b(53) << 30) | (b(52) << 25) | (b(43) << 29) | (b(38) << 24) | (b(37) << 23) |
            (b(36) << 22) | (b(35) << 21) | (b(34) << 20) | (b(33) << 19) | (b(32) << 18) | (b(31) << 17) | ((c >> 6) & 15) | (((c >> 18) & 3) << 4) |
            (b(20) << 6) | (((c >> 24) & 15) << 7) | (b(21) << 11) | (((c >> 22) & 3) << 12) | (b(28) << 14) | (b(29) << 15) | (b(30) << 16))
def code_ob(c, wk):
    if (c >> 13) & 15: return (c >> 13) & 15
    if (c >> 2) & 1:
        v = 32 // (wk * code_wr(c)); return v if v > 1 else 1
    return 1
def code_mx(c): return ((c >> 58) & 1) | (((c >> 59) & 3) << 1) | (((c >> 61) & 3) << 3)
res = {}
cur = None
for line in open(RES):
    m = re.search(r'Function (\S+):', line)
    if m: cur = m.group(1); continue
    m = re.search(r'REG:(\d+) STACK:(\d+)', line)
    if m and cur: res[cur] = (int(m.group(1)), int(m.group(2)))
def mangle(MT, ST, WK, S, RT, D9, XJ, OB, CP, KUC, OPT, WR, MX):
    return "_ZN2rd4kernILi%dELi%dELi%dELi%dELi%dELi%dELi%dELi%dELi%dELi%dELi%dELi%dELi%dEEEvPKhPK13__nv_bfloat16PS3_PKjiiiijifj" % (MT, ST, WK, S, RT, D9, XJ, OB, CP, KUC, OPT, WR, MX)
STRIPS = {"qkv_gate": 144, "o": 512, "pooler": 256, "unpooler": 512, "unpooler_s": 64}
want = sys.argv[3:]
for key in sorted(cd):
    layer, m = key
    if want and f"{layer}:{m}" not in want: continue
    for c in cd[key]:
        if c[0] != 'rd': continue
        mt, stg, wk, cs, code = c[1:6]
        kucs = [e[4] for e in ents if e[:4] == (mt, stg, wk, cs) and e[5] == code]
        for kuc in kucs[:1]:
            opt = code_opt(code); wr = code_wr(code)
            name = mangle(mt, stg, wk, cs, 1, code & 1, code_xj(code), code_ob(code, wk), code_cp(code), kuc, opt, wr, code_mx(code))
            reg, stk = res.get(name, (None, None))
            thr = wk * wr * 32 + (64 if opt & 4194304 else 0) + (32 if opt & 8388608 else 0)
            strips = STRIPS["unpooler_s" if (layer == "unpooler" and m <= 8) else layer]
            grid = strips // wr * cs
            if code_mx(code) & 1: grid = 144
            cps = min(65536 // (reg * thr) if reg else 0, 2048 // thr, 32)
            wps = min(cps, -(-grid // 132)) * thr // 32
            print(f"{layer:9s} m={m:3d} {c}: kuc {kuc} thr {thr} reg {reg} stack {stk} grid {grid} -> CTAs/SM <= {cps}, warps/SM ~{wps}")
