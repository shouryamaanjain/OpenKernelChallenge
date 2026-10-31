"""Per-variant W unit trace items for a make_mtrace_z.py probe: item = time & ~127 | kind | (nv / 8 - 1) << 3 (MOE_ITN),
analyzer keys = kind + 8 * nv code, names w16 / W16 / w24 / ... usage: python dev/patch_mt_itn.py probe.py"""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old); assert n == cnt, (old[:80], n); s = s.replace(old, new)
rep("      TRACEV(10 + item, (gtime() & ~31ull) | (unsigned)d.kind | (unsigned)(d.kind >= 3 ? ((d.nv / 16 - 1) & 3) << 3 : 0));",
    "      TRACEV(10 + item, (gtime() & ~127ull) | (unsigned)d.kind | (unsigned)(d.kind >= 3 ? ((d.nv / 8 - 1) & 15) << 3 : 0));")
rep('        f = f + ["-DMOE_TRACE", "-DMOE_IT"]', '        f = f + ["-DMOE_TRACE", "-DMOE_IT", "-DMOE_ITN"]')
rep('    names = {1: "a", 2: "A", 3: "w", 4: "W"}',
    '    names = {1: "a", 2: "A", 3: "w", 4: "W"}\n    for _nc in range(16):\n        names[3 + 8 * _nc] = f"w{8 * (_nc + 1)}"; names[4 + 8 * _nc] = f"W{8 * (_nc + 1)}"')
rep("                its = sorted(((row[10 + i] & ~7), row[10 + i] & 7) for i in range(100) if row[10 + i] and (row[10 + i] & ~7) >= row[0] - 2000)",
    "                its = sorted(((row[10 + i] & ~127), (row[10 + i] & 7) + (8 * ((row[10 + i] >> 3) & 15) if (row[10 + i] & 7) >= 3 else 0)) for i in range(100) if row[10 + i] and (row[10 + i] & ~127) >= row[0] - 2000)")
open(p, "w").write(s)
print("patched", p, len(s))
