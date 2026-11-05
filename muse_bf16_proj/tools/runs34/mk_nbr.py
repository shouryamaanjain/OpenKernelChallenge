# exp_nbr = <src> + untried single-bit neighbors of the small-m rd incumbents (H200 tuner sweep, CHECK only).
#   python3 scratch/runs34/mk_nbr.py <src.py> <dst.py> <module> [max per shape]
import ast, re, sys, json, glob, collections
SRC, DST, MOD = sys.argv[1:4]
MAXN = int(sys.argv[4]) if len(sys.argv) > 4 else 4
s = open(SRC).read()
i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
xl = re.search(r"#define RD_XLIST([^\n]*)", s).group(1)
rdx = [tuple(int(v) for v in e.split(',')) for e in re.findall(r"RDX\(([^)]*)\)", xl)]
# H200 tuner counts
files = glob.glob('../../profiles/*.json') + glob.glob('../runs*/*.json') + glob.glob('profiles/*.json') + glob.glob('../*/*.json')
seen = set(); cnt = collections.Counter()
for f in sorted(set(files)):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    r = d.get('result') or {}
    if not isinstance(r, dict): continue
    for line in (r.get('log_tail') or '').splitlines():
        mm = re.search(r"\[tune\] (\w+) m=(\d+): (.*)", line)
        if not mm: continue
        key = (f.split('/')[-1], line[:160])
        if key in seen: continue
        seen.add(key)
        for c, _ in re.findall(r"(\('[a-z0-9]+',.*?\)) ([0-9.]+)", mm.group(3).split(' | 2nd:')[0].split(' -> ')[0]):
            cnt[(mm.group(1), int(mm.group(2)), c)] += 1
def code_opt(c):
    return (((c >> 57) & 1) << 26) | (((c >> 56) & 1) << 27) | (((c >> 55) & 1) << 28) | (((c >> 53) & 1) << 30) | (((c >> 52) & 1) << 25) | (((c >> 43) & 1) << 29) | (((c >> 38) & 1) << 24) | (((c >> 37) & 1) << 23) | (((c >> 36) & 1) << 22) | (((c >> 35) & 1) << 21) | (((c >> 34) & 1) << 20) | (((c >> 33) & 1) << 19) | (((c >> 32) & 1) << 18) | (((c >> 31) & 1) << 17) | ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6) | (((c >> 24) & 15) << 7) | (((c >> 21) & 1) << 11) | (((c >> 22) & 3) << 12) | (((c >> 28) & 1) << 14) | (((c >> 29) & 1) << 15) | (((c >> 30) & 1) << 16)
def code_xj(c): return ((((c >> 17) & 1) and 3) or (((c >> 10) & 1) and 2) or 1) if ((c >> 1) & 1) else 0
def code_cp(c): return (c >> 3) & 3
# priority order of features; (bit, name, validity(ST, KUC, CP, XJ))
FEAT = [(57, 'PEEL', lambda ST, K, CP, XJ: K > 0 and CP == 0 and K >= ST),
        (60, 'UNF', lambda ST, K, CP, XJ: K > 0),
        (59, 'UN4', lambda ST, K, CP, XJ: K > 0 and (K // ST) % 4 == 0),
        (25, 'TL2', lambda ST, K, CP, XJ: ST == 1 and CP == 0 and K >= 3 and XJ in (0, 2)),
        (52, 'UN2', lambda ST, K, CP, XJ: K > 0 and (K // ST) % 2 == 0),
        (61, 'ACC2', lambda ST, K, CP, XJ: True),
        (44, 'TPL1', lambda ST, K, CP, XJ: K >= 5 and CP == 0)]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
new_rdx = []
for (layer, m), ch in sorted(inc.items()):
    if ch[0] != 'rd' or m > 16: continue
    code = ch[5]
    ent = [e for e in rdx if e[5] == code and e[0] == ch[1] and e[1] == ch[2] and e[2] == ch[3] and e[3] == ch[4]]
    if not ent: print('no RDX for', layer, m, ch); continue
    mt, st_, wk, cs, kuc, _ = ent[0]
    added = []
    for b, nm, ok in FEAT:
        if len(added) >= MAXN: break
        if (code >> b) & 1: continue                      # only switch features ON (OFF variants were the older picks)
        if not ok(st_, kuc, code_cp(code), code_xj(code)): continue
        c2 = code | (1 << b)
        cand = ch[:5] + (c2,)
        if cnt[(layer, m, repr(cand))] >= 1: continue
        added.append((nm, cand)); new_rdx.append((mt, st_, wk, cs, kuc, c2))
        if cand not in cd[(layer, m)]: cd[(layer, m)] = list(cd[(layer, m)]) + [cand]
    print(f"{layer} m={m} RDX({mt},{st_},{wk},{cs},{kuc}) +", [a for a, _ in added])
new_rdx = sorted(set(new_rdx) - set(rdx))
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
line_start = s.index("#define RD_XLIST"); line_end = s.index("\n", line_start)
s = s[:line_end] + "".join(f" RDX({a}, {b}, {c}, {d}, {e}, {f})" for a, b, c, d, e, f in new_rdx) + s[line_end:]
compile(s, DST, "exec")
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
j0 = s.index("\nTUNE_MARGIN = "); j1 = s.index("\n", j0 + 1)
s = s[:j1] + f"; exp_nbr: + {len(new_rdx)} untried single-bit rd neighbors of the small-m incumbents (mk_nbr.py)" + s[j1:]
open(DST, 'w').write(s)
print(DST, len(s.encode()), 'new RDX', len(new_rdx))
