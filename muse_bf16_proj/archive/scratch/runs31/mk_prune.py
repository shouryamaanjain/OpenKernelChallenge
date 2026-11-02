# Build <dst> = <src> minus the candidates of <prune.json> ({"layer|m": [[kind, ...], ...]}, from never_picked.py: never
# picked and never within 0.15 us of the pick in >= 3 H200 tuner runs); RD_XLIST entries that no remaining rd candidate
# uses are dropped too (smaller source, shorter compile).
#   python3 scratch/runs31/mk_prune.py <src.py> <dst.py> <module> <prune.json>
import re, sys, ast, json
SRC, DST, MOD, PRUNE = sys.argv[1:5]
src = open(SRC).read()
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
pr = json.load(open(PRUNE))
n = 0
for key, lst in pr.items():
    k = (key.split('|')[0], int(key.split('|')[1]))
    drop = {tuple(c) for c in lst}
    keep = [c for c in cd[k] if c not in drop]
    assert keep, ('would empty', k)
    n += len(cd[k]) - len(keep)
    cd[k] = keep
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
need = {(c[1], c[2], c[3], c[4], c[5]) for v in cd.values() for c in v if c[0] == 'rd' and len(c) > 5}
kept = [e for e in ents if (int(e[0]), int(e[1]), int(e[2]), int(e[3]), int(e[5])) in need]
src = src.replace(xl.group(0), '#define RD_XLIST ' + ' '.join(f'RDX({", ".join(e)})' for e in kept), 1)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; pruned cands', n, 'RDX', len(ents), '->', len(kept))
