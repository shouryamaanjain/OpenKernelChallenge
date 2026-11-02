# H200-only tuner statistics: per (layer, m) candidate, times seen / picked / median gap to the pick (us, tuner) over all
# scratch/runs31 + scratch/runs* H200 run logs ([occ] NVIDIA H200 line present). Prints droppable candidates of a build.
import re, glob, ast, collections, sys, json
files = sorted(set(glob.glob('scratch/runs31/*.txt') + glob.glob('scratch/runs3*/*.txt') + glob.glob('scratch/runs2*/*.txt')))
stats = collections.defaultdict(lambda: collections.defaultdict(list)); picks = collections.defaultdict(collections.Counter)
nruns = collections.Counter(); used = 0
for f in files:
    txt = open(f, errors='ignore').read()
    if '[occ] NVIDIA H200' not in txt: continue
    used += 1
    for line in txt.splitlines():
        if not line.startswith('[tune] '): continue
        m = re.match(r"\[tune\] (\w+) m=(\d+): (.*) -> (\(.*\))\s*$", line.strip())
        if not m: continue
        key = (m.group(1), int(m.group(2)))
        body = m.group(3).split(' | 2nd:')[0]
        try: pick = ast.literal_eval(m.group(4))
        except Exception: continue
        times = {}
        for c, t in re.findall(r"(\('[a-z0-9]+', [^|]*?\)) ([0-9.]+)(?: \||$)", body):
            try: times[ast.literal_eval(c)] = float(t)
            except Exception: pass
        if pick not in times: continue
        nruns[key] += 1; picks[key][pick] += 1
        for c, t in times.items(): stats[key][c].append(t - times[pick])
s = open(sys.argv[1]).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
drop = {}
print('H200 logs used', used)
for key in sorted(cd):
    rows = []
    for c in cd[key]:
        d = sorted(stats[key].get(c, []))
        rows.append((len(d), picks[key][c], (d[len(d) // 2] if d else None), (d[0] if d else None), c))
    never = [r for r in rows if r[0] >= 3 and r[1] == 0 and r[3] is not None and r[3] >= 0.15]
    keep_n = len(rows) - len(never)
    if keep_n < min(2, len(rows)):   # keep >= 2 per bucket: spare the closest never-picked one(s)
        never = sorted(never, key=lambda r: r[2])[min(2, len(rows)) - keep_n:]
    if never: drop[f"{key[0]}|{key[1]}"] = [list(r[4]) for r in never]
    print(key, 'runs', nruns[key], 'cands', len(cd[key]), 'never picked & never within 0.15:', len(never))
json.dump(drop, open(sys.argv[2], 'w'))
print('droppable', sum(len(v) for v in drop.values()))
