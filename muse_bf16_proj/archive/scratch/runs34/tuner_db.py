# Every H200 tuner line ever logged: per (layer, m) and candidate, how often measured and its median time relative to
# the run's pick (first pass, us difference). Usage: python3 scratch/runs34/tuner_db.py <layer> <m> [topN]
import json, re, glob, sys, collections, statistics as stt, os
layer, m = sys.argv[1], int(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 40
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs*/*.json') + glob.glob('scratch/runs34/profiles/*.json') + glob.glob('scratch/*/*.json')
seen = set(); rel = collections.defaultdict(list); n_runs = 0
pat = re.compile(r"\[tune\] " + re.escape(layer) + r" m=" + str(m) + r": (.*)")
for f in sorted(set(files)):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    r = d.get('result') or {}
    if not isinstance(r, dict): continue
    log = r.get('log_tail') or ''
    for line in log.splitlines():
        mm = pat.search(line)
        if not mm: continue
        body = mm.group(1).split(' | 2nd:')[0].split(' -> ')[0]
        items = re.findall(r"(\('[a-z0-9]+',.*?\)|\('[a-z0-9]+',\)) ([0-9.]+)", body)
        if not items: continue
        key = (f.split('/')[-1], line[:200])
        if key in seen: continue
        seen.add(key); n_runs += 1
        t0 = min(float(t) for _, t in items)
        for c, t in items: rel[c].append(float(t) - t0)
print(f"{layer} m={m}: {n_runs} tuner lines")
rows = sorted(((stt.median(v), len(v), c) for c, v in rel.items()), key=lambda x: (x[0], -x[1]))
for med, n, c in rows[:top]: print(f"  +{med:5.2f} us  n={n:3d}  {c}")
