# Judge-evidence "true level" of a build's INCUMBENT config: per shape, the mean judge ratio (SGLang / ours, same run) of
# runs where the incumbent route was the tuner pick -> us at the shape's median SGLang time -> per-load ratio -> geomean.
#   python3 scratch/runs34/build_level.py <build.py> [<build2.py> ...]
import json, re, glob, sys, collections, statistics as stt, ast, math
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs*/*.json') + glob.glob('scratch/runs34/profiles/*.json')
seen = set(); ev = collections.defaultdict(list); base = collections.defaultdict(list)
for f in sorted(set(files)):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    r = d.get('result', d) if isinstance(d, dict) else {}
    if not isinstance(r, dict): continue
    bs = r.get('benchmarks') or [x for x in r.get('records', []) if isinstance(x, dict) and x.get('event') == 'benchmark']
    if not bs: continue
    log = r.get('log_tail') or ''
    picks = dict(re.findall(r'\[tune\] (\w+ m=\d+):.*-> (\(.*\))', log))
    key = tuple(round(b['median_ns']) for b in bs)
    if key in seen: continue
    seen.add(key)
    for b in bs:
        c = b['case']; k = (c['layer'], c['m'])
        base[k].append(b['baseline_ns'] / 1e3)
        p = picks.get(f"{c['layer']} m={c['m']}")
        if p: ev[(k, p)].append(b['baseline_ns'] / b['median_ns'])
LOADS = {1: 1, 8: 8, 16: 16, 32: 32, 128: 128, 256: 256}
for fn in sys.argv[1:]:
    s = open(fn).read()
    i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
    inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
    loads = collections.defaultdict(lambda: [0.0, 0.0]); miss = []
    for (k, sg) in base.items():
        layer, m = k
        sgm = stt.median(sg)
        p = inc.get(k)
        v = ev.get((k, repr(p))) if p is not None else None
        if not v:
            allr = [x for (kk, pp), xs in ev.items() if kk == k for x in xs]
            v = [stt.median(allr)] if allr else [1.0]; miss.append((k, len(allr)))
        ours = sgm / stt.mean(v)
        loads[m][0] += sgm; loads[m][1] += ours
    lr = {m: a / b for m, (a, b) in loads.items()}
    g = math.exp(sum(math.log(x) for x in lr.values()) / len(lr))
    print(f"{fn}: level {g:.4f} | " + " ".join(f"m{m}:{lr[m]:.3f}" for m in sorted(lr)) + f" | shapes without incumbent evidence: {miss}")
