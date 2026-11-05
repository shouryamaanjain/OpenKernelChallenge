# Keep, per shape, only the K best routes by judge evidence (mean SGLang / ours over runs where they were picked, >= NMIN
# picks) plus the incumbent; shapes with fewer than 2 judge-rated routes keep their CANDS unchanged.
#   python3 scratch/runs34/judge_topk.py <build.py> [K] ["[twin tuples always kept]"]
import json, re, glob, sys, collections, statistics as stt, os, ast
NMIN = 4
src = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
KEEP = set(ast.literal_eval(sys.argv[3])) if len(sys.argv) > 3 else set()   # candidates always kept (new twins)
rows = collections.defaultdict(list)
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs29/*.json') + glob.glob('scratch/runs31/*.json') + glob.glob('scratch/runs34/profiles/*.json')
seen = set()
for f in sorted(files):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    r = d.get('result', d) if isinstance(d, dict) else {}
    if not isinstance(r, dict): continue
    bs = r.get('benchmarks') or [x for x in r.get('records', []) if isinstance(x, dict) and x.get('event') == 'benchmark']
    if not bs: continue
    log = r.get('log_tail') or ''
    lf = f.replace('.json', '.log')
    if not log and os.path.exists(lf): log = open(lf, errors='ignore').read()
    picks = dict(re.findall(r'\[tune\] (\w+ m=\d+):.*-> (\(.*\))', log))
    key = tuple(round(b['median_ns']) for b in bs)
    if key in seen: continue
    seen.add(key)
    for b in bs:
        c = b['case']; p = picks.get(f"{c['layer']} m={c['m']}")
        if p:
            try: rows[((c['layer'], c['m']), ast.literal_eval(p))].append(b['baseline_ns'] / b['median_ns'])
            except Exception: pass
s = open(src).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
tot = 0
for key, cands in sorted(cd.items()):
    rated = sorted(((stt.mean(rows[(key, c)]), c) for c in cands if len(rows.get((key, c), [])) >= NMIN), reverse=True)
    if len(rated) < 2: continue
    keep = [c for _, c in rated[:K]]
    if inc.get(key) in cands and inc.get(key) not in keep: keep.append(inc[key])
    keep += [c for c in cands if c in KEEP and c not in keep]
    keep = [c for c in cands if c in keep]   # original order
    tot += len(cands) - len(keep)
    if len(keep) != len(cands): print(key, len(cands), '->', len(keep))
    cd[key] = keep
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
j0 = s.index("\nTUNE_MARGIN = "); j1 = s.index("\n", j0 + 1)
s = s[:j0] + s[j0:j1] + f"; judge top-{K} routes per shape (scratch/runs34/judge_topk.py, -{tot} cands)" + s[j1:]
open(src, 'w').write(s)
print('dropped', tot, 'total cands now', sum(len(v) for v in cd.values()))
