# Judge-evidence prune: candidates picked >= NMIN times whose mean judge ratio (SGLang / ours, same node) is >= DROP below
# the shape's best route (that route picked >= NBEST times); never the incumbent, never a shape's last candidates of a
# family needed as fallback (ol, cublas, lt kept). Prints the list; with dst args rewrites CANDS of each build.
#   python3 scratch/runs34/judge_prune.py [src.py ...]   (rewrites in place)
import json, re, glob, sys, collections, statistics as stt, os, ast
NMIN, NBEST, DROP = 10, 8, 0.015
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
        c = b['case']; k = f"{c['layer']} m={c['m']}"
        p = picks.get(k)
        if p: rows[(k, p)].append(b['baseline_ns'] / b['median_ns'])
byshape = collections.defaultdict(list)
for (k, p), v in rows.items(): byshape[k].append((stt.mean(v), len(v), p))
bad = {}
for k, l in byshape.items():
    good = [x for x in l if x[1] >= NBEST]
    if not good: continue
    best = max(good)
    for mean, n, p in l:
        if n >= NMIN and mean <= best[0] * (1 - DROP):
            try: c = ast.literal_eval(p)
            except Exception: continue
            if c[0] in ('ol', 'cublas', 'lt'): continue
            layer, m = k.split(' m='); bad.setdefault((layer, int(m)), []).append((c, round(mean / best[0] - 1, 4), n))
for k in sorted(bad): print(k, bad[k])
for src in sys.argv[1:]:
    s = open(src).read()
    k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
    cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
    inc_txt = s[s.index("\nINCUMBENT = "):]
    inc = ast.literal_eval(inc_txt[len("\nINCUMBENT = "):inc_txt.index("\n", 1)])
    nd = 0
    for key, lst in bad.items():
        if key not in cd: continue
        drop = {c for c, _, _ in lst} - {inc.get(key)}
        keep = [c for c in cd[key] if c not in drop]
        if len(keep) >= 2 or (keep and len(cd[key]) == len(keep)):
            nd += len(cd[key]) - len(keep); cd[key] = keep
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
    i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
    s = s[:i] + s[i:j] + f"; judge-evidence prune ({nd} cands, scratch/runs34/judge_prune.py)" + s[j:]
    open(src, 'w').write(s)
    print(src, 'dropped', nd)
