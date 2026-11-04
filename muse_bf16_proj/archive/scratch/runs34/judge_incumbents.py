# Judge-best incumbents: per shape, the route with the best mean judge ratio (SGLang / ours, same node) among routes
# picked >= NMIN times AND present in the build's CANDS; compares with the build's INCUMBENT; with --write rewrites
# INCUMBENT (and TUNE_MARGIN if given).   python3 scratch/runs34/judge_incumbents.py <build.py> [--write [margin]]
import json, re, glob, sys, collections, statistics as stt, os, ast
NMIN = 4
src = sys.argv[1]
write = '--write' in sys.argv
margin = None
if write and sys.argv.index('--write') + 1 < len(sys.argv): margin = float(sys.argv[sys.argv.index('--write') + 1])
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
        c = b['case']; k = (c['layer'], c['m'])
        p = picks.get(f"{c['layer']} m={c['m']}")
        if p:
            try: rows[(k, ast.literal_eval(p))].append(b['baseline_ns'] / b['median_ns'])
            except Exception: pass
s = open(src).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
BUCK = {1: 1, 8: 8, 16: 16, 32: 32, 128: 128, 256: 256}
new = dict(inc)
for (layer, b), cands in sorted(cd.items()):
    m = b   # the scored m of each bucket equals the bucket
    best = None
    for c in cands:
        v = rows.get(((layer, m), c), [])
        if len(v) >= NMIN:
            sc = stt.mean(v)
            if best is None or sc > best[0]: best = (sc, len(v), c)
    cur = inc.get((layer, b))
    cur_v = rows.get(((layer, m), cur), []) if cur else []
    cur_s = f"{stt.mean(cur_v):.3f} x{len(cur_v)}" if cur_v else "n/a"
    if best and best[2] != cur:
        gain = (best[0] / stt.mean(cur_v) - 1) * 100 if cur_v else float('nan')
        print(f"{layer:9s} m={b:<4d} incumbent {str(cur)[:50]:50s} {cur_s:12s} -> judge-best {str(best[2])[:50]:50s} {best[0]:.3f} x{best[1]} ({gain:+.1f}%)")
        if write and (not cur_v or gain >= 0.5): new[(layer, b)] = best[2]
if write:
    s = s[:i0] + "\nINCUMBENT = " + repr(new) + s[i1:]
    if margin is not None:
        j0 = s.index("\nTUNE_MARGIN = "); j1 = s.index("\n", j0 + 1)
        s = s[:j0] + f"\nTUNE_MARGIN = {margin}   # judge-best incumbents (scratch/runs34/judge_incumbents.py), kept unless beaten by {margin} us in prepare" + s[j1:]
    open(src, 'w').write(s)
    print("written", src, "changed", sum(1 for k in new if new[k] != inc.get(k)))
