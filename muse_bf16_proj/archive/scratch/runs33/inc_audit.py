# Incumbent audit: per bucket, the judge-evidence mean ratio (SGLang / ours, same run) of the incumbent route vs the
# best route with >= MIN samples (scratch/route_judge2.py data), and the implied us at the bucket's judge time.
import json, re, glob, os, collections, statistics as stt, ast, sys
MIN = int(os.environ.get('MIN', '5'))
rows = collections.defaultdict(list); tus = collections.defaultdict(list)
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs29/*.json') + glob.glob('scratch/runs31/*.json')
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
            rows[(k, p)].append(b['baseline_ns'] / b['median_ns'])
            tus[k].append(b['median_ns'] / 1e3)
inc = eval(open('scratch/runs32/incumbents.py').read().split('=', 1)[1])
VAL = {1: 0.50, 8: 0.48, 16: 0.36, 32: 0.33, 128: 0.26, 256: 0.20}
tot = 0.0
for k in sorted(inc, key=lambda x: (x[1], x[0])):
    ip = repr(inc[k])
    cand = [(stt.mean(v), len(v), p) for (kk, p), v in rows.items() if kk == k and len(v) >= MIN]
    if not cand: continue
    best = max(cand)
    iv = [c for c in cand if c[2] == ip]
    t = stt.median(tus[k])
    if not iv:
        print(f"{k}: incumbent {ip[:60]} has < {MIN} samples; best {best[2][:60]} {best[0]:.3f} x{best[1]}")
        continue
    gap = best[0] / iv[0][0] - 1
    us = t * gap
    tot += us * VAL[k[1]] if best[2] != ip else 0
    flag = "  <-- judge prefers another route" if best[2] != ip and gap > 0.01 else ""
    print(f"{k}: inc {iv[0][0]:.3f} x{iv[0][1]} | best {best[0]:.3f} x{best[1]} {best[2][:58] if best[2] != ip else '(= incumbent)'} | {gap * 100:+.1f}% ~{us:.2f} us{flag}")
print(f"implied geomean gain if every bucket ran its judge-best route: {tot:.2f}%")
