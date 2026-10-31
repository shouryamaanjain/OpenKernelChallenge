# keeplist.py <built_sub.py>: per (layer, bucket), the judge-validated routes (scratch/route_judge2.py data) present in
# the build's CANDS: keep routes within MARGIN of the best route that has >= 3 judge samples (routes with fewer samples
# only if they beat it), at most MAXK, plus robust fallbacks (FALLBACK kinds) when the kept routes might not run.
import ast, sys, re, json, glob, os, collections, statistics as stt
MARGIN, MAXK = 0.015, 3
FALLBACK = {"router": ("rqf", "rrt", "rtc2", "rt14", "rtz", "rtw"), "default": ("rd", "wq", "lt", "og", "ol", "r8", "wqx", "dg")}
s = open(sys.argv[1]).read()
k = s.index("\nCANDS = {"); e = s.index("\n}\n", k)
cands = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
rows = collections.defaultdict(list)
seen = set()
for f in sorted(glob.glob('profiles/*.json') + glob.glob('scratch/runs29/*.json') + glob.glob('scratch/runs31/*.json')):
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
            try: rows[(c['layer'], c['m'], ast.literal_eval(p))].append(b['baseline_ns'] / b['median_ns'])
            except Exception: pass
keep = {}
for (layer, b), lst in sorted(cands.items()):
    ev = [(stt.mean(rows[(layer, b, tuple(ch))]), len(rows[(layer, b, tuple(ch))]), tuple(ch)) for ch in lst if rows.get((layer, b, tuple(ch)))]
    solid = [x for x in ev if x[1] >= 3]
    ref = max(solid)[0] if solid else (max(ev)[0] if ev else None)
    kept = []
    if ref is not None:
        for m_, n_, ch in sorted(ev, reverse=True):
            if (n_ >= 3 and m_ >= ref * (1 - MARGIN)) or (n_ < 3 and m_ >= ref):
                kept.append(ch)
        kept = kept[:MAXK]
    fb = FALLBACK["router"] if layer == "router" else FALLBACK["default"]
    # robust fallback: the best-evidence candidate of a fallback kind, else the first fallback-kind candidate in the list
    if not any(ch[0] in fb and not (layer == "router" and ch[0] in ("rqz1", "rqzc")) for ch in kept):
        fbc = [x for x in sorted(ev, reverse=True) if x[2][0] in fb] or [(0, 0, tuple(ch)) for ch in lst if ch[0] in fb]
        if fbc: kept.append(fbc[0][2])
    if not kept: kept = [tuple(lst[0])]
    keep[(layer, b)] = kept
    ev_s = {ch: (m_, n_) for m_, n_, ch in ev}
    print(f"{layer:9s} m={b:<4d} keep {len(kept)}/{len(lst)}: " + " | ".join(f"{ch} {ev_s[ch][0]:.3f}x{ev_s[ch][1]}" if ch in ev_s else f"{ch} (fallback)" for ch in kept))
open('scratch/runs31/keep_v110.py', 'w').write("ONLY = " + repr(keep) + "\n")
