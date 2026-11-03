# Node-normalized comparison of H200 runs: per-shape SGLang/ours ratio (same node, so node speed cancels) for each run
# JSON, the geomean over loads, and per-load ratios. Last column: run 2+ vs run 1 per shape (%).
#   python3 scratch/runs32/ratios.py scratch/runs31/sub_v146_s.json scratch/runs31/exp26_s.json [...]
import json, sys, math
runs = []
for f in sys.argv[1:]:
    d = json.load(open(f)); r = d.get('result') or {}
    sh, loads = {}, {}
    for x in (r.get('records') or []):
        if x.get('event') != 'benchmark': continue
        c = x['case']; us, bl = x['median_ns'] / 1e3, x['baseline_ns'] / 1e3
        sh[(c['load'], c['layer'], c['m'])] = bl / us
        a = loads.setdefault(c['load'], [0.0, 0.0]); a[0] += us; a[1] += bl
    lr = {k: v[1] / v[0] for k, v in loads.items()}
    g = math.exp(sum(math.log(v) for v in lr.values()) / max(len(lr), 1))
    runs.append((f.split('/')[-1].replace('.json', ''), sh, lr, g))
keys = sorted(runs[0][1], key=lambda k: (k[0], k[1]))
print(f"{'load':10s} {'layer':9s} {'m':>4s} " + " ".join(f"{n[-10:]:>10s}" for n, *_ in runs) + "   delta%")
for k in keys:
    v = [rr[1].get(k) for rr in runs]
    dl = " ".join(f"{(x / v[0] - 1) * 100:+6.1f}" for x in v[1:] if x and v[0])
    print(f"{k[0]:10s} {k[1]:9s} {k[2]:4d} " + " ".join(f"{x:10.3f}" if x else f"{'-':>10s}" for x in v) + "   " + dl)
for L in sorted(runs[0][2]):
    print(f"LOAD {L:10s} " + " ".join(f"{rr[2].get(L, 0):10.4f}" for rr in runs))
print("GEOMEAN         " + " ".join(f"{rr[3]:10.4f}" for rr in runs))
