# per-load / per-shape breakdown of a judge run: ours (median_ns) vs SGLang (baseline_ns) vs speed of light
import json, math, sys
d = json.load(open(sys.argv[1]))
r = d.get('result', d)
recs = [x for x in r['records'] if 'baseline_ns' in x]
loads = {}
for x in recs:
    c = x['case']; loads.setdefault(c['load'], []).append(x)
tot = 0.0; geo = 0.0
for ld, xs in loads.items():
    sb = sum(x['baseline_ns'] for x in xs); so = sum(x['baseline_ns'] / x['speedup'] for x in xs)
    sl = sum(x['speed_of_light_ns'] for x in xs)
    geo += math.log(sb / so)
    print(f"{ld:10s} sglang {sb/1e3:7.2f} ours {so/1e3:7.2f} sol {sl/1e3:6.2f}  speedup {sb/so:.4f}  ours/sol {so/sl:.3f}")
    for x in xs:
        c = x['case']; o = x['baseline_ns'] / x['speedup']
        print(f"    {c['layer']:9s} m={c['m']:3d} sglang {x['baseline_ns']/1e3:6.2f} ours {o/1e3:6.2f} (med {x['median_ns']/1e3:6.2f}) sol {x['speed_of_light_ns']/1e3:5.2f} x{x['speedup']:.3f}  share {o/so*100:4.1f}%")
print('geomean', math.exp(geo / len(loads)))
