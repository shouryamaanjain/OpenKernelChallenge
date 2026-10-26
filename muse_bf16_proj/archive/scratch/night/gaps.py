# per-shape judge time vs a realistic floor (12-bit bytes at 4.37 TB/s + 0.34 us stream intercept + 0.6 us tail +
# 1.3 us judge offset; router: 12-bit hi + lo) and the value of the gap (ln-speedup share of its load).
# usage: gaps.py <okc status json>
import json, math, sys
d = json.load(open(sys.argv[1]))
res = d.get('result') or d
bench = res.get('benchmarks') or [r for r in (res.get('records') or []) if r.get('event') == 'benchmark']
W = {"qkv_gate": 2304 * 8192, "o": 8192 * 1024, "pooler": 4096 * 8192, "unpooler": 8192 * 4096, "router": 2 * 256 * 8192}
loads = {}
rows = []
for r in bench:
    c = r['case']; m, layer = c['m'], c['layer']
    n = W[layer] if not (layer == "unpooler" and m <= 8) else 1024 * 4096
    floor = 0.34 + n * 1.5 / 4.37e6 + 0.6 + 1.3
    ours = r['median_ns'] / 1e3
    loads.setdefault(c['load'], 0.0)
    loads[c['load']] += ours
    rows.append((c['load'], layer, m, ours, floor))
tot = sum(o - f for _, _, m, o, f in rows if m <= 32)
for load, layer, m, o, f in rows:
    gain = math.log(loads[load] / (loads[load] - max(o - f, 0))) if m <= 32 else 0.0
    print(f"{load:10s} {layer:9s} m={m:<4d} ours {o:6.2f}  floor {f:6.2f}  gap {o - f:+5.2f}  ln-gain if closed {gain:.3f}")
print(f"small-m total gap {tot:.1f} us")
