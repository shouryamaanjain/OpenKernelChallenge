"""Per-shape summary of a judge run's status JSON (profiles/<tag>_status.json): median time, speedup per load.
usage: python tools/runsum.py profiles/v116c_status.json [...]"""
import ast, json, re, sys
for path in sys.argv[1:]:
    d = json.load(open(path))
    raw = d.get('result') or ''
    if isinstance(raw, str):
        raw = re.sub(r'(?<![\w.])-?inf(?![\w.])', '0', raw)
        raw = re.sub(r'(?<![\w.])nan(?![\w.])', '0', raw)
        r = ast.literal_eval(raw)
    else:
        r = raw
    print(f"{path}: speedup {r.get('speedup')}, ci {r.get('speedup_ci')}, node {r.get('machine', {}).get('node')}")
    for x in r.get('records', []):
        if x.get('event') == 'benchmark':
            c = x['case']
            print(f"  {c.get('load', ''):>10s} bs {c['bs']:3d}: ours {x['median_ns'] / 1e3:7.2f} us  sglang {x['baseline_ns'] / 1e3:7.2f} us"
                  f"  speedup {x['speedup']:.3f}")
