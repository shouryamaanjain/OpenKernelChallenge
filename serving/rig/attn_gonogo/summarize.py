# Table from raw/bench_main.json (+ raw/err_all.json, raw/fa3_*.json if present). python3 summarize.py
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
raw = lambda n: json.load(open(os.path.join(HERE, "raw", n))) if os.path.exists(os.path.join(HERE, "raw", n)) else None
bench = raw("bench_main.json") + (raw("bench_slide2.json") or [])   # sliding rows: re-run with the K=1 plans override
T = {(r["layout"], r["batch"], r["layer"]): r for r in bench}
plans = {}
for r in bench:
    for k, v in (r.get("tierA_plan") or {}).items():
        plans[(r["batch"], r["layer"])] = v
print("| B, layer | (a) baseline | (a) final | (a) tierA | (b) baseline | (b) final | (b) tierA | tierA vs baseline (b) | tierA plan (K, C, kernel) |")
print("|---|---|---|---|---|---|---|---|---|")
for b in (1, 2, 4, 8, 16, 32):
    for layer in ("sliding", "full"):
        cells = []
        for lay in ("a", "b"):
            r = T.get((lay, b, layer))
            if r is None:
                cells += ["-"] * 3
                continue
            m = r["median_us"]
            ta = f"{m['tierA']:.2f}" + (f" / {m['tierA_a8']:.2f}" if "tierA_a8" in m else "")
            cells += [f"{m['baseline']:.2f}", f"{m['final']:.2f}", ta]
        rb = T.get(("b", b, layer))
        sp = ""
        if rb:
            m = rb["median_us"]
            sp = f"{m['baseline'] / m['tierA']:.2f}x" + (f" / {m['baseline'] / m['tierA_a8']:.2f}x" if "tierA_a8" in m else "")
        pl = plans.get((b, layer))
        pl = f"K{pl[0]} C{pl[1]} {pl[3]}" if pl else ""
        if b == 1 and layer == "sliding":
            pl = "lean8s<67> / " + pl
        print(f"| {b} {layer} | " + " | ".join(cells) + f" | {sp} | {pl} |")

err = None  # see raw/err_all.log, raw/err_slide2.log
if err:
    print("\nerrors (rel L2 vs FP32 ref with bf16 queries; max abs) layout a/b:")
    for r in err:
        print(f"{r['layout']} B{r['batch']:<2d} {r['layer']:7s} {r['impl']:9s} {'ok' if r['ok'] else 'FAIL'} rel {r['rel_l2']:.4f} "
              f"max {r['max_abs']:.4f} | ref-e4m3q rel {r['ref_e4m3_rel_l2']:.4f} max {r['ref_e4m3_max_abs']:.4f}")
for tag in ("fa3_kerneltrack_image", "fa3_serving_image"):
    f = raw(f"{tag}.json")
    if f:
        print(f"\n{tag}: " + "  ".join(f"{r['layout']}B{r['batch']}{r['layer'][0]} {r['fa3_us']:.1f}" for r in f))
