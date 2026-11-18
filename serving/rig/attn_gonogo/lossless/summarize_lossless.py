# Tables from bench_lossless_final.json (timing), bench_attrib.json (cost attribution) and test_all.json (correctness).
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
ld = lambda n: json.load(open(os.path.join(H, n))) if os.path.exists(os.path.join(H, n)) else None
b = ld("bench_lossless_final.json")
if b:
    print("| B, layer | plan | baseline | lossless | lossless (131K table) | speedup | earlier Tier A | lossless cost |")
    print("|---|---|---|---|---|---|---|---|")
    for r in b:
        m = r["median_us"]
        old = m.get("tierA_old")
        print(f"| {r['batch']} {r['layer']} | {r['plan'][0]} K{r['plan'][1]} C{r['plan'][2]} | {m['baseline']:.2f} | "
              f"{m['lossless']:.2f} | {m['lossless_w131k']:.2f} | {m['baseline'] / m['lossless']:.2f}x | "
              f"{old:.2f}" + (f" (attn8 {m['tierA_old_a8']:.2f})" if "tierA_old_a8" in m else "")
              + f" | {100 * (m['lossless'] / old - 1):+.1f}% |")
a = ld("bench_attrib.json")
if a:
    print("\n| B, layer | lossless | no row-sum adds | no RoPE table reads | earlier Tier A |")
    print("|---|---|---|---|---|")
    for r in a:
        m = r["median_us"]
        print(f"| {r['batch']} {r['layer']} | {m['lossless']:.2f} | {m['v_norowsum']:.2f} | {m['v_notable']:.2f} | "
              f"{m['tierA_old']:.2f}" + (f" (attn8 {m['tierA_old_a8']:.2f})" if "tierA_old_a8" in m else "") + " |")
t = ld("test_all_final.json")
if t:
    print("\n| B, layer | plan | K/V diff bytes | finite (pad) | det | rel L2 lossless / stock / ref-e4m3q | max abs lossless / stock | short req rel lossless / stock |")
    print("|---|---|---|---|---|---|---|---|")
    for r in t:
        sh = r["err_short_tierA"]
        print(f"| {r['batch']} {r['layer']}{' short' if r['short_b1'] else ''} | {r['plan'][0]} K{r['plan'][1]} C{r['plan'][2]} | "
              f"{r['k_rows_diff_bytes']}/{r['v_rows_diff_bytes']} | {r['finite']} ({r['finite_pad']}) | {r['deterministic']} | "
              f"{r['err_tierA'][0]:.4f} / {r['err_stock'][0]:.4f} / {r['err_ref_e4m3q'][0]:.4f} | "
              f"{r['err_tierA'][1]:.3f} / {r['err_stock'][1]:.3f} | "
              + (f"{sh[0]:.4f} / {r['err_short_stock'][0]:.4f}" if sh else "-") + " |")
