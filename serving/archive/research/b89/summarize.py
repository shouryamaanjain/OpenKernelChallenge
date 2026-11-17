"""Tables from overlap_decode_bench.py JSON files: python3 summarize.py r1_default.json [...]"""
import json
import sys


def main():
    for path in sys.argv[1:]:
        d = json.load(open(path))
        a = d["args"]
        print(f"\n### {path.rsplit('/', 1)[-1]}: prefill grid {a['pre_ctas'] or d['sms']}, carveout {a['pre_carveout']}, "
              f"decode grid {a['dec_ctas'] or d['sms']}, decode prio {a['dec_prio']}\n")
        print("| m (req) | cadence | decode solo full / split ms | decode conc median / p90 ms | x full solo | "
              "prefill solo full ms/layer | prefill conc ms/layer | x full solo | prefill % + steps/s (decode %) | "
              "combined | serial ms (sum of solos) | concurrent ms | speedup vs serial |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m, res in d["decode"].items():
            s = res["solo"]
            for per, r in res["runs"].items():
                cad = "back to back" if per == "0" else f"every {per} ms"
                print(f"| {m} ({int(m) // 8}) | {cad} | {s['t_dec_full']:.2f} / {s['t_dec_split']:.2f} | "
                      f"{r['decode_conc_median']:.2f} / {r['decode_conc_p90']:.2f} | x{r['decode_x_full']:.2f} | "
                      f"{s['t_pre_full']:.3f} | {r['prefill_conc_span']:.3f} | x{r['prefill_x_full']:.3f} | "
                      f"{r['prefill_frac'] * 100:.1f}% + {r['decode_rate']:.1f}/s ({r['decode_frac'] * 100:.1f}%) | "
                      f"**{r['combined']:.3f}** | {r.get('serial_ms', float('nan')):.0f} ({r.get('serial_pred_ms', float('nan')):.0f}) | "
                      f"{r['window_ms']:.0f} | **x{r.get('speedup_vs_serial', float('nan')):.3f}** |")


if __name__ == "__main__":
    main()
