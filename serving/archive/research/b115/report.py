#!/usr/bin/env python3
"""b115: markdown tables from analyze.py's JSON.   python3 research/b115/report.py out.json"""
import json
import sys

o = json.load(open(sys.argv[1]))
b = o["blocks"]["all"]["T1"]
s = o["seq"]["all"]["T1"]
ci = o["boot"]["T1"]["block_gain_ci95"]
print(f"DP walk vs greedy: {b['gain_pct']:+.1f}% accepted drafts per block (95% CI {ci[0]:+.1f}..{ci[1]:+.1f}), "
      f"paths differ on {b['differ_pct']:.1f}% of blocks; sequential tokens per step {s['greedy_tps']:.3f} -> {s['dp_tps']:.3f} "
      f"({s['gain_pct']:+.2f}%, 95% CI {o['boot']['T1']['seq_gain_ci95'][0]:+.2f}..{o['boot']['T1']['seq_gain_ci95'][1]:+.2f})")
print()
print(f"{o['positions']} block starts, {o['records']} stretches; worker walk == offline argmax walk on the dump: "
      f"{100 * o['walk_match_all_rows']:.3f}% of rows; fitted temperature: {o['T_fit']}")
print()
print("| group | policy | greedy acc/block | DP acc/block | gain | differ | win / loss / tie | seq tok/step greedy -> DP | seq gain |")
print("|---|---|---|---|---|---|---|---|---|")
for g, d in o["blocks"].items():
    for k in ["T1", "T0.5", "T2", "cal"]:
        x, q = d[k], o["seq"][g][k]
        print(f"| {g} | {k} | {x['greedy']:.4f} | {x['dp']:.4f} | {x['gain_pct']:+.2f}% | {x['differ_pct']:.1f}% | "
              f"{x['win']} / {x['loss']} / {x['tie']} | {q['greedy_tps']:.4f} -> {q['dp_tps']:.4f} | {q['gain_pct']:+.2f}% |")
    print(f"| {g} | oracle (top-16 lattice) | | {d['oracle']:.4f} | | | | {o['seq'][g]['oracle_tps']:.4f} | |")
print()
print("cal CI:", o["boot"]["cal"])
print()
print("| greedy first-slot prob | blocks | share | differ | greedy acc | DP acc | delta | share of total gain |")
print("|---|---|---|---|---|---|---|---|")
for r in o["by_p0"]:
    print(f"| {r['bin']} | {r['n']} | {r['share_pct']:.1f}% | {r['differ_pct']:.1f}% | {r['acc_g']:.3f} | {r['acc_dp']:.3f} | "
          f"{r['delta']:+.4f} | {r['contrib_pct_of_total_gain']:.0f}% |")
print()
print("| drafter-expected greedy acceptance E_g | blocks | share | differ | greedy acc | DP acc | delta | E_g | E_dp |")
print("|---|---|---|---|---|---|---|---|---|")
for r in o["by_Eg"]:
    print(f"| {r['bin']} | {r['n']} | {r['share_pct']:.1f}% | {r['differ_pct']:.1f}% | {r['acc_g']:.3f} | {r['acc_dp']:.3f} | "
          f"{r['delta']:+.4f} | {r['E_g']:.3f} | {r['E_dp']:.3f} |")
print()
print("model-expected vs realised (T=1):", o["expected_T1"])
print("first slot where DP leaves greedy (T=1):", o["first_diff_slot_T1"])
print()
print("| stretch | S | n | greedy acc | DP acc | cal acc | oracle | differ | tok/step G -> D |")
print("|---|---|---|---|---|---|---|---|---|")
for r in o["per_record"]:
    print(f"| {r['rec']} | {r['S']} | {r['n']} | {r['acc_g']:.3f} | {r['acc_dp']:.3f} | {r['acc_cal']:.3f} | {r['oracle']:.3f} | "
          f"{r['differ_pct']:.1f}% | {r['tps_g']:.3f} -> {r['tps_dp']:.3f} |")
