"""Table of all campaign results (results/*.json)."""
import glob, json, os
rows, tot_passes, tot_parts = [], 0, {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "*.json"))):
    d = json.load(open(f)); s = d["summary"]; c = d["cfg"]
    hist = {int(k): v for k, v in (s.get("parts_hist") or {}).items()}
    layers = c.get("layers_var") or [c.get("layers")]
    fault = c.get("fault")
    rows.append((s["name"], c["world"], ",".join(map(str, layers)), s["passes"], hist.get(1, 0), hist.get(2, 0), hist.get(3, 0),
                 s["hung"], s["n_errors"], len(s["exceptions"]), s.get("loans"), sum(x or 0 for x in s.get("syncs") or []),
                 (s.get("keep_order") or [0, 0])[1], s["elapsed"], bool(fault)))
    if not fault:
        tot_passes += s["passes"]
        for k, v in hist.items():
            tot_parts[k] = tot_parts.get(k, 0) + v
print("| config | ranks | layers | passes | 1-part | 2-part | 3-part | hang | wrong data / check errors | exceptions | loans planned | device syncs (all ranks) | keep_order holds | s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r[:-1]) + " |")
print(f"\nnon-fault passes: {tot_passes} (by parts: {tot_parts})")
