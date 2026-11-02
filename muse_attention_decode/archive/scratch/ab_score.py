# Estimated judge score per A/B column: official SGLang times (v484f) + weights, our time = A/B time + per-shape offset
# (judge - A/B in the same run: ab114 / v475). usage: ab_score.py LOG
import re, sys, math
SG = {("decode", 1, "sliding"): 20.91, ("decode", 1, "full"): 31.68, ("decode", 16, "sliding"): 26.67, ("decode", 16, "full"): 199.33,
      ("decode", 32, "sliding"): 31.25, ("decode", 32, "full"): 383.10, ("verify", 1, "sliding"): 22.51, ("verify", 1, "full"): 36.10,
      ("verify", 16, "sliding"): 29.14, ("verify", 16, "full"): 203.71, ("verify", 32, "sliding"): 34.00, ("verify", 32, "full"): 387.58}
# judge - A/B per shape, same run (ab114: v475 judge timing vs its own A/B column A): the judge keeps W_tiny (~1 us) + cold code
OFF = {("decode", 1, "sliding"): 1.22, ("decode", 1, "full"): 1.18, ("decode", 16, "sliding"): 1.37, ("decode", 16, "full"): 1.63,
       ("decode", 32, "sliding"): 1.13, ("decode", 32, "full"): 2.86, ("verify", 1, "sliding"): 0.93, ("verify", 1, "full"): 1.20,
       ("verify", 16, "sliding"): 1.33, ("verify", 16, "full"): 4.00, ("verify", 32, "sliding"): 1.03, ("verify", 32, "full"): 4.28}
W = {"sliding": 46, "full": 16}
rows = {}
names = None
for line in open(sys.argv[1], errors="ignore"):
    m = re.match(r"\s*(decode|verify)\s+(\d+)\s+(sliding|full)\s+(.*)", line)
    if not m:
        continue
    key = (m.group(1), int(m.group(2)), m.group(3))
    vals = re.findall(r"([A-Z]):(.+?):\s+([\d.]+)", m.group(4))
    if not vals:
        continue
    names = [f"{c}:{n}" for c, n, _ in vals]
    rows[key] = [float(v) for _, _, v in vals]
if not rows:
    print("no AB rows"); sys.exit(0)
ncol = len(names)
for c in range(ncol):
    logs = []
    for load in ("decode", "verify"):
        for B in (1, 16, 32):
            s, f = (load, B, "sliding"), (load, B, "full")
            if s not in rows or f not in rows:
                continue
            ours = W["sliding"] * (rows[s][c] + OFF[s]) + W["full"] * (rows[f][c] + OFF[f])
            sg = W["sliding"] * SG[s] + W["full"] * SG[f]
            logs.append(math.log(sg / ours))
    print(f"{names[c]:28s} est. score {math.exp(sum(logs) / len(logs)):.4f}  ({len(logs)} loads)" if logs else f"{names[c]:28s} (no complete loads)")
# reference column for the deltas: --ref=N (0-based), default the LAST column whose name repeats column A's code ("dup") if any
ref = 0
for a in sys.argv[2:]:
    if a.startswith("--ref="):
        ref = int(a.split("=", 1)[1])
print(f"per-shape delta vs column {ref} ({names[ref]}) (us):")
for key in sorted(rows):
    print(f"  {key[0]} {key[1]:2d} {key[2]:8s} " + " ".join(f"{rows[key][c] - rows[key][ref]:+7.2f}" for c in range(ncol)))
