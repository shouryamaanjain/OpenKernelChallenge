"""Summarize H200 lab (check) outputs saved by tools/pollruns.py: profiles/<sub>.<job>.log. Prints, per lab, the
lines that carry its verdict (d1ab paired ratios, xlab totals / per-seed sums, d1diag stamps, plab / useg tables).
usage: python tools/labsum.py sub_d1ab11 sub_xlab105 ...   (newest log of each; no args: every sub_*lab* log < 12 h old)"""
import glob, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("d1ab null", "d1ab E=", "d1ab ", "xlab total", "sum xlab", "xlab useg", "d1diag E=", "plab", "useg", "per-CTA",
        "wg0", "failed", "Error", "error")


def newest(stem):
    fs = sorted(glob.glob(os.path.join(ROOT, "profiles", stem + ".*.log")), key=os.path.getmtime)
    return fs[-1] if fs else None


stems = sys.argv[1:]
if not stems:
    now = time.time()
    seen = set()
    for f in sorted(glob.glob(os.path.join(ROOT, "profiles", "sub_*lab*.log")) + glob.glob(os.path.join(ROOT, "profiles", "sub_d1diag*.log")),
                    key=os.path.getmtime):
        if now - os.path.getmtime(f) < 12 * 3600:
            stems.append(os.path.basename(f).split(".")[0])
    stems = [s for s in stems if not (s in seen or seen.add(s))]
for st in stems:
    f = newest(st)
    print(f"===== {st}: {os.path.basename(f) if f else 'no log yet'}")
    if not f:
        continue
    for line in open(f, errors="replace"):
        line = line.rstrip()
        if any(k in line for k in KEYS) and "xlab step" not in line:
            print("  " + line[:400])
