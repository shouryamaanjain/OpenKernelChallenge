"""Keep / drop verdicts from H200 lab logs (profiles/<sub>.<job>.log, newest per lab).
xlab labs: each variant's 'xlab total' change is compared with the 'nul' control (keep if <= nul - 0.2%, drop if
>= nul + 0.2%, else neutral); labs without a nul use base. d1ab labs: 'median paired ratio prod/<v>' compared with the
null's (keep if >= null + 0.005, drop if <= null - 0.005).
usage: python tools/labverdict.py sub_xlab105 sub_d1ab11 ..."""
import glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def newest(stem):
    fs = sorted(glob.glob(os.path.join(ROOT, "profiles", stem + ".*.log")), key=os.path.getmtime)
    return fs[-1] if fs else None


for st in sys.argv[1:]:
    f = newest(st)
    if not f:
        print(f"{st}: no log yet")
        continue
    txt = open(f, errors="replace").read()
    m = re.findall(r"xlab total: (.*)", txt)
    if m:
        parts = dict((t, float(p)) for t, p in re.findall(r"(\w+)\s+[\d.]+ \(([+-][\d.]+)%\)", m[-1]))
        ref = parts.get("nul", 0.0)
        out = []
        for t, v in parts.items():
            if t in ("base", "nul"):
                continue
            d = v - ref
            verdict = "KEEP" if d <= -0.2 else "DROP" if d >= 0.2 else "neutral"
            out.append(f"{t} {d:+.2f}% {verdict}")
        print(f"{st}: (vs {'nul' if 'nul' in parts else 'base'} {ref:+.2f}%) " + " | ".join(out))
        # per batch size: summed seed times of each variant vs the reference variant (nul if present, else base)
        per = {}
        for bs, rest in re.findall(r"sum xlab bs=\s*(\d+) \S+ .*?: (.*)", txt):
            for t, v in re.findall(r"(\w+)\s+([\d.]+)", rest):
                per.setdefault(int(bs), {}).setdefault(t, 0.0)
                per[int(bs)][t] += float(v)
        rk = "nul" if "nul" in parts else "base"
        for bs in sorted(per):
            r0 = per[bs].get(rk)
            if r0:
                print(f"    bs{bs}: " + " | ".join(f"{t} {100 * (v / r0 - 1):+.2f}%" for t, v in per[bs].items() if t not in ("base", rk)))
        continue
    r = dict((t, float(v)) for t, v in re.findall(r"d1ab (\w+): median paired ratio prod/\w+ over all reps ([\d.]+)", txt))
    if r:
        ref = r.get("null", 1.0)
        out = []
        for t, v in r.items():
            if t == "null":
                continue
            d = v - ref
            verdict = "KEEP" if d >= 0.005 else "DROP" if d <= -0.005 else "neutral"
            out.append(f"{t} {v:.4f} ({d:+.4f}) {verdict}")
        print(f"{st}: (null {ref:.4f}) " + " | ".join(out))
        continue
    print(f"{st}: no verdict lines (see tools/labsum.py)")
