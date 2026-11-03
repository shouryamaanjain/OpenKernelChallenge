"""Summarize tonight's H200 ring / pacing / table probes (ab290-ab295): per-variant per-load ratios vs A, with the probe's
own controls, from profiles/sub_abNNN.<job>.log. usage: python3 dev/ring_verdict.py"""
import glob, re, os
for p in sorted(glob.glob("profiles/sub_ab29[0-5].*.log")):
    L = open(p).read().split("\n")
    sp = [l for l in L if l.startswith("AB speedup")]
    if not sp:
        continue
    print("==", os.path.basename(p))
    for l in sp:
        print("  ", l.replace("AB speedup ", ""))
