#!/usr/bin/env python3
"""ladder helper (b127): pooled A v B steps on identical text over several aab dirs (runs research/b125/aab_steps.py).
    python3 -I research/b127/ladder/pool.py research/b118/aab3-cand25 research/b118/aab3b-cand26 ..."""
import os
import re
import subprocess
import sys

S = "/home/ubuntu/okc-work/serving"
tot = {}
for d in sys.argv[1:]:
    if not os.path.exists(os.path.join(S, d, "runs.jsonl")):
        print(f"{d}: no runs.jsonl")
        continue
    out = subprocess.run([sys.executable, "-I", f"{S}/research/b125/aab_steps.py", d], cwd=S, capture_output=True,
                         text=True).stdout
    for m in re.finditer(r"POOLED (\w) v (\w): steps on identical text (\d+) v (\d+) \(([^)]*)\), tokens (\d+)", out):
        a, b, na, nb, pct, tok = m.groups()
        print(f"{d}: {a} v {b}: {na} v {nb} ({pct}) over {tok} tokens")
        t = tot.setdefault(a + b, [0, 0, 0])
        t[0] += int(na); t[1] += int(nb); t[2] += int(tok)
for k, (na, nb, tok) in tot.items():
    print(f"POOLED over dirs {k[0]} v {k[1]}: {na} v {nb} ({100 * (nb / na - 1):+.1f}%), tokens {tok}")
