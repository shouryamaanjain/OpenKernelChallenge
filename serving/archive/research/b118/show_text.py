#!/usr/bin/env python3
"""b118: decode a fresh record's reply and mark which tokens a lookup chain (match >= N) would have predicted."""
import json, struct, sys, glob, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from out_lookup import load, best_match, WINDOW
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/nvme/muse", trust_remote_code=True)
N = int(os.environ.get("N", 8))
for p in sorted(glob.glob("/nvme/records/fresh1/*/*/record.safetensors"))[: int(os.environ.get("TURNS", 3))]:
    r = load(p); seq = np.concatenate([r["prompt_ids"], r["output_ids"]]); P = len(r["prompt_ids"])
    print("=" * 100); print(p, "prompt", P)
    print("--- last 500 prompt tokens:"); print(tok.decode(seq[P - 500:P].tolist())[-1600:])
    print("--- reply (tokens predicted by a chain with match >= %d shown inside [[ ]]):" % N)
    out = []; covered = np.zeros(len(seq), bool); src = {}
    for a in range(P - 1, len(seq) - 1):
        m, i = best_match(seq, a, max(0, a + 1 - WINDOW))
        if m >= N:
            lead = 0
            while lead < 7 and a + 1 + lead < len(seq) and i + 1 + lead <= a and seq[i + 1 + lead] == seq[a + 1 + lead]:
                covered[a + 1 + lead] = True; src.setdefault(a + 1 + lead, i + 1 + lead); lead += 1
    s = ""; inside = False
    for q in range(P, len(seq)):
        if covered[q] and not inside: s += "[["; inside = True
        if not covered[q] and inside: s += "]]"; inside = False
        s += tok.decode([int(seq[q])])
    if inside: s += "]]"
    print(s)
    d = [P - src[q] for q in sorted(src)]
    print("--- covered %d of %d reply tokens; copy distance (tokens back from the prompt end; negative = from the reply itself): median %d, p90 %d, max %d" % (covered[P:].sum(), len(seq) - P, np.median(d), np.percentile(d, 90), max(d)))
