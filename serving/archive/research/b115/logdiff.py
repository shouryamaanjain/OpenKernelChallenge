#!/usr/bin/env python3
"""b115: lines of server log B (lookup on) whose normalized form never appears in log A (lookup off).
    python3 research/b115/logdiff.py A.log B.log"""
import re
import sys


def norm(l):
    l = re.sub(r"^\[\d{4}-\d\d-\d\d [\d:]+\]\s*", "", l)
    l = re.sub(r"pid=\d+", "pid=N", l)
    l = re.sub(r"\b0x[0-9a-f]+\b", "0xX", l)
    l = re.sub(r"\d+(\.\d+)?", "#", l)
    return l.strip()


a = {norm(l) for l in open(sys.argv[1], errors="replace")}
seen = set()
for l in open(sys.argv[2], errors="replace"):
    n = norm(l)
    if n not in a and n not in seen:
        seen.add(n)
        print(l.rstrip()[:300])
