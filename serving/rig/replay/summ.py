#!/usr/bin/env python3
"""Summarise replay runs: python3 summ.py /opt/dlami/nvme/okc/replay RUN[/SETTING] ..."""
import json
import os
import sys

root = sys.argv[1]
for spec in sys.argv[2:]:
    run, _, setting = spec.partition("/")
    d = os.path.join(root, run, setting or "model__none__r0")
    rows = [json.loads(l) for l in open(os.path.join(d, "turns.jsonl"))]
    last = {}
    for r in rows:
        last[(r["conv"], r["turn"])] = r
    rows = list(last.values())
    toks = sum(r["completion_tokens"] for r in rows)
    steps = sum(r["verify_steps"] for r in rows)
    errs = sum(len(r["errors"]) for r in rows)
    mean = sum(r["accept_len"] for r in rows) / len(rows)
    print(f"{spec:28s} turns {len(rows):3d}  tokens/step mean-per-turn {mean:6.3f}  pooled {toks / steps:6.3f}  "
          f"steps {steps:5d}  steps/reply {steps / len(rows):5.2f}  min-turn {min(r['accept_len'] for r in rows):5.2f}  errors {errs}")
