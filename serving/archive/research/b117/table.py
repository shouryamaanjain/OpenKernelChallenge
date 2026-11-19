#!/usr/bin/env python3
"""b117: per-turn table of a recording run (host side, reads manifests + driver.json; no torch needed).
    python3 research/b117/table.py /opt/dlami/nvme/okc/records/fresh1
"""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/okc/records/fresh1"
rows = []
for m in sorted(glob.glob(os.path.join(root, "*", "*", "manifest.json"))):
    d = os.path.dirname(m)
    man = json.load(open(m))
    dj = os.path.join(d, "driver.json")
    drv = json.load(open(dj)) if os.path.exists(dj) else {}
    dec = man.get("decode_s_per_step") or []
    rows.append((man["conv"], man["turn"], drv.get("instance_id", "?"), man["prompt_len"], man["output_len"],
                 drv.get("wall_s", man.get("wall_s")), sum(s for _, s in man["prefill_chunks_tokens_s"]),
                 sum(dec) / max(1, len(dec)), drv.get("first_recorded_turn"),
                 man["tensors"]["prompt_tail_hidden"]["shape"][0], man["tensors"]["gen_hidden"]["shape"][0]))
print("| conv | turn | instance | prompt tok | out tok | wall s | prefill s | decode s/tok | tail rows | gen rows |")
print("|---|---|---|---|---|---|---|---|---|---|")
tot = 0.0
for r in rows:
    tot += r[5] or 0
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]:.0f} | {r[7]:.2f} | {r[9]} | {r[10]} |")
print(f"\n{len(rows)} turns, {len({r[0] for r in rows})} conversations, {tot / 60:.1f} min of turn wall time")
