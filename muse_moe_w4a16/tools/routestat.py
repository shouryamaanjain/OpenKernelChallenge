"""Per-expert token counts of the scored shapes (judge-like routings, several seeds): A-path vs W-path bytes."""
import sys, json, collections
sys.path.insert(0, "/work/muse_moe_w4a16"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
cases = json.load(open("/work/muse_moe_w4a16/cases.json"))["benchmarks"]
for c in cases:
    if c.get("load") is None: continue
    rows = []
    for s in range(c["seed"], c["seed"] + 5):
        d = ref.generate_input(c["bs"], c["sharding"], s, device="cuda")
        ids = d["topk_ids"].flatten().tolist()
        cnt = collections.Counter(e for e in ids if e < 32)
        ns = sorted(cnt.values(), reverse=True)
        nA = sum(1 for n in ns if n < 9); nW = sum(1 for n in ns if n >= 9)
        rows.append((len(ns), sum(ns), nA, nW, ns[:12]))
    print(c["load"], c["bs"])
    for r in rows: print("   experts %2d pairs %3d  A-path %2d W-path %2d  top %s" % r)
