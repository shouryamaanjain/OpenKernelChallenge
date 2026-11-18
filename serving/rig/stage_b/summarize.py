"""Aggregate results.jsonl (all tags): per config, median and range of the per-launch cycles and ns per stage."""
import json, collections
recs = collections.defaultdict(lambda: dict(cyc=[], ns=[]))
for l in open("/home/ubuntu/okc-work/serving/rig/stage_b/results.jsonl"):
    r = json.loads(l)
    if not r["tag"]:
        continue
    recs[r["cfg"]]["cyc"] += r["cyc"]
    recs[r["cfg"]]["ns"] += r["ns"]
    recs[r["cfg"]]["regs"] = r["numRegs"]
med = lambda v: sorted(v)[len(v) // 2]
for k, v in recs.items():
    c = dict(kv.split("=") for kv in k.split(","))
    eq = int(c.get("NWG", 2)) / 2  # B-stage (1024 tensor-clk) equivalents per stage
    print(f"{k:50s} n={len(v['cyc']):2d} cyc {med(v['cyc']):7.1f} [{min(v['cyc']):.1f}-{max(v['cyc']):.1f}]  "
          f"ns {med(v['ns']):6.1f} [{min(v['ns']):.1f}-{max(v['ns']):.1f}]  per-eq cyc {med(v['cyc'])/eq:6.1f} ns {med(v['ns'])/eq:6.1f}  "
          f"ns/route {med(v['ns'])/eq*24/132:5.1f}")
