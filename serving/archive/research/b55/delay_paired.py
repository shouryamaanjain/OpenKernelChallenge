"""Paired per-member differences for delay_sim.py's stacks: tok/s/GPU of N vs N=12, same member and seeds (CPU)."""
import json
import statistics
import sys

sys.argv = sys.argv[:1]
import importlib.util

spec = importlib.util.spec_from_file_location("ds", "/work/serving/research/b55/delay_sim.py")
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)
cal = json.loads((ds.B36 / "calibration_joint_v2.json").read_text())
members = [m["check3"] for m in cal["members"]]
seeds = tuple(range(4))


def tput(p):
    o = ds.sim.run(32, p, seeds=seeds)
    fix = p.get("FIX", 0.0)
    return o["tput"] * o["wall"] / (o["wall"] + fix)


for name in ("M (scored)", "W (U + V2: lending >= 5,120)", "W, lending at half the bench"):
    st = ds.STACKS[name]
    rows = []
    for p in members:
        base = dict(p, SPF=st["SPF"], DEC0=p["DEC0"] * st["DECF"])
        t = {n: tput(dict(base, SLOTS=n)) for n in (8, 12, 16, 20)}
        rows.append({n: 100 * (t[n] / t[12] - 1) for n in (8, 16, 20)})
    for n in (8, 16, 20):
        d = sorted(r[n] for r in rows)
        print(f"{name:32s} N={n:2d} vs 12: median {statistics.median(d):+.2f}%, members {d[0]:+.2f}..{d[-1]:+.2f}%, "
              f"p10..p90 {d[len(d) // 10]:+.2f}..{d[9 * len(d) // 10]:+.2f}%, members better than 12: "
              f"{sum(x > 0 for x in d)} of {len(d)}", flush=True)
