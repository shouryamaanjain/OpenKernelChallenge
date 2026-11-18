"""Later-turn TTFT against the judge's gate (ours <= 2 x stock's p90) for two parts and layout D, in the calibrated
scheduler model: the share of later turns over the limit (the p90 passes while that share is under 10%)."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
SP1P = 0.02748
LIMIT = {4: 2 * 0.254, 16: 2 * 0.343, 32: 2 * 2.808}  # stock later-turn p90 of the Nov 18 checks, doubled
grab = {}
orig = m.pct
def pct(xs, q):
    if q == 0.5:
        grab["later"] = list(xs)
    return orig(xs, q)
m.pct = pct
for name, d in (("two parts", dict(CHUNK=32768, SP1P=SP1P)), ("D -5%", dict(CHUNK=49152, SP1P=SP1P * 0.95)), ("D -0%", dict(CHUNK=49152, SP1P=SP1P))):
    for u in (4, 16, 32):
        shares, p90s = [], []
        for seed in range(8):
            p = dict(base); p.update(PIPE_MIN=16385, SP0P=10.0); p.update(d)
            o = m.simulate(u, p, seed=seed, convs_per_slot=1 if u == 32 else 2)
            later = grab["later"]
            shares.append(sum(x > LIMIT[u] for x in later) / len(later))
            p90s.append(o["ttft_later"])
        print(f"{name:9s} {u:2d} users: later-turn p90 {min(p90s):.3f}..{max(p90s):.3f} s (limit {LIMIT[u]:.3f}); share over the limit {min(shares):.3f}..{max(shares):.3f} (mean {sum(shares) / len(shares):.3f})")
