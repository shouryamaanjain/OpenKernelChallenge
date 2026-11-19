"""Paired seed spread of the gate result at 32 users (layout-D model, ACC 4.35): gate 14 / 16 against 12, 24 seeds."""
import json, sys, statistics
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95, ACC=4.35)
for gate in (14, 16):
    r = []
    for s in range(24):
        t = {}
        for g in (12, gate):
            p = dict(base); p.update(D); p["SLOTS"] = g
            t[g] = m.simulate(32, p, seed=s)["tput"]
        r.append(t[gate] / t[12] - 1)
    r.sort()
    print(f"gate {gate} v 12 at 32 users: mean {100*statistics.mean(r):+.2f}%, p10 {100*r[2]:+.2f}%, p90 {100*r[21]:+.2f}%, better in {sum(x > 0 for x in r)}/24")
