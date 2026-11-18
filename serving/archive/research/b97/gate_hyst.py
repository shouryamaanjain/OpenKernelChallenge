"""A hypothetical hysteresis on the min-free-slots gate (once shut, it stays shut until the running count falls to
GATE_LOW or the oldest waiting request has waited GATE_MAX_S), in the calibrated model under layout D costs: the
upper bound of what phase-locking later turns could give at 32 users, and what it does at 16."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b97")
import sched_sim_policy as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95, SLOTS=12)
ref = {}
for name, d in (("gate 12", {}), ("low 16", dict(GATE_LOW=16)), ("low 12", dict(GATE_LOW=12)), ("low 8", dict(GATE_LOW=8)), ("low 4", dict(GATE_LOW=4)), ("low 0", dict(GATE_LOW=0)),
                ("low 4, 2 s", dict(GATE_LOW=4, GATE_MAX_S=2.0)), ("low 0, 2 s", dict(GATE_LOW=0, GATE_MAX_S=2.0)), ("low 0, 3 s", dict(GATE_LOW=0, GATE_MAX_S=3.0)),
                ("gate 20 low 0, 3 s", dict(SLOTS=20, GATE_LOW=0, GATE_MAX_S=3.0)), ("gate 28 low 0, 3 s", dict(SLOTS=28, GATE_LOW=0, GATE_MAX_S=3.0))):
    out = []
    for u in (16, 32):
        p = dict(base); p.update(D); p.update(d)
        o = m.run(u, p, seeds=(0, 1, 2, 3))
        if name == "gate 12":
            ref[u] = o
        b, nb = o["budget"], o["nb"]
        out.append(f"{u} users x{o['tput'] / ref[u]['tput']:.4f} (first p90 {o['ttft_first']:.0f} s, later p90 {o['ttft_later']:.2f} p50 {o['ttft_later_p50']:.2f}, e2e {o['e2e_lat']:.1f}, later SP {b['later_sp']:.1f} s in {nb['later_sp']:.0f}, decode {b['decode']:.1f} s batch {o['dec_mean_bs']:.1f})")
    print(f"{name:20s}: " + "; ".join(out), flush=True)
