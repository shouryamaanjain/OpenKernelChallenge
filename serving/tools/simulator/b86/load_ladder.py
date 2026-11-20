"""The four loads under the cost models of gate_sweep.py (gate 12, SP from 4,096 rows). CPU only."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
V = {
    "today": {},
    "PL5": dict(CHUNK=32768, PIPE_MIN=32768, SP0P=10.0, SP1P=0.0212),
    "PL10 2p": dict(CHUNK=32768, PIPE_MIN=20480, SP0P=10.0, SP1P=0.0212, SP0=40.0, SP1=0.0268),
    "PL10 4p": dict(CHUNK=65536, PIPE_MIN=20480, SP0P=10.0, SP1P=0.0186, SP0=40.0, SP1=0.0268),
}
res = {}
for u in (1, 4, 16, 32):
    for name, d in V.items():
        p = dict(base); p.update(d)
        o = m.run(u, p, seeds=(0, 1, 2))
        res[(u, name)] = o["tput"]
        b = o["budget"]
        print(f"{u:2d} users {name:8s}: {o['tput']:7.0f} tok/s/GPU (x{o['tput'] / res[(u, 'today')]:.3f}) wall {o['wall']:6.1f} | wave {b['first_wave']:5.1f} later {b['later_sp'] + b['later_small']:5.1f} decode {b['decode']:5.1f} idle {b['idle']:4.1f}", flush=True)
w = {32: 0.49 + 0.10 * 0.93, 16: 0.10 * 0.07, 4: 0.27, 1: 0.12}
for name in V:
    g = 1.0
    for u, wt in w.items():
        g *= (res[(u, name)] / res[(u, "today")]) ** wt
    print(f"score estimate with the Nov 14 weights (32 users 0.583, 4 users 0.27, 1 user 0.12, 16 users 0.007): {name}: x{g:.3f}")
