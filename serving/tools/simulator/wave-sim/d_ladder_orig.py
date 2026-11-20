"""Layout D in the calibrated scheduler model (research/b86/sched_sim_pl.py). CPU only.
Step 1: fit the pipelined per-row cost SP1P so that the 32-user rung equals Nov 18's scored 32,315 tok/s/GPU
        (two 16,384-row parts, 32,768-row passes; passes under 16,385 rows stay on the unpipelined line).
Step 2: 49,152-row passes with the per-row cost scaled by (1 - g): g = 0 shows what the pass structure alone does
        (remainders of a lone prompt ride as parts), g > 0 adds the overlap gain. Prints all four loads, TTFTs."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/wave-sim")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
JUDGE = {1: 11569, 4: 19643, 16: 27501, 32: 32315}
def run(u, d):
    p = dict(base); p.update(d)
    return m.run(u, p, seeds=(0, 1, 2))
lo, hi = 0.015, 0.035
for _ in range(18):
    mid = (lo + hi) / 2
    t = run(32, dict(CHUNK=32768, PIPE_MIN=16385, SP0P=10.0, SP1P=mid))["tput"]
    lo, hi = (lo, mid) if t < JUDGE[32] else (mid, hi)
sp1p = (lo + hi) / 2
print(f"fitted SP1P {sp1p:.5f} ms/row ({sp1p * 16384 / 62:.2f} ms per layer per 16,384 rows before attention)")
ref = {}
keys = [k for k in ("ttft_first_p90", "ttft_later_p90", "ttft_p90") ]
for u in (1, 4, 16, 32):
    o = run(u, dict(CHUNK=32768, PIPE_MIN=16385, SP0P=10.0, SP1P=sp1p))
    ref[u] = o["tput"]
    print(f"two parts {u:2d} users: {o['tput']:7.0f} (judge {JUDGE[u]}, model/judge x{o['tput'] / JUDGE[u]:.3f}) " + " ".join(f"{k}={o[k]:.2f}" for k in o if k.startswith('ttft')))
w = {32: 0.5, 16: 0.161, 4: 0.264, 1: 0.075}
for g in (0.0, 0.03, 0.05, 0.08, 0.12):
    s = 1.0
    line = []
    for u in (1, 4, 16, 32):
        o = run(u, dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=sp1p * (1 - g)))
        s *= (o["tput"] / ref[u]) ** w[u]
        line.append(f"{u}u x{o['tput'] / ref[u]:.3f} (later p90 {[o[k] for k in o if 'later' in k and 'ttft' in k][:1]})")
    print(f"D, per-row cost -{g:.0%}: " + "; ".join(line) + f" | score x{s:.4f}")
