"""min-free-slots-delay under layout D in the calibrated scheduler model (CPU only): is 12 still the right gate when
passes are 49,152 rows? Prints throughput against gate 12 and later-turn TTFT p90 at 16 and 32 users."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95)
ref = {}
for gate in (12, 4, 8, 10, 14, 16, 20):
    out = []
    for u in (4, 16, 32):
        p = dict(base); p.update(D); p["SLOTS"] = gate
        o = m.run(u, p, seeds=(0, 1, 2, 3))
        if gate == 12:
            ref[u] = o["tput"]
        out.append(f"{u} users x{o['tput'] / ref[u]:.4f} (later p90 {o['ttft_later']:.2f} s, first p90 {o['ttft_first']:.1f} s, decode batch {o['dec_mean_bs']:.1f})")
    print(f"gate {gate:2d}: " + "; ".join(out), flush=True)
