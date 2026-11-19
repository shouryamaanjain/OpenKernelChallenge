"""min-free-slots-delay x decode tokens per step (lookup) in the calibrated layout-D scheduler model (CPU only).
Copy of research/b97/gate_d.py with ACC as a second axis: 4.1 (judge, no lookup) and 4.35 (+6% assistant-span lookup
gain) and 4.6 (+12% agentic-text gain). Prints throughput relative to gate 12 at the same ACC, and the later TTFT p90."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95)
gates = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else (12, 8, 16, 20, 24)
users = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else (32,)
for acc in [float(x) for x in sys.argv[1].split(",")]:
    ref = {}
    for gate in gates:
        out = []
        for u in users:
            p = dict(base); p.update(D); p["SLOTS"] = gate; p["ACC"] = acc
            o = m.run(u, p, seeds=(0, 1, 2, 3, 4, 5))
            if gate == gates[0]:
                ref[u] = o["tput"]
            b = o["budget"]
            out.append(f"{u}u {o['tput']:.0f} x{o['tput'] / ref[u]:.4f} later p90 {o['ttft_later']:.2f} s e2e {o['e2e_lat']:.1f} "
                       f"dec bs {o['dec_mean_bs']:.1f} wave {b['first_wave']:.1f} lsp {b['later_sp']:.1f} lsm {b['later_small']:.1f} dec {b['decode']:.1f}")
        print(f"ACC {acc} gate {gate:2d}: " + "; ".join(out), flush=True)
