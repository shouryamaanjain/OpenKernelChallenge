"""b125 (main thread, Nov 19): the min-free-slots gate ABOVE 16 under layout D in the calibrated scheduler model
(research/b97/gate_d.py stopped at 20 and nobody read its 16-user column for gates > 16). A gate N > 16 triggers at
16 users too: later turns wait until N - 16 of them are queued. CPU only. Prints throughput against gate 12, the
later-turn TTFT p90 (limit = 2 x stock's: 0.50 s at 4 users, 0.69 s at 16, 5.6 s at 32), batches and decode batch."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95)
ref = {}
gates = [12] + [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "16,17,18,19,20,22,24,28,30,32").split(",")]
for gate in gates:
    out = []
    for u in (4, 16, 32):
        p = dict(base); p.update(D); p["SLOTS"] = gate
        o = m.run(u, p, seeds=(0, 1, 2, 3))
        if gate == 12:
            ref[u] = o["tput"]
        nb, rb, b = o.get("nb", {}), o.get("rows_b", {}), o.get("budget", {})
        ls = f"SP {nb.get('later_sp', 0):.0f}x{rb.get('later_sp', 0) / max(nb.get('later_sp', 0), 1):.0f} small {nb.get('later_small', 0):.0f}x{rb.get('later_small', 0) / max(nb.get('later_small', 0), 1):.0f}"
        out.append(f"{u}u x{o['tput'] / ref[u]:.4f} later p90 {o['ttft_later']:.2f}s dec bs {o['dec_mean_bs']:.1f} [{ls}] budget later {b.get('later_sp', 0) + b.get('later_small', 0):.1f} dec {b.get('decode', 0):.1f} wall {o['wall']:.1f}")
    print(f"gate {gate:2d}: " + " | ".join(out), flush=True)
