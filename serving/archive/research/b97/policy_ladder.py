"""Stock --schedule-policy choices in the calibrated scheduler model, under layout D costs (CPU only).
fcfs = today's; spf = shortest-prefill-first (short waiting requests ride in every pass beside a capped chunk of the
long prompt in flight); lpm = longest prefix match (later turns first, no chunk cap)."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b97")
import sched_sim_policy as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95, SLOTS=12)
STOCK_LATER = {1: None, 4: 0.254, 16: 0.343, 32: 2.808}
w = {32: 0.5, 16: 0.161, 4: 0.264, 1: 0.075}
ref = {}
for pol in ("fcfs", "spf", "lpm"):
    s = 1.0
    for u in (1, 4, 16, 32):
        p = dict(base); p.update(D); p["POLICY"] = pol
        o = m.run(u, p, seeds=(0, 1, 2, 3))
        if pol == "fcfs":
            ref[u] = o
        s *= (o["tput"] / ref[u]["tput"]) ** w[u]
        b, nb = o["budget"], o["nb"]
        lim = "" if STOCK_LATER[u] is None else f" (limit {2 * STOCK_LATER[u]:.2f})"
        print(f"{pol:4s} {u:2d} users: tput x{o['tput'] / ref[u]['tput']:.4f} wall {o['wall']:6.1f} | TTFT p90 first {o['ttft_first']:5.1f} later {o['ttft_later']:.2f}{lim} p50 {o['ttft_later_p50']:.2f} | "
              f"per-user e2e {o['e2e_lat']:.1f} (x{o['e2e_lat'] / ref[u]['e2e_lat']:.3f}) | wave {b['first_wave']:.1f} later SP {b['later_sp']:.1f} ({nb['later_sp']:.0f}) small {b['later_small']:.1f} ({nb['later_small']:.0f}) "
              f"decode {b['decode']:.1f} batch {o['dec_mean_bs']:.1f} idle {b['idle']:.1f}", flush=True)
    print(f"{pol}: score x{s:.4f} (throughput only)\n", flush=True)
