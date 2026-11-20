"""Stock --prefill-decode-interval N / --prefill-decode-interval-min-bs B under PL5's cost model. CPU only.
    python3 pdi_sweep.py USERS "N:B,N:B,..."      prints wall, budget, later-turn batches, decode batch, TTFT later p90"""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pdi as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
pl5 = dict(CHUNK=32768, PIPE_MIN=32768, SP0P=10.0, SP1P=0.0212, SLOTS=12)
u = int(sys.argv[1])
ref = None
for spec in (sys.argv[2] if len(sys.argv) > 2 else "0:1,4:2,8:2,16:2,8:3,16:3,24:2").split(","):
    n, b = (int(x) for x in spec.split(":"))
    p = dict(base); p.update(pl5); p["PDI"] = n; p["PDI_MIN_BS"] = b
    for k in sys.argv[3:]:
        key, val = k.split("="); p[key] = float(val)
    o = m.run(u, p, seeds=(0, 1, 2))
    ref = ref or o["wall"]
    bd, nb, rb, qb = o["budget"], o["nb"], o["rows_b"], o["reqs_b"]
    small, sp = max(nb["later_small"], 1), max(nb["later_sp"], 1)
    print(f"{u:2d} users interval {n:2d} min-bs {b}: wall {o['wall']:6.1f} s (x{ref / o['wall']:.3f}) | wave {bd['first_wave']:5.1f} | later small {bd['later_small']:5.1f} "
          f"({nb['later_small']:.0f} passes x {qb['later_small'] / small:.1f} reqs) SP {bd['later_sp']:4.1f} ({nb['later_sp']:.0f} x {qb['later_sp'] / sp:.1f}) | decode {bd['decode']:5.1f} "
          f"(batch {o['dec_mean_bs']:.2f}) | TTFT later p90 {o['ttft_later']:.3f} p50 {o['ttft_later_p50']:.3f} first p90 {o.get('ttft_first', 0):.1f}", flush=True)
