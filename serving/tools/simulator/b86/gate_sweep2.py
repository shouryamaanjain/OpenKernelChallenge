"""Gate (min-free-slots-delay) sweep at 32 users up to full lock-step, PL5's cost model. CPU only."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_pl as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
pl5 = dict(CHUNK=32768, PIPE_MIN=32768, SP0P=10.0, SP1P=0.0212)
u = int(sys.argv[1]) if len(sys.argv) > 1 else 32
ref = None
for g in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "12,16,20,24,28,31,32").split(",")]:
    p = dict(base); p.update(pl5); p["SLOTS"] = g
    o = m.run(u, p, seeds=(0, 1, 2))
    ref = ref or o["wall"]
    b = o["budget"]
    print(f"{u:2d} users gate {g:2d}: wall {o['wall']:6.1f} s (x{ref / o['wall']:.3f}) | wave {b['first_wave']:5.1f} later SP {b['later_sp']:5.1f} "
          f"({o['nb']['later_sp']:.0f} x {o['rows_b']['later_sp'] / max(o['nb']['later_sp'], 1):.0f} rows) repl {b['later_small']:4.1f} "
          f"decode {b['decode']:5.1f} (batch {o['dec_mean_bs']:.1f}) | TTFT later p90 {o['ttft_later']:.2f} s first p90 {o.get('ttft_first', 0):.1f}", flush=True)
