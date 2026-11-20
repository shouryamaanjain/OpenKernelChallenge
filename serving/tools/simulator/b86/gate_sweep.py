"""Gate (min-free-slots) and SP-threshold sweep under the pipelined / pulled cost model. CPU only.
Base = the best joint calibration's check-3 parameters (patch-M, gate 12, 32 users: 146.6 s).
  today      SP0 120, SP1 0.0254 (NCCL collectives), 16,384-row chunks
  PL5        + 32,768-row chunks, passes of 32,768 rows pipelined in two parts (SP0P 10, SP1P 0.0212)
  PL10 2p    + every other eager SP pass pulled whole: SP0 40, SP1 0.0268
  PL10 4p    65,536-row chunks, passes >= 20,480 rows pipelined in parts with a stagger: SP1P 0.0186
"""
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
users = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "32").split(",")]
for u in users:
    ref = None
    for name, d in V.items():
        gates = (12,) if name in ("today", "PL5") else (4, 6, 8, 12, 16, 20)
        for g in gates:
            for spmin in ((4096,) if name in ("today", "PL5") else (4096, 2049)):
                p = dict(base); p.update(d); p["SLOTS"] = g; p["SP_MIN"] = spmin
                o = m.run(u, p, seeds=(0, 1, 2))
                ref = ref or o["wall"]
                b = o["budget"]
                print(f"{u:2d} users {name:8s} gate {g:2d} SP>={spmin}: wall {o['wall']:6.1f} s (x{ref / o['wall']:.3f}) | wave {b['first_wave']:5.1f} "
                      f"later SP {b['later_sp']:5.1f} ({o['nb']['later_sp']:.0f} x {o['rows_b']['later_sp'] / max(o['nb']['later_sp'], 1):.0f} rows) repl {b['later_small']:4.1f} "
                      f"decode {b['decode']:5.1f} (batch {o['dec_mean_bs']:.1f}) | TTFT later p90 {o['ttft_later']:.2f} s", flush=True)
