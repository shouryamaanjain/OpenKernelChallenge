"""Concurrent decode (decode steps of running requests issued while a pipelined prefill pass runs) under PL5's cost
model. CPU only.   python3 cd_sweep.py "SLOW_DEC:SLOW_PRE:GAP_MS,..." [USERS,...]
Prints per load: wall and per-user speed against the baseline, decode steps issued inside passes, TTFTs."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
import sched_sim_cd as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
pl5 = dict(CHUNK=32768, PIPE_MIN=32768, SP0P=10.0, SP1P=0.0212, SLOTS=12)
specs = (sys.argv[1] if len(sys.argv) > 1 else "2.0:0.10:17").split(",")
users = [int(u) for u in (sys.argv[2] if len(sys.argv) > 2 else "1,4,16,32").split(",")]
ref = {}
for u in users:
    p = dict(base); p.update(pl5)
    ref[u] = m.run(u, p, seeds=(0, 1, 2))
for spec in specs:
    fields = spec.split(":")
    sd, sp, gap = (float(x) for x in fields[:3])
    prio = len(fields) > 3 and fields[3] == "prio"
    parts = []
    for u in users:
        p = dict(base); p.update(pl5); p.update(CD=1 if sd > 0 else 0, CD_SLOW_DEC=sd, CD_SLOW_PRE=sp, CD_GAP_MS=gap, PRIO_LATER=1 if prio else 0)
        o = m.run(u, p, seeds=(0, 1, 2))
        r = ref[u]
        parts.append(f"{u}={r['wall'] / o['wall']:.3f}")
        print(f"decode x{sd} pass +{100 * sp:.0f}% gap {gap:.0f} ms{' later turns first' if prio else ''} | {u:2d} users: wall {r['wall']:6.1f} -> {o['wall']:6.1f} s (throughput x{r['wall'] / o['wall']:.3f}), "
              f"per-user speed x{o['e2e_span'] / r['e2e_span']:.3f} (span) x{o['e2e_lat'] / r['e2e_lat']:.3f} (latency); steps inside passes {o['cd_steps']:.0f} of {o['dec_steps']:.0f}; "
              f"TTFT first p90 {r['ttft_first']:.1f} -> {o['ttft_first']:.1f}, later p90 {r['ttft_later']:.2f} -> {o['ttft_later']:.2f}", flush=True)
    print("   --scale " + ",".join(parts))
