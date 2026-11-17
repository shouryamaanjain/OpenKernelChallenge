"""Sanity checks of sched_sim_even.py (CPU only).   python3 research/b95/check_repro.py
1. Without the new keys it reproduces research/b86/sched_sim_pl.py exactly (every float output, every seed) for the
   cost models of load_ladder.py / gate_sweep.py and tonight's PL5-style layout.
2. Parts mode (PART set, H = PF = 0, no EXPO, no rules) equals the original with PIPE_MIN = PART + MIN_PART (the
   smallest pass pipeline_cuts cuts), up to float rounding of the per-layer split.
3. The even split never makes a pass above CHUNK or a part below MIN_PART / 2 ... (min / max over all runs), keeps each
   request's rows (prompt rows and token totals equal across variants under CRN).
"""
import json
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b86")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b95")
import sched_sim_pl as orig  # noqa: E402
import sched_sim_even as new  # noqa: E402

base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
V = {
    "today(NCCL)": {},
    "PL5": dict(CHUNK=32768, PIPE_MIN=32768, SP0P=10.0, SP1P=0.0212),
    "PL10 2p": dict(CHUNK=32768, PIPE_MIN=20480, SP0P=10.0, SP1P=0.0212, SP0=40.0, SP1=0.0268),
    "PL10 4p": dict(CHUNK=65536, PIPE_MIN=20480, SP0P=10.0, SP1P=0.0186, SP0=40.0, SP1=0.0268),
}
seeds = (0, 1, 2, 3)
ok = True
print("1. original keys: sched_sim_pl vs sched_sim_even, all float outputs, seeds 0-3")
for name, d in V.items():
    for u in (1, 4, 16, 32):
        p = dict(base); p.update(d)
        for s in seeds:
            cpu = 1 if u == 32 else 2
            a = orig.simulate(u, p, seed=s, convs_per_slot=cpu)
            b = new.simulate(u, p, seed=s, convs_per_slot=cpu)
            keys = [k for k, v in a.items() if isinstance(v, (int, float))]
            diff = [k for k in keys if a[k] != b[k]] + [k for k in ("budget", "nb", "rows_b", "reqs_b") if a[k] != b[k]]
            if diff:
                ok = False
                print(f"   MISMATCH {name} {u} users seed {s}: {diff}")
        o = orig.run(u, p, seeds=seeds)
        print(f"   {name:12s} {u:2d} users: wall {o['wall']:8.3f} s tput {o['tput']:8.1f}  identical: {ok}")

print("2. parts mode (PART, H = PF = 0) vs original PIPE_MIN = PART + 4096")
for part, chunk in ((16384, 32768), (10928, 32768), (16384, 49152)):
    for u in (1, 4, 16, 32):
        p = dict(base); p.update(CHUNK=chunk, SP0P=10.0, SP1P=0.0212)
        po = dict(p, PIPE_MIN=part + 4096)
        pn = dict(p, PART=part)
        a = orig.run(u, po, seeds=seeds)
        b = new.run(u, pn, seeds=seeds)
        rel = max(abs(a[k] - b[k]) / max(abs(a[k]), 1e-12) for k in ("wall", "tput", "ttft_first", "ttft_later", "e2e_lat"))
        ok &= rel < 1e-9
        print(f"   part {part} chunk {chunk} {u:2d} users: wall {a['wall']:8.3f} / {b['wall']:8.3f}  max rel diff {rel:.1e}")

print("3. rules: pass sizes, parts, rows per request (CRN, H = 1.0, PF = 0.4)")
COST = dict(SP0P=10.0, SP1P=0.0212, SP1P3=0.019838, PF=0.4, H=1.0, CRN=1)
for lname, lay in (("today", dict(CHUNK=32768, PART=16384)), ("A3", dict(CHUNK=32768, PART=10928)),
                   ("D", dict(CHUNK=49152, PART=16384))):
    for u in (1, 4, 16, 32):
        ref = None
        for vname, rule in (("neither", {}), ("halves", dict(HALVES=1)), ("even1", dict(EVEN=1)),
                            ("even2", dict(EVEN=2)), ("both2", dict(EVEN=2, HALVES=1))):
            p = dict(base); p.update(COST); p.update(lay); p.update(rule)
            o = new.run(u, p, seeds=tuple(range(8)))
            st = o["stats"]
            rows = (o["per_seed_rows"], round(o["tokens_total"]))
            ref = ref or rows
            same = rows == ref
            ok &= same and st["max_rows"] <= p["CHUNK"]
            print(f"   {lname:5s} {u:2d} users {vname:8s}: largest pass {st['max_rows']:6d} (chunk {p['CHUNK']}), smallest SP "
                  f"part {st['min_sp_part']:6.0f}, even splits/run {st['even_n']:5.2f}, prompt rows + tokens equal to "
                  f"neither: {same}")
print("ALL CHECKS OK" if ok else "SOME CHECK FAILED")
