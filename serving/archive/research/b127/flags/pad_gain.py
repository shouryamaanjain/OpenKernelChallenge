"""Bucket padding in the calibrated layout-D scheduler model (CPU only).
(a) decode/verify graph buckets: today's spec list (1-8, 10..32 step 2) against every size 1..32
    (= stock --disable-cuda-graph-padding); PADW = cost of a padded request relative to a real one.
(b) prefill graph buckets (<= --cuda-graph-max-bs-prefill 2048, replicated path): today's list against finer lists.
Gain = throughput with less padding / throughput with today's padding, both with padding modelled explicitly."""
import json, sys
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/flags")
import sim_pad as m
base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95, SLOTS=12, ACC=float(sys.argv[1]) if len(sys.argv) > 1 else 4.35)
def pf(max_bs, fine=None):
    s = list(range(4, 33, 4)) + list(range(48, 257, 16)) + list(range(288, 513, 32)) + list(range(576, 1025, 64)) + list(range(1280, 4097, 256))
    if fine:
        s = sorted(set(s) | set(fine))
    return [x for x in s if x <= max_bs]
DEC_NOW = list(range(1, 9)) + list(range(10, 33, 2))
DEC_ALL = list(range(1, 33))
PF_NOW = pf(2048)
PF_FINE64 = pf(2048, range(1088, 2049, 64))
PF_FINE32 = pf(2048, list(range(544, 1025, 32)) + list(range(1056, 2049, 32)))
W = {1: 0.08, 4: 0.43, 16: 0.25, 32: 0.49}  # score % per 1% throughput at our load point (BRIEF)
cases = [("today", dict(DEC_BUCKETS=DEC_NOW, PF_BUCKETS=PF_NOW)),
         ("decode no padding (PADW .85)", dict(DEC_BUCKETS=DEC_ALL, PF_BUCKETS=PF_NOW)),
         ("prefill +1088..2048/64", dict(DEC_BUCKETS=DEC_NOW, PF_BUCKETS=PF_FINE64)),
         ("prefill step 32 from 544", dict(DEC_BUCKETS=DEC_NOW, PF_BUCKETS=PF_FINE32)),
         ("prefill exact (no pad)", dict(DEC_BUCKETS=DEC_NOW, PF_BUCKETS=None)),
         ("both: decode all + prefill step 32", dict(DEC_BUCKETS=DEC_ALL, PF_BUCKETS=PF_FINE32))]
ref = {}
for name, c in cases:
    line, sc = [], 0.0
    for u in (1, 4, 16, 32):
        p = dict(base); p.update(D); p.update(c)
        o = m.run(u, p, seeds=tuple(range(8)))
        if name == "today":
            ref[u] = o
        g = o["tput"] / ref[u]["tput"] - 1
        sc += 100 * g * W[u]
        line.append(f"{u}u {o['tput']:.0f} {100*g:+.2f}% (later p90 {o['ttft_later']:.3f})")
    print(f"{name:36s} " + "; ".join(line) + f" | score {sc:+.2f}%", flush=True)
o = ref[16]; print("16u budget", {k: round(v, 1) for k, v in o["budget"].items()}, "small batches", round(o["nb"]["later_small"], 1), "rows/batch", round(o["rows_b"]["later_small"] / max(o["nb"]["later_small"], 1)))
