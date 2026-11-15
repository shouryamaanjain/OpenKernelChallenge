"""Batch 41 job 2: per-rank attention FLOPs and time for the three cases (16 q heads, d 64, window 2048,
16 full + 46 sliding layers), at the rig-measured FA3 FP8 rates (attn_tflops_pf.log: full 617, sliding 447 TFLOPS)."""
import numpy as np

H, D, W, FULL, SLIDING = 16, 64, 2048, 16, 46
RATE = {"full": 617e12, "sliding": 447e12}


def pairs(rows, prefix, window=None):
    k = prefix + np.arange(1, rows + 1, dtype=np.int64)
    return int((np.minimum(k, window) if window else k).sum())


def case(label, rows, prefix, reqs=1):
    f = 4 * D * H * pairs(rows, prefix) * reqs
    s = 4 * D * H * pairs(rows, prefix, W) * reqs
    tf, ts = FULL * f / RATE["full"], SLIDING * s / RATE["sliding"]
    print(f"{label:44s} per full layer {f / 1e12:6.3f} TFLOP, per sliding {s / 1e12:6.4f}; forward "
          f"{(FULL * f + SLIDING * s) / 1e12:7.2f} TFLOP; time full {tf * 1e3:6.1f} + sliding {ts * 1e3:5.1f} = "
          f"{(tf + ts) * 1e3:6.1f} ms")


case("16,384 rows, context 37K (prefix 20,616)", 16384, 37232 - 16384 - 232)
case("16,384 rows, context 74K (prefix 57,776)", 16384, 74160 - 16384)
case("753 rows, context 80K (prefix 79,247)", 753, 80000 - 753)
case("SP later-turn batch: 8 x 753 rows at 80K", 753, 80000 - 753, reqs=8)
# whole first turn of 74,160 tokens in 16K chunks
tot_f = tot_s = 0
p = 0
for r in [16384] * 4 + [74160 - 4 * 16384]:
    tot_f += 4 * D * H * pairs(r, p)
    tot_s += 4 * D * H * pairs(r, p, W)
    p += r
print(f"first turn 74,160 tokens: {(FULL * tot_f + SLIDING * tot_s) / 1e12:.1f} TFLOP, "
      f"{(FULL * tot_f / RATE['full'] + SLIDING * tot_s / RATE['sliding']) * 1e3:.0f} ms per rank")
