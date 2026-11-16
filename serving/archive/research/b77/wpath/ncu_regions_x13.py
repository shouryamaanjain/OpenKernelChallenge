"""[b77 copy for snap-X13 line numbers; original rig/stage_b/nonloop_regions.py (wt-next lines).]
Attribute ncu warp-stall samples (source page, --print-source cuda,sass, -lineinfo build) to regions of
nvfp4_experts.cuh. SASS of leaf helpers (barrier waits, intrinsics, headers) is charged to the nearest caller code by
address. Implied time: warp-us per CTA = share of samples x 12 warps x launch duration (samples are proportional to
warp residency); per-warp us = warp-us / warps running the region (an estimate: assumes every warp resident to the end).
usage: nonloop_regions.py <source.csv> <duration_us> [label]"""
import csv, re, sys
from collections import Counter, defaultdict

path, dur = sys.argv[1], float(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else path
CUH = "nvfp4_experts.cuh"
# (first line, last line, region, warps that run it)
REG = [
    (392, 498, "cta_range (warp 0 ph0 / reducer ph1)", 1),
    (499, 701, "build_order (warp 0)", 1),
    (702, 746, "build_pairs7 (not run in route_rows)", 7),
    (747, 820, None, 0),  # n_items / get_item / a_item: leaves, charged to callers
    (821, 903, "producer (warp 8, lane 0)", 1),
    (904, 994, "loader (warp 10)", 1),
    (995, 1055, "token packing: pack_item / prepack_x(_blocks)", 1),
    (1056, 1149, "helper: polls / sentinel restore (warp 11)", 1),
    (1150, 1219, "A path: load_b / stage_mma (consumers)", 8),
    (1220, 1264, "A path: epilogue (reducer warp 9)", 1),
    (1265, 1321, "W epilogues: epilogue_w13c / epilogue_wc (consumers)", 8),
    (1322, 1430, "run_w stage loop (consumers)", 8),
    (1431, 1452, "run_w end: W13 staging wait + copy-out / W2 epilogue call (consumers)", 8),
    (1453, 1509, "run_wide stage loop (consumers)", 8),
    (1510, 1529, "run_wide end: W13 staging wait + copy-out / W2 epilogue call (consumers)", 8),
    (1530, 1552, "post: consumer -> reducer hand-off (consumers)", 8),
    (1553, 1600, "consumer: slot waits + A-unit runs (consumers)", 8),
    (1601, 1648, "consumer: W dispatch, w13_ack spin (1634), post call (consumers)", 8),
    (1649, 1710, "reducer loop (warp 9)", 1),
    (1711, 1892, "combine (consumers)", 8),
    (1893, 1942, "warp0_schedule (warp 0)", 1),
    (1943, 2200, "entry / setup (all warps)", 12),
    (2201, 2222, "dispatch: setmaxnreg, role calls (all warps)", 12),
    (2223, 2240, "exit (all warps)", 12),
]


def region(line):
    for a, b, name, w in REG:
        if a <= line <= b:
            return name, w
    return None, 0


rows = list(csv.reader(open(path)))
hdr = None
cur_file, cur_line = None, None
ins = []  # (addr, file, line, sass, samples, stalls)
for r in rows:
    if r and r[0] == "File Path":
        cur_file = r[1]
        continue
    if r and r[0] == "Line No":
        hdr = r
        sidx = [i for i, h in enumerate(hdr) if h.startswith("stall_") and "Not Issued" not in h]
        continue
    if not r or hdr is None or len(r) < len(hdr):
        continue
    if r[0]:
        cur_line = int(r[0])
        continue
    if not r[2].startswith("0x"):
        continue
    ins.append(dict(a=int(r[2], 16), f=cur_file, l=cur_line, s=r[3].strip(), n=int(r[4] or 0),
                    st={hdr[i]: int(r[i] or 0) for i in sidx}))
ins.sort(key=lambda x: x["a"])
tot = sum(x["n"] for x in ins)
# own region per instruction; leaves inherit the nearest caller region by address (previous, else next)
own = [region(x["l"])[0] if x["f"].endswith(CUH) else None for x in ins]
assigned = list(own)
last = None
for i, o in enumerate(own):
    if o is not None:
        last = o
    elif last is not None:
        assigned[i] = last
nxt = None
for i in range(len(own) - 1, -1, -1):
    if own[i] is not None:
        nxt = own[i]
    elif assigned[i] is None:
        assigned[i] = nxt or "unattributed"
agg = defaultdict(lambda: [0, Counter()])
for x, g in zip(ins, assigned):
    agg[g][0] += x["n"]
    agg[g][1].update(x["st"])
warps = {name: w for _, _, name, w in REG if name}
print(f"{label}: duration {dur:.1f} us, {tot} samples; warp-us per CTA = share x 12 x {dur:.1f}")
print(f"{'region':72s} {'share':>6s} {'warp-us':>8s} {'per-warp us':>11s}  top stalls")
for g, (n, st) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    if n == 0:
        continue
    wus = n / tot * 12 * dur
    w = warps.get(g, 0)
    pw = f"{wus / w:11.1f}" if w else f"{'-':>11s}"
    top = ", ".join(f"{k[6:]} {100 * v / n:.0f}%" for k, v in st.most_common(3) if v)
    print(f"{g:72s} {100 * n / tot:5.1f}% {wus:8.1f} {pw}  {top}")

# Consumer-normalised times: consumer warps (0-7) are resident for the whole launch, so samples per consumer
# warp-us = consumer samples / (8 x duration); every region's per-warp us uses that rate. (f, n): share of the
# region's samples taken by consumer warps, and the number of warps (consumer or support) that run it.
ROLE = {
    "run_w stage loop (consumers)": (1, 8), "consumer loop outside run_w: slot waits, W13 ack wait (consumers)": (1, 8),
    "post: consumer -> reducer hand-off (consumers)": (1, 8), "combine (consumers)": (1, 8),
    "W epilogues: epilogue_w13c / epilogue_wc (consumers)": (1, 8),
    "run_w end: W13 tile stage + copy / W2 epilogue call (consumers)": (1, 8),
    "A path: load_b / stage_mma (consumers)": (1, 8), "build_pairs7 (warps 1-7)": (1, 7),
    "build_order (warp 0)": (1, 1), "warp0_schedule: first TMA (warp 0)": (1, 1),
    "entry: id loads, barrier / Sched init (all warps)": (8 / 12, 12),
    "entry: routing ids -> smem (serial id loads, all warps)": (8 / 12, 12),
    "entry: ctrl clear + expert counts (all warps)": (8 / 12, 12),
    "entry: constants cp.async, x prefetch_l2, stag2 (warps 1-11)": (7 / 11, 11),
    "dispatch: barrier, setmaxnreg, cp.async wait (all warps)": (8 / 12, 12),
    "exit: __syncthreads + generation count (all warps)": (8 / 12, 12),
}
cons = sum(agg[g][0] * ROLE.get(g, (0, 1))[0] for g in agg)
rate = cons / (8 * dur)  # samples per warp-us
print(f"\nconsumer-normalised per-warp us (rate {rate:.2f} samples per warp-us; consumer timeline sums to {dur:.1f} us):")
order = [g for g, _ in sorted(agg.items(), key=lambda kv: -kv[1][0]) if agg[g][0]]
csum = 0.0
for g in order:
    f, n = ROLE.get(g, (0, warps.get(g, 1) or 1))
    per = agg[g][0] / rate / n
    who = "consumer" if f == 1 else "all" if f > 0 else "support"
    if f > 0:
        csum += agg[g][0] * f / rate / 8
    print(f"   {g:72s} {per:8.1f} us per warp  [{who}]")
print(f"   (consumer per-warp times sum to {csum:.1f} us)")
