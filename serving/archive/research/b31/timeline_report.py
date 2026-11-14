"""Batch 31: report of timeline_run.py's stamps. python3 timeline_report.py /tmp/tl.npz

Per window and real launch (medians over the kept repetitions):
- the wall time;
- each stamp relative to the launch's first kernel entry: min / median / max over CTAs;
- the consumer-warp split, in % of (launch wall x 8 warps x CTAs): before the consumer loop, waiting for a stage's data,
  stages, epilogues and posts (per phase), waiting for the stop marker, combine, after the combine, and the time after
  the CTA's exit while the launch still runs;
- the tensor pipe of a typical CTA idle before its first stage and after its last;
- the tail (last CTA's last unit minus the median CTA's), the W13 -> W2 hand-off, and the support warps' waiting;
then launch 0 against the last real launch.
Event stamps are %globaltimer (ns); the per-warp sums are clock64 cycles, converted per CTA by its own clock /
globaltimer ratio over the launch. The report prints the globaltimer granularity it sees: stamps cannot resolve
intervals below it.
"""
import sys

import numpy as np

TL_SLOTS, MAGIC = 128, 0x544C31
(MAGIC_, ENTRY, IDS, COUNTS, PAIRS, SCHED, SETUP, PACK_FIRST, PACK_LAST, CONS_START, FIRST_STAGE, W13_FIRST_ISSUE,
 W13_FIRST_DONE, W13_LAST_DONE, W2_FIRST_DONE, W2_LAST_DONE, LAST_UNIT_DONE, CONS_END, COMBINE_START, COMBINE_END,
 EXIT, CLK_ENTRY, CLK_EXIT, EMPTY_EXIT) = range(24)
SUMS = 32
NCW = 8
EVENTS = [("ids in smem", IDS), ("counts", COUNTS), ("pair lists (warp 1)", PAIRS), ("schedule (warp 0)", SCHED),
          ("setup barrier", SETUP), ("first packing block", PACK_FIRST), ("last packing block", PACK_LAST),
          ("consumer loop start", CONS_START), ("first stage ready", FIRST_STAGE),
          ("first W13 stage ready", W13_FIRST_ISSUE), ("first W13 unit done", W13_FIRST_DONE),
          ("last W13 unit done", W13_LAST_DONE), ("first W2 unit done", W2_FIRST_DONE),
          ("last W2 unit done", W2_LAST_DONE), ("last unit done", LAST_UNIT_DONE), ("consumer loop end", CONS_END),
          ("combine start", COMBINE_START), ("combine end", COMBINE_END), ("exit", EXIT)]
SPLIT = ["before consumer loop", "ph0 waiting for data", "ph0 stages", "ph0 epilogues+posts", "ph1 waiting for data",
         "ph1 stages", "ph1 epilogues+posts", "waiting for stop marker", "consumer end -> combine", "combine",
         "combine -> exit", "after exit (SM idle)", "unaccounted"]


def dist(v):
    v = np.asarray(v, dtype=np.float64)
    return (float(v.min()), float(np.median(v)), float(v.max())) if v.size else (np.nan, np.nan, np.nan)


def launch_metrics(st):
    """Metrics of one launch: st [CTAs, TL_SLOTS] int64. None for an empty launch."""
    st = np.asarray(st, dtype=np.int64)
    real = (st[:, MAGIC_] == MAGIC) & (st[:, EMPTY_EXIT] == 0) & (st[:, EXIT] > 0)
    if not real.any():
        return None
    st = st[real]
    G = st.shape[0]
    t0 = st[:, ENTRY].min()
    t_end = st[:, EXIT].max()
    wall = float(t_end - t0)
    m = {"ctas": G, "wall_us": wall / 1e3}
    for name, s in EVENTS:
        v = st[:, s]
        v = v[v > 0]
        m["ev:" + name] = tuple(x / 1e3 for x in dist(v - t0)) + (int(v.size),)
    m["entry skew_us"] = float(st[:, ENTRY].max() - t0) / 1e3
    ratio = (st[:, CLK_EXIT] - st[:, CLK_ENTRY]) / np.maximum(st[:, EXIT] - st[:, ENTRY], 1)  # cycles per ns
    m["clock_GHz"] = dist(ratio)
    sums = st[:, SUMS:SUMS + NCW * 8 + 8].astype(np.float64)
    warp = sums[:, :NCW * 8].reshape(G, NCW, 8) / ratio[:, None, None]  # ns
    cyc = lambda i: sums[:, NCW * 8 + i] / ratio  # noqa: E731
    total = NCW * G * wall
    ns = {
        "before consumer loop": NCW * float((st[:, CONS_START] - t0).sum()),
        "ph0 waiting for data": float(warp[:, :, 0].sum()), "ph0 stages": float(warp[:, :, 1].sum()),
        "ph0 epilogues+posts": float(warp[:, :, 2].sum()), "ph1 waiting for data": float(warp[:, :, 3].sum()),
        "ph1 stages": float(warp[:, :, 4].sum()), "ph1 epilogues+posts": float(warp[:, :, 5].sum()),
        "waiting for stop marker": float(warp[:, :, 6].sum()),
        "consumer end -> combine": NCW * float((st[:, COMBINE_START] - st[:, CONS_END]).sum()),
        "combine": NCW * float((st[:, COMBINE_END] - st[:, COMBINE_START]).sum()),
        "combine -> exit": NCW * float((st[:, EXIT] - st[:, COMBINE_END]).sum()),
        "after exit (SM idle)": NCW * float((t_end - st[:, EXIT]).sum()),
    }
    ns["unaccounted"] = total - sum(ns.values())
    m["split_pct"] = {k: 100.0 * v / total for k, v in ns.items()}
    loop = warp[:, :, :7].sum(axis=2)  # per warp, ns
    stamp_loop = (st[:, CONS_END] - st[:, CONS_START]).astype(np.float64)
    m["loop sums vs stamps"] = float(np.median(loop.mean(axis=1) / np.maximum(stamp_loop, 1)))
    first_stage = st[:, FIRST_STAGE]
    m["idle before first stage_us"] = dist((first_stage - st[:, ENTRY]) / 1e3)
    m["idle before first stage from launch start_us"] = dist((first_stage - t0) / 1e3)
    lu = st[:, LAST_UNIT_DONE]
    m["idle after last unit to own exit_us"] = dist((st[:, EXIT] - lu) / 1e3)
    m["idle after last unit to launch end_us"] = dist((t_end - lu) / 1e3)
    m["tail_us"] = float(lu.max() - np.median(lu)) / 1e3
    w13 = st[:, W13_LAST_DONE]
    w2 = st[:, W2_FIRST_DONE]
    both = (w13 > 0) & (w2 > 0)
    m["W13 last done -> W2 first done, per CTA_us"] = dist((w2[both] - w13[both]) / 1e3)
    m["all W13 done (last CTA)_us"] = float(w13[w13 > 0].max() - t0) / 1e3 if (w13 > 0).any() else np.nan
    for i, name in ((0, "reducer waiting"), (1, "producer waiting for a free slot"), (2, "loader waiting (packing / W13 counts)")):
        m[f"{name}_pct"] = dist(100.0 * cyc(i) / wall)
    m["units A / W13 / W2 per CTA"] = [dist(sums[:, NCW * 8 + i]) for i in (3, 4, 5)]
    vals = np.unique(st[:, [s for _, s in EVENTS] + [ENTRY]].ravel())
    vals = vals[vals > 0]
    d = np.diff(vals)
    m["globaltimer granularity_ns"] = float(d[d > 0].min()) if (d > 0).any() else np.nan
    return m


def median_metrics(ms):
    """Median over repetitions, element-wise (tuples and dicts too)."""
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms]
        if isinstance(v[0], dict):
            out[k] = {kk: float(np.median([x[kk] for x in v])) for kk in v[0]}
        elif isinstance(v[0], (tuple, list)):
            arr = np.array([np.array(x, dtype=np.float64).ravel() for x in v])
            med = np.median(arr, axis=0)
            out[k] = med.reshape(np.array(v[0], dtype=np.float64).shape)
        else:
            out[k] = float(np.median(v))
    return out


def fmt3(t):
    return f"{t[0]:8.1f} {t[1]:8.1f} {t[2]:8.1f}"


def print_launch(name, m, routes):
    print(f"  {name}: {routes} | wall {m['wall_us']:.1f} us over {int(m['ctas'])} CTAs, entry skew "
          f"{m['entry skew_us']:.1f} us, clock {m['clock_GHz'][1]:.3f} GHz, globaltimer granularity "
          f"{m['globaltimer granularity_ns']:.0f} ns")
    print("    stamp (us from the first entry)        min   median      max  (CTAs)")
    for ev, _ in EVENTS:
        t = m["ev:" + ev]
        print(f"    {ev:34s} {fmt3(t[:3])}  ({int(t[3])})")
    print("    consumer-warp time, % of wall x 8 warps x CTAs:")
    print("     " + "; ".join(f"{k} {m['split_pct'][k]:.1f}" for k in SPLIT))
    print(f"    (per-warp loop sums / warp 0's loop stamps: {m['loop sums vs stamps']:.3f})")
    for k in ("idle before first stage_us", "idle before first stage from launch start_us",
              "idle after last unit to own exit_us", "idle after last unit to launch end_us",
              "W13 last done -> W2 first done, per CTA_us"):
        print(f"    {k[:-3]:48s} min / median / max {fmt3(m[k])} us")
    print(f"    tail (last CTA's last unit - median CTA's): {m['tail_us']:.1f} us; all W13 units done at "
          f"{m['all W13 done (last CTA)_us']:.1f} us")
    for k in ("reducer waiting", "producer waiting for a free slot", "loader waiting (packing / W13 counts)"):
        print(f"    {k:40s} % of wall per CTA: {fmt3(m[k + '_pct'])}")
    u = m["units A / W13 / W2 per CTA"]
    print("    units per CTA (min / median / max): A " + fmt3(u[0]) + " | W13 " + fmt3(u[1]) + " | W2 " + fmt3(u[2]))


def compare(a, b, la, lb):
    rows = [("wall us", a["wall_us"], b["wall_us"]), ("tail us", a["tail_us"], b["tail_us"]),
            ("idle before first stage us (median)", a["idle before first stage_us"][1],
             b["idle before first stage_us"][1]),
            ("idle after last unit to launch end us (median)", a["idle after last unit to launch end_us"][1],
             b["idle after last unit to launch end_us"][1])]
    rows += [(k + " %", a["split_pct"][k], b["split_pct"][k]) for k in SPLIT]
    print(f"  {'':48s} {la:>12s} {lb:>12s}")
    for name, x, y in rows:
        print(f"  {name:48s} {x:12.1f} {y:12.1f}")


def report(path):
    z = np.load(path)
    print(f"{path}: G = {int(z['G'])}, {int(z['tokens'])} tokens per window, {int(z['reps_kept'])} repetitions kept")
    for wi in range(int(z["windows"])):
        st = z[f"w{wi}_stamps"]  # [reps, launches, G, TL_SLOTS]
        meta, lr, ms = z[f"w{wi}_meta"], z[f"w{wi}_launch_routes"], z[f"w{wi}_ms"]
        print(f"\nwindow {wi}: start {meta[0]}, layer {meta[1]}, rank {meta[2]}, {meta[3]} local routes; call "
              f"{np.median(ms[0]):.3f} ms normal, {np.median(ms[1]):.3f} ms instrumented "
              f"({100 * (np.median(ms[1]) / np.median(ms[0]) - 1):+.1f}%); outputs bit-identical: "
              f"{bool(z[f'w{wi}_identical'])}")
        per_launch, empty = [], []
        for launch in range(st.shape[1]):
            reps = [launch_metrics(st[r, launch]) for r in range(st.shape[0])]
            if reps[0] is None:
                e = st[:, launch]
                ok = e[:, :, ENTRY] > 0
                if ok.any():
                    empty.append(float(np.median([(e[r, :, EMPTY_EXIT].max() - e[r, :, ENTRY][e[r, :, ENTRY] > 0].min())
                                                  for r in range(e.shape[0])])) / 1e3)
                continue
            per_launch.append((launch, median_metrics(reps)))
        for i, (launch, m) in enumerate(per_launch):
            routes = f"{lr[i][0]} routes, {lr[i][1]} on the W path" if i < len(lr) else ""
            print_launch(f"launch {launch}", m, routes)
        if empty:
            print(f"  {len(empty)} empty launches: entry -> last early exit {np.median(empty):.1f} us (median)")
        if len(per_launch) >= 2:
            (la, a), (lb, b) = per_launch[0], per_launch[-1]
            print(f"  launch {la} against launch {lb}:")
            compare(a, b, f"launch {la}", f"launch {lb}")


if __name__ == "__main__":
    report(sys.argv[1])
