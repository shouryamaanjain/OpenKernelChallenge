"""Batch 31: CPU self-test of timeline_report.py on synthetic stamps with known answers (numpy only).
Run: python3 -I selftest_report.py"""
import importlib.util
import io
import os
import tempfile
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rep", os.path.join(HERE, "timeline_report.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

G, NCW, RATIO = 6, 8, 1.5  # CTAs, consumer warps, clock cycles per globaltimer ns
WARP_NS = [10_000, 300_000, 20_000, 5_000, 150_000, 15_000, 2_000]  # ph0 wait/stage/epi, ph1 wait/stage/epi, stop
LOOP = sum(WARP_NS)


def synth_launch(t0, scale=1.0):
    st = np.zeros((G, R.TL_SLOTS), dtype=np.int64)
    for c in range(G):
        e = t0 + 100 * c
        cs = e + 20_000
        ce = cs + int(LOOP * scale)
        lu = ce - 3_000 - 1_000 * c
        cb0 = ce + 1_000
        cb1 = cb0 + 30_000
        ex = cb1 + 500 + 2_000 * c
        v = {R.MAGIC_: R.MAGIC, R.ENTRY: e, R.IDS: e + 5_000, R.COUNTS: e + 8_000, R.PAIRS: e + 15_000,
             R.SCHED: e + 12_000, R.SETUP: e + 18_000, R.PACK_FIRST: e + 25_000, R.PACK_LAST: e + 60_000,
             R.CONS_START: cs, R.FIRST_STAGE: cs + 1_000, R.W13_FIRST_ISSUE: cs + 30_000,
             R.W13_FIRST_DONE: cs + 50_000, R.W13_LAST_DONE: cs + 300_000, R.W2_FIRST_DONE: cs + 320_000,
             R.W2_LAST_DONE: lu, R.LAST_UNIT_DONE: lu, R.CONS_END: ce, R.COMBINE_START: cb0, R.COMBINE_END: cb1,
             R.EXIT: ex, R.CLK_ENTRY: 10 ** 9, R.CLK_EXIT: 10 ** 9 + int(RATIO * (ex - e))}
        for k, x in v.items():
            st[c, k] = x
        for w in range(NCW):
            for k, ns in enumerate(WARP_NS):
                st[c, R.SUMS + 8 * w + k] = int(RATIO * ns * scale)
        st[c, R.SUMS + 64] = int(RATIO * 100_000)  # reducer waiting
        st[c, R.SUMS + 65] = int(RATIO * 50_000)   # producer waiting
        st[c, R.SUMS + 66] = int(RATIO * 7_000)    # loader waiting
        st[c, R.SUMS + 67:R.SUMS + 70] = (4, 30 + c, 15)
    return st


def expected(st):
    t0 = st[:, R.ENTRY].min()
    wall = st[:, R.EXIT].max() - t0
    tot = NCW * G * wall
    e = {"wall_us": wall / 1e3,
         "before consumer loop": 100 * NCW * (st[:, R.CONS_START] - t0).sum() / tot,
         "ph0 stages": 100 * NCW * (st[:, R.SUMS + 1] / RATIO).sum() / tot,
         "combine": 100 * NCW * (st[:, R.COMBINE_END] - st[:, R.COMBINE_START]).sum() / tot,
         "after exit (SM idle)": 100 * NCW * (st[:, R.EXIT].max() - st[:, R.EXIT]).sum() / tot,
         "tail_us": (st[:, R.LAST_UNIT_DONE].max() - np.median(st[:, R.LAST_UNIT_DONE])) / 1e3,
         "reducer": 100 * 100_000 / wall}
    return e


ok = True
a, b = synth_launch(10_000_000), synth_launch(20_000_000, scale=0.6)
empty = np.zeros((G, R.TL_SLOTS), dtype=np.int64)
empty[:, R.MAGIC_] = R.MAGIC
empty[:, R.ENTRY] = 30_000_000 + np.arange(G) * 10
empty[:, R.EMPTY_EXIT] = empty[:, R.ENTRY] + 1_200
for st, name in ((a, "full"), (b, "short")):
    m = R.launch_metrics(st)
    e = expected(st)
    checks = [("wall", m["wall_us"], e["wall_us"]), ("before loop %", m["split_pct"]["before consumer loop"],
                                                       e["before consumer loop"]),
              ("ph0 stages %", m["split_pct"]["ph0 stages"], e["ph0 stages"]),
              ("combine %", m["split_pct"]["combine"], e["combine"]),
              ("after exit %", m["split_pct"]["after exit (SM idle)"], e["after exit (SM idle)"]),
              ("tail", m["tail_us"], e["tail_us"]), ("clock", m["clock_GHz"][1], RATIO),
              ("reducer % median", m["reducer waiting_pct"][1], e["reducer"]),
              ("loop sums / stamps", m["loop sums vs stamps"], 1.0),
              ("idle before first stage", m["idle before first stage_us"][1], 21.0),
              ("granularity", m["globaltimer granularity_ns"], 100.0),
              ("splits sum to 100", sum(m["split_pct"].values()), 100.0)]
    for label, got, want in checks:
        good = abs(got - want) <= 1e-6 * max(1.0, abs(want)) + 1e-3
        ok &= good
        print(f"{name:5s} {label:24s} got {got:12.4f} want {want:12.4f} {'ok' if good else 'MISMATCH'}")
ok &= R.launch_metrics(empty) is None
# the whole report on a synthetic npz: 3 repetitions, launches [full, empty, short]
st = np.stack([np.stack([a, empty, b])] * 3)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "tl.npz")
    np.savez_compressed(path, G=G, tokens=16384, reps_kept=3, windows=1, w0_stamps=st,
                        w0_meta=np.array([1, 2, 3, 22310]), w0_launch_routes=np.array([[8185, 8000], [5000, 4800]]),
                        w0_ms=np.array([[4.3, 4.31, 4.29], [4.4, 4.41, 4.39]]), w0_identical=np.array(True))
    buf = io.StringIO()
    with redirect_stdout(buf):
        R.report(path)
    text = buf.getvalue()
for needle in ("launch 0:", "launch 2:", "1 empty launches", "launch 0 against launch 2", "tail (last CTA's",
               "outputs bit-identical: True", "+2.3%"):
    good = needle in text
    ok &= good
    print(f"report contains {needle!r}: {good}")
print("\n".join(text.splitlines()[:14]))
print("SELFTEST", "OK" if ok else "FAILED")
