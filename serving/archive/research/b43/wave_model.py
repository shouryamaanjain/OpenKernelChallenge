"""Batch 43 job 2: does a wave-quantization model reproduce the GEMM-under-held-SMs slowdowns, and what do the
measured factors themselves say about sub-block sizes for the pipelined qkv GEMM.

    python3 -I wave_model.py

Part 1 (model test). Tiles from the nvjet names in rig/prof/pf1.sqlite (TP1 rank shapes): qkv at 16,384 rows
`nvjet_sm90_tst_192x192_64x4_2x1_..._coopB_TNN`, at 8,738 rows `..._256x128_64x4_1x2_h_bz_coopA_TNT`; o_proj
192x192 at 16,384 and 8,738 rows; grid (2, 66) = 132 persistent CTAs, 384 threads, 168 registers (64,512 of the
65,536 per SM, so a held SM cannot host a GEMM CTA). Two textbook schedulers are tested:
  dynamic: waves = ceil(tiles / (132 - k)) against ceil(tiles / 132)
  static:  132 fixed shares; the CTAs that cannot start wait for a running CTA to finish its share
Part 2 (no model). Pipeline arithmetic for the qkv side from the measured factors only: back-to-back sub-gathers on
the side stream (research/b38/nccl.md: t = 0.0217 ms + 0.002536 ms/MiB, 16 KiB per row), sub-GEMMs on the main stream,
each progressing at 1/s(rows) while a gather runs (s from the 16-block column of rig/RESEARCH_LOG.md) and at full
speed otherwise; GEMM time alone interpolated from the measured 2,048 / 4,096 / 8,192 / 16,384-row times.
"""
import itertools
import math

MEASURED = {  # (gemm, rows) -> (alone ms, slowdown at 8 / 16 / 24 / 32 held blocks)
    ("qkv", 16384): (0.788, (1.21, 1.29, 1.29, 1.37)),
    ("qkv", 8192): (0.403, (1.45, 1.44, 1.43, 1.61)),
    ("qkv", 4096): (0.214, (1.85, 1.85, 1.86, 1.84)),
    ("qkv", 2048): (0.120, (1.85, 1.85, 1.85, 1.85)),
    ("o_proj", 16384): (0.404, (1.13, 1.22, 1.22, 1.36)),
    ("o_proj", 8192): (0.218, (1.24, 1.37, 1.33, 1.44)),
    ("o_proj", 4096): (0.122, (1.36, 1.43, 1.43, 1.50)),
    ("o_proj", 2048): (0.075, (1.57, 1.54, 1.56, 1.67)),
}
N = {"qkv": 2304, "o_proj": 8192}
TILES = {"192x192": (192, 192), "256x128": (256, 128)}
SM = 132


def tiles(rows, gemm, tile):
    bm, bn = TILES[tile]
    return math.ceil(rows / bm) * math.ceil(N[gemm] / bn)


def dynamic(t, k):
    return math.ceil(t / (SM - k)) / math.ceil(t / SM)


def static(t, k):
    share = [t // SM + (1 if i < t % SM else 0) for i in range(SM)]
    running, waiting = share[: SM - k], share[SM - k:]
    finish = sorted(running)
    end = max(running)
    for i, w in enumerate(waiting):  # each waiting CTA takes the i-th earliest free SM
        end = max(end, finish[i] + w)
    return end / max(share)


def part1():
    print("Part 1: predicted / measured slowdown at 8, 16, 24, 32 held SMs")
    worst = 0.0
    for (gemm, rows), (_, meas) in MEASURED.items():
        best_row = 9.0
        for tile in TILES:
            t = tiles(rows, gemm, tile)
            dyn = [dynamic(t, k) for k in (8, 16, 24, 32)]
            sta = [static(t, k) for k in (8, 16, 24, 32)]
            err_d = max(abs(a - b) for a, b in zip(dyn, meas))
            err_s = max(abs(a - b) for a, b in zip(sta, meas))
            print(f"  {gemm:6s} {rows:5d} tile {tile} ({t:4d} tiles, {t / SM:5.2f} per CTA): measured "
                  f"{' '.join(f'{m:.2f}' for m in meas)} | dynamic {' '.join(f'{d:.2f}' for d in dyn)} "
                  f"(max err {err_d:.2f}) | static {' '.join(f'{s:.2f}' for s in sta)} (max err {err_s:.2f})")
            best_row = min(best_row, err_d, err_s)
        worst = max(worst, best_row)
        print(f"    -> best of both tiles and both schedulers for {gemm} {rows}: max error {best_row:.2f}")
    print(f"  even choosing the best tile and scheduler per row separately, one row misses by {worst:.2f}; "
          "no single scheduler fits all rows, and neither reproduces the near-independence from the held count: "
          + ("the model does NOT reproduce the measurements" if worst > 0.1 else "fits"))


def interp(x, pts):
    pts = sorted(pts)
    if x <= pts[0][0]:
        return pts[0][1] * x / pts[0][0] if pts[0][0] else pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1] * x / pts[-1][0]


ALONE = [(r, MEASURED[("qkv", r)][0]) for r in (2048, 4096, 8192, 16384)]
SLOW = [(r, MEASURED[("qkv", r)][1][1]) for r in (2048, 4096, 8192, 16384)]


def gather_ms(rows):
    return 0.0217 + 0.002536 * rows / 64  # rows * 16 KiB = rows / 64 MiB


def pipeline(parts):
    """qkv side: sub-gathers back to back on the side stream, sub-GEMM p after gather p and GEMM p-1."""
    g_end, t = [], 0.0
    for r in parts:
        t += gather_ms(r)
        g_end.append(t)
    clock = 0.0
    for p, r in enumerate(parts):
        clock = max(clock, g_end[p])
        work = interp(r, ALONE)  # ms of alone-speed work
        s = interp(r, SLOW)
        while work > 1e-12:
            busy_until = max((e for e in g_end if e > clock), default=None)  # a gather is running until here
            if busy_until is None:
                clock += work
                work = 0.0
            else:
                step = min(work * s, busy_until - clock)
                clock += step
                work -= step / s
    return clock


def part2():
    print("Part 2 (measured factors only): qkv-side time for 16,384 rows (unsplit = gather + GEMM)")
    print(f"  unsplit: {gather_ms(16384) + 0.788:.3f} ms")
    rows_unit = 1024
    results = []
    for p in (1, 2, 3, 4):
        for split in itertools.product(range(1, 16), repeat=p):
            if sum(split) != 16:
                continue
            parts = [s * rows_unit for s in split]
            results.append((pipeline(parts), parts))
    for label, parts in (("4 equal", [4096] * 4), ("2 equal", [8192] * 2)):
        print(f"  {label:10s} {parts}: {pipeline(parts):.3f} ms")
    results.sort()
    for t, parts in results[:6]:
        print(f"  best uneven {parts}: {t:.3f} ms")


if __name__ == "__main__":
    part1()
    part2()
