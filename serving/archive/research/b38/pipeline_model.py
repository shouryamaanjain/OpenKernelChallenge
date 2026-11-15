"""Batch 38: per-layer time of the SP attention collectives + GEMMs, unsplit and pipelined in P parts. CPU only.

Two streams: the side stream runs the P sub-collectives back to back; the main stream runs the P sub-GEMMs.
qkv  (all-gather then GEMM): GEMM b starts when sub-all-gather b and GEMM b-1 are done.
o_proj (GEMM then reduce-scatter): sub-reduce-scatter b starts when GEMM b and reduce-scatter b-1 are done.
While both streams are busy, the GEMM runs alpha x slower (SMs held by NCCL's CTAs, wave quantization) and the
collective beta x slower (HBM / SM scheduling contention).

Collective time of a call moving S bytes in total (input of the reduce-scatter, output of the all-gather) on 8 ranks:
S * 7/8 / busbw(S). busbw by call size (GB/s; E, anchored to what was read, see b38/nccl.md):
  256 MiB 350, 128 MiB 340, 64 MiB 320, 32 MiB 290, 16 MiB 250.
GEMM side (ms; M = the coordinator's H100 measurements at P = 4, E = interpolated):
  qkv    P1 0.792 (M), P2 0.904 (E), P4 0.919 (M, incl. the 0.10 ms rank-major copy), P8 0.952 (E)
  o_proj P1 0.408 (M), P2 0.468 (E), P4 0.515 (M), P8 0.600 (E)
Run: python3 -I pipeline_model.py
"""
import itertools

MIB = 1 << 20
BUSBW = {256: 350.0, 128: 340.0, 64: 320.0, 32: 290.0, 16: 250.0}  # GB/s by call size in MiB
GEMM = {"qkv": {1: 0.792, 2: 0.904, 4: 0.919, 8: 0.952}, "o_proj": {1: 0.408, 2: 0.468, 4: 0.515, 8: 0.600}}
TOTAL_MIB = 256


def coll_ms(size_mib: float) -> float:
    bw = BUSBW[int(size_mib)]
    return size_mib * MIB * 7 / 8 / (bw * 1e9) * 1e3


def simulate(gemm_first: bool, parts: int, gemm_total: float, alpha: float, beta: float) -> float:
    """Event simulation of the two streams; returns the time until both are done (ms)."""
    g_work = [gemm_total / parts] * parts  # ms of work at full speed
    c_work = [coll_ms(TOTAL_MIB / parts)] * parts
    t, gi, ci = 0.0, 0, 0
    g_left, c_left = None, None  # remaining work of the running op on each stream
    g_done = [None] * parts
    c_done = [None] * parts
    while gi < parts or ci < parts or g_left is not None or c_left is not None:
        # start ops whose dependencies are met
        if g_left is None and gi < parts:
            ready = (c_done[gi] is not None) if not gemm_first else True
            if ready:
                g_left = g_work[gi]
        if c_left is None and ci < parts:
            ready = True if not gemm_first else (g_done[ci] is not None)
            if ready:
                c_left = c_work[ci]
        both = g_left is not None and c_left is not None
        g_rate = 1.0 / (alpha if both else 1.0)
        c_rate = 1.0 / (beta if both else 1.0)
        steps = []
        if g_left is not None:
            steps.append(g_left / g_rate)
        if c_left is not None:
            steps.append(c_left / c_rate)
        dt = min(steps)
        t += dt
        if g_left is not None:
            g_left -= dt * g_rate
            if g_left <= 1e-12:
                g_done[gi] = t
                gi += 1
                g_left = None
        if c_left is not None:
            c_left -= dt * c_rate
            if c_left <= 1e-12:
                c_done[ci] = t
                ci += 1
                c_left = None
    return t


def main():
    print("collective per call (ms): " + ", ".join(f"{s} MiB {coll_ms(s):.3f}" for s in (256, 128, 64, 32)))
    print(f"{'alpha':>5} {'beta':>4} | {'qkv P1':>7} {'P2':>6} {'P4':>6} {'P8':>6} | {'o_proj P1':>9} {'P2':>6} {'P4':>6} "
          f"{'P8':>6} | {'layer P1':>8} {'P2':>6} {'P4':>6} {'P8':>6} | chunk saving P2 / P4 / P8 (ms, 62 layers)")
    for alpha, beta in itertools.product((1.0, 1.2, 1.4, 1.7), (1.0, 1.1)):
        q = {p: simulate(False, p, GEMM["qkv"][p], alpha, beta) if p > 1 else GEMM["qkv"][1] + coll_ms(256)
             for p in (1, 2, 4, 8)}
        o = {p: simulate(True, p, GEMM["o_proj"][p], alpha, beta) if p > 1 else GEMM["o_proj"][1] + coll_ms(256)
             for p in (1, 2, 4, 8)}
        lay = {p: q[p] + o[p] for p in q}
        print(f"{alpha:5.1f} {beta:4.1f} | {q[1]:7.3f} {q[2]:6.3f} {q[4]:6.3f} {q[8]:6.3f} | {o[1]:9.3f} {o[2]:6.3f} "
              f"{o[4]:6.3f} {o[8]:6.3f} | {lay[1]:8.3f} {lay[2]:6.3f} {lay[4]:6.3f} {lay[8]:6.3f} | "
              + " / ".join(f"{62 * (lay[1] - lay[p]):.0f}" for p in (2, 4, 8)))


if __name__ == "__main__":
    main()
