"""CPU emulation of wt-b's three layout kernels (route_counts / route_starts / route_rows, snapshot in base/),
step for step with the block barriers as phase boundaries, compared with the reference layout of
research/b22/layout_ref.py. Small MAXM and few threads stress run boundaries. Run: python3 -I route_kernels_emul.py"""
import importlib.util
import pathlib
import sys

import numpy as np

ref_path = pathlib.Path(__file__).resolve().parent.parent / "b22" / "layout_ref.py"
spec = importlib.util.spec_from_file_location("layout_ref", ref_path)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

CSLOTS = 8


def emulate(cnt, MAXM, threads, garbage=12345):
    T = len(cnt)
    G = MAXM - (CSLOTS - 1)  # LAUNCH_FILL
    L = (T * CSLOTS + G - 1) // G  # RouteTable::launches
    token_rows = np.full(T, garbage, dtype=np.int64)
    launch_tokens = np.full(L + 1, garbage, dtype=np.int64)
    launch_base = np.full(L, garbage, dtype=np.int64)
    # kernel 1: counts
    token_rows[:] = cnt
    # kernel 2, phase A (before the first __syncthreads): fill, run sums, warp prefix
    run = (T + threads - 1) // threads
    t0 = np.minimum(np.arange(threads) * run, T)
    t1 = np.minimum(t0 + run, T)
    for l in range(L + 1):
        launch_tokens[l] = T
    routes = np.array([token_rows[a:b].sum() for a, b in zip(t0, t1)], dtype=np.int64)
    before = np.concatenate([[0], np.cumsum(routes)[:-1]])  # exclusive prefix over threads (warp + smem sums)
    # phase B (after barrier 1, before barrier 2): launch_prev from token t0 - 1 (still a count), openers
    for i in range(threads):
        a, b = t0[i], t1[i]
        launch_prev = (before[i] - token_rows[a - 1]) // G if (a > 0 and a < b) else -1
        start = before[i]
        for t in range(a, b):
            launch = start // G
            if launch != launch_prev:
                launch_tokens[launch] = t
                launch_base[launch] = start
            launch_prev = launch
            start += token_rows[t]
    # phase C (after barrier 2): rewrite token_rows (reads launch_base written by any thread in phase B)
    new_rows = token_rows.copy()
    for i in range(threads):
        start = before[i]
        for t in range(t0[i], t1[i]):
            launch, n = start // G, token_rows[t]
            new_rows[t] = (launch * MAXM + (start - launch_base[launch])) | (n << 24)
            start += n
    token_rows = new_rows
    return token_rows, launch_tokens, L


def main():
    rng = np.random.default_rng(7)
    bad = 0
    n = 0
    for MAXM in (16, 24, 8192):
        G = MAXM - 7
        for threads in (1, 2, 3, 8, 32, 1024):
            cases = [[0] * 5, [8] * 50, [0] * 40 + [3], [1] * (2 * G) + [0] * 4, [8, 0] * 37]
            for _ in range(60):
                T = int(rng.integers(1, 3000 if MAXM == 8192 else 300))
                p = rng.random()
                cases.append(list(np.where(rng.random(T) < p, rng.integers(0, 9, T), 0)))
            if MAXM == 8192:
                cases += [[8] * 2048, [8] * 1025, [1] * 8185 + [8] + [0] * 3, [0] * 1500]
            for cnt in cases:
                n += 1
                rows, lt, L = emulate(cnt, MAXM, threads)
                lay = ref.layout(cnt, MAXM, ref.l_impl(len(cnt), G))
                exp_rows = lay["P"] | (np.asarray(cnt, dtype=np.int64) << 24)
                if L != lay["L"] or not np.array_equal(rows, exp_rows) or not np.array_equal(lt, lay["t_first"]):
                    bad += 1
                    if bad < 10:
                        print("MISMATCH", MAXM, threads, cnt[:20], len(cnt))
    # RouteTable::ints against the Python _route_table_ints
    for T in list(range(1, 5000, 7)) + [16384, 131072]:
        L = (T * 8 + 8185 - 1) // 8185
        k = 3 * L * 8192 + T + (L + 1) + L
        py = 3 * (-(-T * 8 // 8185)) * 8192 + T + 2 * (-(-T * 8 // 8185)) + 1
        if k != py:
            bad += 1
            print("ints mismatch", T, k, py)
    print(f"{n} layout cases emulated; RESULT:", "ALL MATCH" if bad == 0 else f"{bad} MISMATCHES")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
