"""CPU only (numpy): launch-level geometry B (passes of 80-128 tokens for experts with > 64 routes in a launch).
Reproduces the op's grouping (32-bit local-expert mask, lowest id most significant, descending stable argsort)
and launches of L tokens, for T-token windows on the busiest and on every rank of sampled layers."""
import argparse, math, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("routes"); ap.add_argument("--bounds", default=None)
ap.add_argument("--tokens", type=int, default=16384); ap.add_argument("--launch", type=int, default=1024)
ap.add_argument("--windows", type=int, default=6); ap.add_argument("--layers", default="1,9,17,25,33,41,49,57")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
R = np.load(a.routes, mmap_mode="r")
T, L = a.tokens, a.launch
layers = [int(v) for v in a.layers.split(",")]
r16 = lambda x: -(-x // 16) * 16
# Stage cycles (H100 replica, ring + DRAM weights): today's geometry by N (N64 measured 1383; N16/32/48 scaled by the
# kernel's H200 W-unit cost table WC16..WC64 = 152/182/208/244); geometry B (N128 1088, N96 920 measured; N112 from the
# static-data ratio 925/1025.8; N80 extrapolated).
C_TODAY = {16: 1383 * 152 / 244, 32: 1383 * 182 / 244, 48: 1383 * 208 / 244, 64: 1383.0}
C_B = {80: 820.0, 96: 920.0, 112: 1088 * 925 / 1025.8, 128: 1088.0}
WMIN = 9

def passes_today(n):
    if n < WMIN: return []
    P = -(-n // 64); return [r16(-(-n // P))] * P

def passes_new(n):
    if n <= 64: return [("old", N) for N in passes_today(n)]
    P = -(-n // 128); return [("B", r16(-(-n // P)))] * P

rng = np.random.default_rng(a.seed)
if a.bounds:
    b = np.load(a.bounds); spans = [(b[i], b[i + 1]) for i in range(len(b) - 1) if b[i + 1] - b[i] >= T]
stats = {"busiest": [], "all": []}
for w in range(a.windows):
    if a.bounds:
        lo, hi = spans[rng.integers(len(spans))]; s = int(rng.integers(lo, hi - T + 1))
    else:
        s = int(rng.integers(0, R.shape[0] - T))
    win = np.asarray(R[s:s + T]).astype(np.int64)
    for li in layers:
        ranks = []
        for rk in range(8):
            loc = win[:, li, :] - 32 * rk
            isl = (loc >= 0) & (loc < 32)
            key = np.zeros(T, dtype=np.int64)
            rows, cols = np.nonzero(isl)
            np.bitwise_or.at(key, rows, (np.int64(1) << (31 - loc[rows, cols])))
            order = np.argsort(-key, kind="stable")
            ns = []
            for i in range(0, T, L):
                l2 = loc[order[i:i + L]]
                ns.append(np.bincount(l2[(l2 >= 0) & (l2 < 32)], minlength=32))
            ranks.append((int(isl.sum()), np.array(ns)))
        busiest = max(range(8), key=lambda r: ranks[r][0])
        for rk in range(8):
            rec = ranks[rk]
            stats["all"].append(rec)
            if rk == busiest: stats["busiest"].append(rec)

def summarize(recs):
    n_all = np.concatenate([r[1].ravel() for r in recs]); n_all = n_all[n_all > 0]
    routes = n_all.sum()
    out = {"cases": len(recs), "routes_per_case": float(np.mean([r[0] for r in recs])),
           "share_routes_n<=8 (A path)": float(n_all[n_all < WMIN].sum() / routes),
           "share_routes_9-64": float(n_all[(n_all >= WMIN) & (n_all <= 64)].sum() / routes),
           "share_routes_65-128": float(n_all[(n_all > 64) & (n_all <= 128)].sum() / routes),
           "share_routes_>128": float(n_all[n_all > 128].sum() / routes)}
    pt = {16: 0, 32: 0, 48: 0, 64: 0}; pn = {}
    cyc_t = cyc_n = 0.0; cyc_t_moved = 0.0
    st_t = st_n = 0; un_t = un_n = 0
    for n in n_all:
        n = int(n)
        for N in passes_today(n):
            pt[N] += 1; cyc_t += 1536 * C_TODAY[N]; st_t += 1536; un_t += 48
            if n > 64: cyc_t_moved += 1536 * C_TODAY[N]
        for g, N in passes_new(n):
            pn[(g, N)] = pn.get((g, N), 0) + 1
            cyc_n += (1536 * C_TODAY[N]) if g == "old" else (3072 * C_B[N])
            st_n += 1536 if g == "old" else 3072; un_n += 48 if g == "old" else 96
    out["passes_today"] = {k: v for k, v in pt.items()}
    out["passes_new"] = {f"{g}{N}": v for (g, N), v in sorted(pn.items())}
    out["A_path_expert_launches"] = int((n_all < WMIN).sum())
    out["loop_cycles_ratio_new/today"] = cyc_n / cyc_t
    out["share_of_loop_cycles_in_moved_experts"] = cyc_t_moved / cyc_t
    out["loop_cycles_today_per_route"] = cyc_t / routes / 132  # per CTA cycles per route
    out["loop_cycles_saved_per_route"] = (cyc_t - cyc_n) / routes / 132
    out["stages_per_route_today_new"] = [st_t / routes, st_n / routes]
    out["units_per_route_today_new"] = [un_t / routes, un_n / routes]
    return out

res = {k: summarize(v) for k, v in stats.items()}
res["config"] = {"routes": a.routes, "tokens": T, "launch": L, "windows": a.windows, "layers": layers}
print(json.dumps(res, indent=1))
