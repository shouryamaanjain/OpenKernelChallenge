"""b113: decode expert replicas on the FINAL tree (snap-PL9q12): benefit, cost and net per layer, R = 1..4.

    docker exec okc-serve bash -c 'cd /tmp && PYTHONPATH=/work/serving/snap-PL9q12/python \
        python /work/serving/research/b113/replica_net_bench.py [--requests 1,4,16,32] [--windows 30]'

Adapted from rig/bench/decode_replica_op.py (written for wt-m). Changes:
  * the replica table is the final tree's own `plan_replicas` (muse_spark_expert_replicas.py) on the source rows the
    tree uses: the LAST 8,192 rows of the first lending pass (here: rows [n - 8192, n) of one recorded conversation's
    prompt, n = --pass-rows, default 16,384 = one pipeline part of the rig's passes; the judge's first pass is a
    prompt of the workload), step_rows = 8 (DFlash verify block). The old benches used build_table (most routed
    first, hosts round-robin), which the final tree replaced;
  * the op is the final tree's op (rows8 / rows32 / full builds as `_variant` picks them), weights packed by the
    tree's own `pack_muse_spark_nvfp4_experts` from random NVFP4 codes (time does not depend on values);
  * banks of 32 + 4 rows (the tree's RMAX), TWO banks used alternately inside the graph so a call never finds the
    previous call's experts in L2 (the server runs other layers in between);
  * timing with CUDA events around a graph of --calls calls; variants interleaved in every repetition;
    --rounds independent best-of-reps measurements for the spread;
  * variants per (window, rank) [rank rotated to rank 0, as decode_replica_op.py does]:
        off       replica_table=None (the R = 0 server path: scratch.no_replicas), 32-row bank;
        hand_K    the K-row table's moves applied BY HAND to the ids, replica_table=None (benefit without machinery);
        never_K   a K-row table whose entries are all unrouted experts of the same owners (machinery, no move);
        on_K      the real K-row table (what the judge runs).
    benefit = off - hand, cost = on - hand, net = off - on (all on the slowest of 8 ranks), fixed = never - off.
"""
import argparse
import fcntl
import json
import sys
import time

import numpy as np
import torch

L, G, H, R = 32, 256, 4096, 8
A = "/work/serving/rig/real/analysis/"


def take_lock():
    f = open("/work/.gpu.lock", "w")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            if time.time() - t0 > 600:
                sys.exit("gpu lock busy for 10 min")
            time.sleep(2)


def kernel_moves(win, table):
    """The kernel's rule (replica_moves): one pass in table order; a touched entry moves to its host iff
    D[host] + 1 < D[owner]. Returns {expert: host}, D after."""
    touched = np.zeros(G, dtype=bool)
    touched[np.asarray(win).reshape(-1)] = True
    d = touched.reshape(R, L).sum(1)
    moved = {}
    for e, h, _row in table:
        o = e // L
        if touched[e] and d[h] + 1 < d[o]:
            d[o] -= 1
            d[h] += 1
            moved[e] = h
    return moved, d


def hand_ids(win, rk, moved):
    """Rank rk's ids (rotated to rank 0) with the moves applied by hand: experts it lends become non-local, experts it
    hosts take its lowest idle slot (the kernel's alias choice: untouched or lent)."""
    g = ((win - L * rk) % G).astype(np.int64)
    own = set(np.unique(g[g < L]).tolist())
    out = g.copy()
    lent = {(e - L * rk) % G for e, h in moved.items() if e // L == rk}
    for e, h in moved.items():
        if e // L == rk:
            out[win == e] = 255  # another rank's id
    alias_used = set()
    for e, h in moved.items():
        if h == rk:
            slot = next(s for s in range(L) if (s not in own or s in lent) and s not in alias_used)
            alias_used.add(slot)
            out[win == e] = slot
    return out


def encode(table, rk, n_ints):
    t = np.zeros(n_ints, dtype=np.int32)
    t[0] = len(table)
    for i, (e, h, row) in enumerate(table):
        t[1 + i] = ((e - L * rk) % G) | ((h - rk) % R) << 8 | row << 16
    return t


def never_table(table, win):
    touched = set(np.unique(win).tolist())
    used = set()
    out = []
    for e, h, row in table:
        if e in touched:
            o = e // L
            e = next((c for c in range(L * o, L * o + L) if c not in touched and c not in used), None)
        if e is not None:
            used.add(e)
            out.append((e, h, row))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="1,4,16,32")
    ap.add_argument("--slots", default="1,2,3,4")
    ap.add_argument("--windows", type=int, default=30)
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--conv", type=int, default=0, help="recorded conversation of the table source")
    ap.add_argument("--pass-rows", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--npz", default="", help="per-window per-rank times and touched-entry counts")
    args = ap.parse_args()
    lock = take_lock()  # noqa: F841
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.srt.layers.muse_spark.muse_spark_expert_replicas import plan_replicas

    print("op file:", E.__file__, flush=True)
    slots = [int(s) for s in args.slots.split(",")]
    RM = E.MAX_REPLICA_ROWS
    dev = "cuda"
    torch.manual_seed(args.seed)
    # random NVFP4 experts: codes any byte, block scales in [0.5, 2) (finite E4M3), global scale small
    w13 = torch.randint(0, 256, (L, 2 * H, H // 2), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (L, H, H // 2), dtype=torch.uint8, device=dev)
    s13 = (torch.rand((L, 2 * H, H // 16), device=dev) * 1.5 + 0.5).to(torch.float8_e4m3fn)
    s2 = (torch.rand((L, H, H // 16), device=dev) * 1.5 + 0.5).to(torch.float8_e4m3fn)
    t0 = time.time()
    p13, p2 = E.pack_muse_spark_nvfp4_experts(w13=w13, w13_scale=s13, w2=w2, w2_scale=s2, spare_rows=RM)
    del w13, w2, s13, s2
    p13[L:] = p13[:RM]
    p2[L:] = p2[:RM]
    banks = [(p13, p2), (p13.clone(), p2.clone())]
    gs13 = E.kernel_global_scale(torch.full((L + RM,), 1e-3, device=dev))
    gs2 = E.kernel_global_scale(torch.full((L + RM,), 1e-3, device=dev))
    postw = torch.ones(H, device=dev, dtype=torch.float32)
    torch.cuda.empty_cache()
    print(f"packed 2 banks of {L}+{RM} rows in {time.time() - t0:.0f}s", flush=True)

    dec = np.load(A + "routes_night1.npy", mmap_mode="r")
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    lo, hi = int(bounds[args.conv]), int(bounds[args.conv + 1])
    n = min(args.pass_rows, hi - lo)
    src_lo, src_hi = lo + max(0, n - 8192), lo + n
    print(f"table source: conversation {args.conv} rows [{src_lo - lo}, {src_hi - lo}) of its prompt ({hi - lo} rows)",
          flush=True)
    rng = np.random.default_rng(args.seed)
    plans = {}  # (layer, K) -> [(expert, host, row)]
    plan_s = []

    def plan(li, K):
        if (li, K) not in plans:
            ids = np.asarray(place[src_lo:src_hi, li]).astype(np.int64)
            t = time.perf_counter()
            plans[(li, K)] = plan_replicas(ids, num_ranks=R, rows=K, step_rows=8)
            plan_s.append((K, time.perf_counter() - t))
        return plans[(li, K)]

    results = {}
    with torch.inference_mode():
        for nreq in (int(t) for t in args.requests.split(",")):
            T = nreq * 8
            x = (torch.randn((T, H), device=dev) * 0.5).to(torch.bfloat16).contiguous()
            w = torch.rand((T, 8), device=dev) + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = (torch.arange(8, dtype=torch.int32, device=dev)[None, :] + 40).repeat(T, 1).contiguous()
            ids[:, 0] = torch.arange(T, dtype=torch.int32, device=dev) % L
            tab = torch.zeros(E.REPLICA_TABLE_INTS, dtype=torch.int32, device=dev)

            def call(bank, table):
                b13, b2 = banks[bank]
                if table is None:  # the R = 0 server path: the layer's tables are the bank's first 32 rows
                    return E.muse_spark_nvfp4_experts(
                        hidden_states=x, topk_ids=ids, topk_weights=w, w13=b13[:L], w2=b2[:L], w13_scale=gs13[:L],
                        w2_scale=gs2[:L], post_norm_weight=postw, local_start=0, replica_table=None)
                return E.muse_spark_nvfp4_experts(
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=b13, w2=b2, w13_scale=gs13, w2_scale=gs2,
                    post_norm_weight=postw, local_start=0, replica_table=table)

            graphs = {}
            for name, table in (("plain", None), ("table", tab)):
                call(0, table)
                call(1, table)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for c in range(args.calls):
                        call(c % 2, table)
                graphs[name] = g
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            def once(gname):
                ev0.record()
                graphs[gname].replay()
                ev1.record()
                ev1.synchronize()
                return ev0.elapsed_time(ev1) * 1e3 / args.calls

            wins = []
            for _ in range(args.windows):
                starts = rng.integers(0, dec.shape[0] - 8, size=nreq)
                li = int(rng.integers(1, 61))
                rows = (starts[:, None] + np.arange(8)[None, :]).reshape(-1)
                wins.append((li, np.asarray(dec[np.sort(rows), li, :]).astype(np.int64)))
            names = ["off"] + [f"{v}_{K}" for K in slots for v in ("hand", "never", "on")]
            # per round, per window, per rank, per variant: best time
            tim = np.zeros((args.rounds, len(wins), R, len(names)))
            dmax = {K: [] for K in [0] + slots}
            touched_n = {K: [] for K in slots}
            moved_n = {K: [] for K in slots}
            t_load = time.time()
            for wi, (li, win) in enumerate(wins):
                dmax[0].append(int(np.bincount(np.unique(win) // L, minlength=R).max()))
                per_k = {}
                for K in slots:
                    table = plan(li, K)
                    moved, d = kernel_moves(win, table)
                    tw = set(np.unique(win).tolist())
                    touched_n[K].append(sum(e in tw for e, _, _ in table))
                    dmax[K].append(int(d.max()))
                    moved_n[K].append(len(moved))
                    per_k[K] = (table, moved, never_table(table, win))
                for rk in range(R):
                    g_ids = torch.from_numpy(((win - L * rk) % G).astype(np.int32)).to(dev)
                    var = {"off": ("plain", g_ids, None)}
                    for K in slots:
                        table, moved, nev = per_k[K]
                        var[f"hand_{K}"] = ("plain", torch.from_numpy(hand_ids(win, rk, moved).astype(np.int32)).to(dev),
                                            None)
                        var[f"never_{K}"] = ("table", g_ids, torch.from_numpy(encode(nev, rk, tab.numel())).to(dev))
                        var[f"on_{K}"] = ("table", g_ids, torch.from_numpy(encode(table, rk, tab.numel())).to(dev))
                    for rd in range(args.rounds):
                        best = np.full(len(names), 1e9)
                        for rep in range(args.reps + 1):
                            order = list(range(len(names)))
                            if rep % 2:
                                order.reverse()
                            for j in order:
                                gname, idt, tt = var[names[j]]
                                ids.copy_(idt)
                                if tt is not None:
                                    tab.copy_(tt)
                                v = once(gname)
                                if rep:
                                    best[j] = min(best[j], v)
                        tim[rd, wi, rk] = best
            # per round: mean over windows of the slowest rank, and of the mean rank
            slow = tim.max(axis=2).mean(axis=1)  # [rounds, variants]
            mean = tim.mean(axis=2).mean(axis=1)
            # per window difference stats (pooled over rounds) for sampling error
            res = {"nreq": nreq, "tokens": T, "names": names, "slow_rounds": slow.tolist(), "mean_rounds": mean.tolist(),
                   "dmax": {k: float(np.mean(v)) for k, v in dmax.items()},
                   "moved": {k: float(np.mean(v)) for k, v in moved_n.items()},
                   "seconds": time.time() - t_load}
            j = {nm: i for i, nm in enumerate(names)}
            wslow = tim.max(axis=2)  # [rounds, windows, variants]
            print(f"\nB={nreq} ({T} tokens), {len(wins)} windows x {R} ranks x {args.rounds} rounds, "
                  f"{time.time() - t_load:.0f}s; busiest rank distinct experts K=0: {res['dmax'][0]:.2f}", flush=True)
            print(f"  off: slowest rank {slow[:, j['off']].mean():.2f} us (rounds {np.round(slow[:, j['off']], 2).tolist()}),"
                  f" mean rank {mean[:, j['off']].mean():.2f} us", flush=True)
            res["K"] = {}
            for K in slots:
                o, h, nv, on = j["off"], j[f"hand_{K}"], j[f"never_{K}"], j[f"on_{K}"]
                ben = slow[:, o] - slow[:, h]
                cost = slow[:, on] - slow[:, h]
                net = slow[:, o] - slow[:, on]
                fixed_mean = mean[:, nv] - mean[:, o]
                fixed_slow = slow[:, nv] - slow[:, o]
                # sampling error of net over windows (round-averaged per window)
                dn = (wslow[:, :, o] - wslow[:, :, on]).mean(axis=0)
                se = dn.std(ddof=1) / np.sqrt(len(dn))
                res["K"][K] = {"benefit": ben.tolist(), "cost": cost.tolist(), "net": net.tolist(),
                               "fixed_mean": fixed_mean.tolist(), "fixed_slow": fixed_slow.tolist(), "net_se_windows": se,
                               "on_slow": slow[:, on].tolist(), "hand_slow": slow[:, h].tolist()}
                print(f"  K={K}: busiest distinct {res['dmax'][K]:.2f}, moved/step {res['moved'][K]:.1f} | "
                      f"hand {slow[:, h].mean():.2f} on {slow[:, on].mean():.2f} never {slow[:, nv].mean():.2f} | "
                      f"benefit {ben.mean():+.2f} [{ben.min():+.2f},{ben.max():+.2f}] "
                      f"cost {cost.mean():+.2f} [{cost.min():+.2f},{cost.max():+.2f}] "
                      f"net(off-on) {net.mean():+.2f} [{net.min():+.2f},{net.max():+.2f}] se_win {se:.2f} | "
                      f"fixed(never-off) mean-rank {fixed_mean.mean():+.2f} [{fixed_mean.min():+.2f},{fixed_mean.max():+.2f}]"
                      f" slowest {fixed_slow.mean():+.2f}", flush=True)
            results[nreq] = res
            if args.npz:
                np.savez(args.npz.replace(".npz", f"_b{nreq}.npz"), tim=tim, names=np.array(names),
                         layers=np.array([li for li, _ in wins]),
                         **{f"touched_{K}": np.array(v) for K, v in touched_n.items()},
                         **{f"dmax_{K}": np.array(v) for K, v in dmax.items()})
    if plan_s:
        for K in slots:
            v = [s for k, s in plan_s if k == K]
            print(f"plan_replicas host time K={K}: mean {1e3 * np.mean(v):.1f} ms, max {1e3 * np.max(v):.1f} ms "
                  f"({len(v)} layers)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
