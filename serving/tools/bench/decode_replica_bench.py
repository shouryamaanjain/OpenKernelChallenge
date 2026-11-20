"""Decode: what would hot-expert replicas with a per-step assignment save in the expert op? (rig-only, single GPU)

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/decode_replica_bench.py [--slots 4]
A verify step of B requests = B blocks of 8 consecutive generated tokens of the recording (one layer). Every rank
holds --slots replicas of other ranks' experts: the layer's most popular experts by the routing of ONE other
conversation's first 16,384 prompt tokens (what a server has seen after its first chunk), hosts dealt round-robin.
Per step a touched replicated expert moves to its host when that lowers the larger of the two ranks' costs
(cost = distinct experts, or the fitted  b * distinct + c * routes), most loaded owner first; a host needs an
untouched local slot per expert it takes (the kernel has 32 slots: the replica would run through an idle one).
Timing as in experts_decode_real.py: the op captured 16 times in a CUDA graph, each rank's routing in turn, on one
table of 32 dummy experts (time does not depend on which weights a slot holds). A layer waits for its slowest rank.
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
A = "/work/serving/rig/real/analysis/"


def host_map(pop, K):
    host = np.full(G, -1)
    free = [K] * R
    nxt = 0
    for e in np.argsort(-pop, kind="stable"):
        if sum(free) == 0:
            break
        for _ in range(R):
            h = nxt % R
            nxt += 1
            if free[h] and h != e // L:
                host[e] = h
                free[h] -= 1
                break
    return host


def assign(win, host, b, c):
    """Experts that move to their host: {expert: host}. win [T, 8] global ids."""
    ids, counts = np.unique(win, return_counts=True)
    routes = dict(zip(ids.tolist(), counts.tolist()))
    d = np.bincount(ids // L, minlength=R).astype(float)
    r = np.bincount(win.reshape(-1) // L, minlength=R).astype(float)
    idle = L - np.bincount(ids // L, minlength=R)
    cost = b * d + c * r
    cand = [e for e in ids.tolist() if host[e] >= 0]
    moved = {}
    changed = True
    while changed:
        changed = False
        cand.sort(key=lambda e: -cost[e // L])
        for e in cand:
            o, h = e // L, int(host[e])
            step = b + c * routes[e]
            if idle[h] > 0 and max(cost[o] - step, cost[h] + step) < max(cost[o], cost[h]) - 1e-9:
                cost[o] -= step
                cost[h] += step
                idle[h] -= 1
                moved[e] = h
                cand.remove(e)
                changed = True
                break
    return moved


def rank_ids(win, rk, moved):
    """Rank rk's ids after the assignment: experts it gave away become non-local, experts it hosts take idle slots."""
    g = (win - L * rk) % G
    own_touched = set(np.unique(g[g < L]).tolist())
    out = g.copy()
    free = [s for s in range(L) if s not in own_touched]
    for e, h in moved.items():
        if e // L == rk:
            out[win == e] = G + (e - L * rk) % G  # distinct, non-local
        elif h == rk:
            out[win == e] = free.pop(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--requests", default="1,4,16,32")
    ap.add_argument("--windows", type=int, default=30)
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, args.seed)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
        w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
    s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    torch.cuda.empty_cache()

    dec = np.load(A + "routes_night1.npy", mmap_mode="r")
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    lo = int(np.load(A + "routes_long_place1.bounds.npy")[0])
    rng = np.random.default_rng(args.seed)
    print(f"{args.slots} replica slots per rank and layer; popularity: first 16,384 prompt tokens of one other conversation")
    with torch.inference_mode():
        for nreq in (int(t) for t in args.requests.split(",")):
            T = nreq * 8
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = (torch.arange(8, dtype=torch.int32, device="cuda")[None, :] + 40).repeat(T, 1).contiguous()
            ids[:, 0] = torch.arange(T, dtype=torch.int32, device="cuda") % L

            def call():
                return E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                                  w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

            call()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.calls):
                    call()

            def timed(g):
                ids.copy_(torch.from_numpy(g).to(device="cuda", dtype=torch.int32))
                best = 1e9
                for rep in range(args.reps + 1):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    graph.replay()
                    torch.cuda.synchronize()
                    if rep:
                        best = min(best, (time.perf_counter() - t0) / args.calls)
                return best * 1e6

            wins = []
            for _ in range(args.windows):
                starts = rng.integers(0, dec.shape[0] - 8, size=nreq)
                li = int(rng.integers(1, 61))
                rows = (starts[:, None] + np.arange(8)[None, :]).reshape(-1)
                win = np.asarray(dec[np.sort(rows), li, :]).astype(np.int64)
                # a token's ids stay distinct; blocks that overlap in the recording are fine
                wins.append((li, win))
            # base times and the cost fit
            ds, rs, ts, base_max, base_mean = [], [], [], [], []
            for li, win in wins:
                t_r = []
                for rk in range(R):
                    g = (win - L * rk) % G
                    local = g[g < L]
                    t = timed(g)
                    ds.append(len(np.unique(local)))
                    rs.append(local.size)
                    ts.append(t)
                    t_r.append(t)
                base_max.append(max(t_r))
                base_mean.append(np.mean(t_r))
            X = np.stack([np.ones(len(ds)), np.array(ds, float), np.array(rs, float)], axis=1)
            (a, b, c), *_ = np.linalg.lstsq(X, np.array(ts), rcond=None)
            line = (f"B={nreq:2d} ({T:3d} tokens): fit {a:.1f} + {b:.2f} us per distinct expert + {c:.3f} us per route | "
                    f"slowest rank {np.mean(base_max):.1f} us, mean rank {np.mean(base_mean):.1f} us")
            pops = {}
            for name, (pb, pc) in (("count rule", (1.0, 0.0)), ("fitted-cost rule", (max(b, 1e-3), max(c, 0.0)))):
                new_max, moved_n, skipped = [], [], 0
                for li, win in wins:
                    if li not in pops:
                        pops[li] = host_map(np.bincount(
                            np.asarray(place[lo : lo + 16384, li]).reshape(-1).astype(np.int64), minlength=G), args.slots)
                    moved = assign(win, pops[li], pb, pc)
                    moved_n.append(len(moved))
                    new_max.append(max(timed(rank_ids(win, rk, moved)) for rk in range(R)))
                line += (f" | {name}: slowest {np.mean(new_max):.1f} us (-{np.mean(base_max) - np.mean(new_max):.1f} us, "
                         f"x{np.mean(new_max) / np.mean(base_max):.3f}), {np.mean(moved_n):.1f} experts moved per step")
            print(line, flush=True)


if __name__ == "__main__":
    main()
