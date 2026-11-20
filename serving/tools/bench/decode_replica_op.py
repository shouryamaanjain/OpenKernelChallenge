"""Decode replicas through the real op (rig-only, single GPU): the expert op per rank and verify step, table off / on.

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/decode_replica_op.py [--slots 2] [--requests 1,4]
A verify step of B requests = B blocks of 8 consecutive generated tokens of the recording (one layer). The table:
the layer's most popular experts by the first --rows prompt rows of one other conversation, hosts round-robin
(analysis/decode_replica_rule.py). Timing as in decode_replica_bench.py: the op captured --calls times in a CUDA
graph on a bank of 32 dummy experts + 4 more rows, each rank's routing in turn with the ids and the table rotated
so that the rank is rank 0 (the moves do not depend on the labels); best of --reps, the three variants interleaved:
  off    the empty table;
  never  the same table with every routed entry replaced by an unrouted expert of the same owner (the start-up
         code runs its masks, nothing moves);
  on     the table.
A layer waits for its slowest rank. A tree without replicas (no REPLICA_TABLE_INTS) runs `off` only, on 32 rows:
alternate the two trees to compare their `off`.
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
sys.path.insert(0, "/work/serving/rig/analysis")
import moe_bench as B  # noqa: E402
from decode_replica_rule import assign_reference, build_table  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
A = "/work/serving/rig/real/analysis/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--requests", default="1,4")
    ap.add_argument("--windows", type=int, default=30)
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

    replicas = hasattr(E, "REPLICA_TABLE_INTS")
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
    if replicas:
        w13p, w2p = torch.cat([w13p, w13p[4:8]]).contiguous(), torch.cat([w2p, w2p[4:8]]).contiguous()
        s13, s2 = torch.cat([s13, s13[4:8]]).contiguous(), torch.cat([s2, s2[4:8]]).contiguous()
    torch.cuda.empty_cache()

    dec = np.load(A + "routes_night1.npy", mmap_mode="r")
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    lo = int(np.load(A + "routes_long_place1.bounds.npy")[0])
    rng = np.random.default_rng(args.seed)
    print(f"tree with replicas: {replicas}; {args.slots} replica rows per rank; table from the first {args.rows} "
          f"prompt rows of one other conversation")
    with torch.inference_mode():
        for nreq in (int(t) for t in args.requests.split(",")):
            T = nreq * 8
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = (torch.arange(8, dtype=torch.int32, device="cuda")[None, :] + 40).repeat(T, 1).contiguous()
            ids[:, 0] = torch.arange(T, dtype=torch.int32, device="cuda") % L
            tab = torch.zeros(E.REPLICA_TABLE_INTS if replicas else 1, dtype=torch.int32, device="cuda")
            extra = {"replica_table": tab} if replicas else {}

            def call():
                return E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                                  w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0,
                                                  **extra)

            call()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.calls):
                    call()

            def once():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                graph.replay()
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) / args.calls * 1e6

            def encode(table, rk):
                t = np.zeros(tab.numel(), dtype=np.int32)
                t[0] = len(table)
                hosted = [0] * R
                for i, (e, h) in enumerate(table):
                    t[1 + i] = ((e - L * rk) % G) | ((h - rk) % R) << 8 | (L + hosted[h]) << 16
                    hosted[h] += 1
                return torch.from_numpy(t).cuda()

            res = {k: ([], []) for k in ("off", "never", "on")}  # per window: slowest rank, mean rank
            moved_n, d_off, d_on = [], [], []
            tables = {}
            for _ in range(args.windows):
                starts = rng.integers(0, dec.shape[0] - 8, size=nreq)
                li = int(rng.integers(1, 61))
                rows = (starts[:, None] + np.arange(8)[None, :]).reshape(-1)
                win = np.asarray(dec[np.sort(rows), li, :]).astype(np.int64)
                if li not in tables:
                    tables[li] = build_table(np.bincount(
                        np.asarray(place[lo : lo + args.rows, li]).reshape(-1).astype(np.int64), minlength=G), args.slots)
                table = tables[li]
                touched = set(np.unique(win).tolist())
                never = []
                for e, h in table:
                    if e in touched:
                        e = next((c for c in range(L * (e // L), L * (e // L) + L)
                                  if c not in touched and all(c != n[0] for n in never)), None)
                    if e is not None:  # (a rank with all its experts routed: the entry is dropped)
                        never.append((e, h))
                moved, d = assign_reference(win, table)
                moved_n.append(len(moved))
                d_off.append(np.bincount(np.unique(win) // L, minlength=R).max())
                d_on.append(d.max())
                per = {k: [] for k in res}
                for rk in range(R):
                    ids.copy_(torch.from_numpy((win - L * rk) % G).to(device="cuda", dtype=torch.int32))
                    variants = {"off": None}
                    if replicas:
                        variants.update(never=encode(never, rk), on=encode(table, rk))
                    best = {k: 1e9 for k in variants}
                    for rep in range(args.reps + 1):
                        for k, t in variants.items():
                            if replicas:
                                tab.zero_() if t is None else tab.copy_(t)
                            v = once()
                            if rep:
                                best[k] = min(best[k], v)
                    for k, v in best.items():
                        per[k].append(v)
                for k, v in per.items():
                    if v:
                        res[k][0].append(max(v))
                        res[k][1].append(float(np.mean(v)))
            line = f"B={nreq:2d} ({T:3d} tokens): largest per-rank experts {np.mean(d_off):.2f} -> {np.mean(d_on):.2f}, " \
                   f"{np.mean(moved_n):.1f} moved per step"
            for k, (mx, mn) in res.items():
                if mx:
                    line += f" | {k}: slowest rank {np.mean(mx):.2f} us, mean rank {np.mean(mn):.2f} us"
            if res["on"][0]:
                line += (f" | on - off: slowest {np.mean(res['on'][0]) - np.mean(res['off'][0]):+.2f} us "
                         f"(x{np.mean(res['on'][0]) / np.mean(res['off'][0]):.3f}), never - off: mean rank "
                         f"{np.mean(res['never'][1]) - np.mean(res['off'][1]):+.2f} us")
            print(line, flush=True)


if __name__ == "__main__":
    main()
