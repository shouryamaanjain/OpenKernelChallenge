"""What would expert-major route grouping buy the prefill expert kernel? (upper-bound emulation, kernel unchanged)

Run inside okc-serve:
    cd /tmp && PYTHONPATH=/work/serving/wt-next/python python /work/serving/rig/bench/experts_expert_major.py \
        --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy [--busiest] [--windows 6]
Per window of --tokens prompt tokens (one layer, one rank) it times the op in these input arrangements:
  base        the layer's call today: all tokens, grouped by the op, launches of 1024 tokens
  local       only the tokens with a local route (what skipping the empty launches would save)
  virt-major  one "virtual token" per local route (its hidden row duplicated), sorted by expert: every launch holds
              1024 routes of one or two experts
  virt-rr     virtual tokens in blocks of 64 routes of one expert, blocks dealt round-robin over the experts: a
              launch holds up to 16 experts with one full 64-row pass each; hot experts' surplus blocks come last
  virt-rr32   the same with blocks of 32 (two blocks of an expert may share a launch)
The virtual arrangements include the kernel's per-token combine once per route and exclude the row gather (a real
implementation would read rows through an index). They are an emulation: outputs are not comparable with base.
"""

import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096
NONLOCAL = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--busiest", action="store_true")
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

    def op(h, ids, w):
        return E.muse_spark_nvfp4_experts(hidden_states=h, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                          w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

    def no_group(topk_ids, local_start):
        return torch.arange(topk_ids.shape[0], device=topk_ids.device)

    stock_group = E._group_tokens_by_local_experts

    def timed(h, ids, w, grouped):
        E._group_tokens_by_local_experts = stock_group if grouped else no_group
        op(h, ids, w)
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(args.reps):
            t0 = time.perf_counter()
            op(h, ids, w)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        E._group_tokens_by_local_experts = stock_group
        return best

    def virtual(x, g, w, order):
        # order: indices into the flat list of local routes (token, slot)
        tok, slot = np.nonzero(g < L)
        tok, slot = tok[order], slot[order]
        ids = np.full((len(tok), 8), NONLOCAL, dtype=np.int64)
        ids[:, 0] = g[tok, slot]
        wv = np.zeros((len(tok), 8), dtype=np.float32)
        wv[:, 0] = w[tok, slot]
        xv = x.index_select(0, torch.from_numpy(tok).cuda()).contiguous()
        return xv, torch.from_numpy(ids).to("cuda", torch.int32).contiguous(), torch.from_numpy(wv).cuda().contiguous()

    def round_robin_blocks(experts, block):
        # routes sorted by expert, cut into blocks of `block`, blocks dealt round-robin over the experts
        by_e = np.argsort(experts, kind="stable")
        e_sorted = experts[by_e]
        starts = np.searchsorted(e_sorted, np.arange(L))
        ends = np.searchsorted(e_sorted, np.arange(L), side="right")
        blocks = [[by_e[s + i : min(s + i + block, e)] for i in range(0, e - s, block)] for s, e in zip(starts, ends)]
        out = []
        depth = 0
        while any(depth < len(b) for b in blocks):
            out.extend(b[depth] for b in blocks if depth < len(b))
            depth += 1
        return np.concatenate(out) if out else by_e

    routes = np.load(args.routes, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    T = args.tokens
    names = ["base", "local", "virt-major", "virt-rr", "virt-rr32"]
    tot = {n: 0.0 for n in names}
    tot_routes = 0
    with torch.inference_mode():
        print("window layer rank | local routes, tokens with one | " + " | ".join(f"{n} ms (ns/route)" for n in names))
        for wi in range(args.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
            rk = int(np.argmax(counts)) if args.busiest else int(rng.integers(8))
            g = (win - 32 * rk) % 256
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32).contiguous()
            nloc = counts[rk]
            tot_routes += nloc
            has_local = (g < L).any(axis=1)
            keep = torch.from_numpy(np.nonzero(has_local)[0]).cuda()
            res = {"base": timed(x, ids, w, True)}
            res["local"] = timed(x.index_select(0, keep).contiguous(), ids.index_select(0, keep).contiguous(),
                                 w.index_select(0, keep).contiguous(), True)
            w_np = w.cpu().numpy()
            tok, slot = np.nonzero(g < L)
            experts = g[tok, slot]
            for name, order in (
                ("virt-major", np.argsort(experts, kind="stable")),
                ("virt-rr", round_robin_blocks(experts, 64)),
                ("virt-rr32", round_robin_blocks(experts, 32)),
            ):
                xv, iv, wv = virtual(x, g, w_np, order)
                res[name] = timed(xv, iv, wv, False)
                del xv, iv, wv
            for n in names:
                tot[n] += res[n]
            print(f"{wi:5d} {li:5d} {rk:4d} | {nloc:6d} {int(has_local.sum()):6d} | "
                  + " | ".join(f"{res[n] * 1e3:7.3f} ({res[n] * 1e9 / max(nloc, 1):5.1f})" for n in names))
            sys.stdout.flush()
    print("total: " + "  ".join(f"{n} {tot[n] * 1e3:.2f} ms ({tot[n] * 1e9 / tot_routes:.1f} ns/route, x{tot[n] / tot['base']:.3f})"
                                for n in names))


if __name__ == "__main__":
    main()
