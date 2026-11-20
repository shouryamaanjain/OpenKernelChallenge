"""Our kernel-track persistent MoE kernel vs SGLang's Marlin path: same weights, real routing.

Run inside the okc-serve container (stock tree, so the Marlin block size can be forced):
    python /work/serving/rig/bench/moe_own_kernel.py --routes /work/serving/rig/real/analysis/routes_night1.npy
One EP8 rank (32 local experts of 256, 4096 wide). For B requests x K consecutive recorded tokens:
  marlin   SGLang `_forward_marlin` with 16-row blocks (what patch 1 picks; 32-row from 512 tokens);
  own      pre-norm + `_own_kernel_fn` of rig/kt/moe_v341.py (our persistent kernel only, no
           third-party W path, no bs-1 kernel), weights repacked from the same NVFP4 tensors.
Both run as CUDA graphs with a cold L2. Accuracy: relative L2 error of each against a float64
reference built from the dequantized weights, and of one against the other.
"""

import argparse
import importlib.util
import random
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
sys.path.insert(0, "/work/serving/rig/kt")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096


def load_kt(path):
    spec = importlib.util.spec_from_file_location("kt_moe", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kt_moe"] = mod
    spec.loader.exec_module(mod)
    return mod


def reference(h, wts, ids, raw, postw, eps):
    """float64, no intermediate rounding: sum over local routes of w * rmsnorm(postw * y)."""
    from nvfp4 import dequantize

    out = torch.zeros(h.shape, dtype=torch.float64, device=h.device)
    x = h.double()
    for e in torch.unique(ids).tolist():
        if not 0 <= e < L:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = dequantize(raw["w13"][e], raw["w13_sf"][e], raw["w13_gs"][e]).double()
        w2 = dequantize(raw["w2"][e], raw["w2_sf"][e], raw["w2_gs"][e]).double()
        hh = x[tok] @ w13.T
        inter = torch.nn.functional.silu(hh[:, :H]) * hh[:, H:]
        y = (inter @ w2.T) * postw.double()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        out.index_add_(0, tok, y * wts[tok, slot].double().unsqueeze(1))
    return out


def bits(a, b):
    """Share of elements whose BF16 bits differ, and the largest difference in BF16 steps."""
    d = (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()
    return float((d != 0).float().mean()), int(d.max())


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="")
    ap.add_argument("--shapes", default="1x8,1x16,4x8,4x16,16x8,16x16,32x8,32x16",
                    help="requests x tokens per request")
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kt-file", default="/work/serving/rig/kt/moe_v341.py")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M
    from sglang.test import test_marlin_utils as TMU

    assert not hasattr(M, "_marlin_block_size_m"), "run with the stock tree"
    raw_list = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw_list.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, args.seed)
    TMU.make_nvfp4_weight_and_ref = orig
    assert len(raw_list) == 2 * L
    raw = {
        "w13": torch.stack([r[0] for r in raw_list[:L]]),
        "w13_sf": torch.stack([r[1] for r in raw_list[:L]]),
        "w13_gs": torch.stack([r[2] for r in raw_list[:L]]).float(),
        "w2": torch.stack([r[0] for r in raw_list[L:]]),
        "w2_sf": torch.stack([r[1] for r in raw_list[L:]]),
        "w2_gs": torch.stack([r[2] for r in raw_list[L:]]).float(),
        "post_norm_w": torch.zeros((H,), dtype=dtype, device="cuda"),
    }
    del raw_list
    postw = post._get_effective_weight().float().contiguous()
    kt = load_kt(args.kt_file)
    state = kt._own_prepare(raw)
    state["postw"] = postw
    cfg = {"local_start": 0, "local_count": L}
    routes = np.load(args.routes).astype(np.int64) if args.routes else None
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    with torch.inference_mode():
        fixed = B.fixed_cost(args.reps)
        print(" shape    T | routes distinct maxper | marlin  own (us) | own/marlin | err vs f64: marlin own | own vs marlin"
              " | bits differ: own-marlin (max steps)  marlin-marlin other block (max steps)")
        for shape in args.shapes.split(","):
            nreq, bt = (int(v) for v in shape.split("x"))
            T = nreq * bt
            tsum = np.zeros(2)
            stats = np.zeros(3)
            errs = np.zeros(3)
            bd = np.zeros(2)
            bmax = [0, 0]
            for _ in range(args.cases):
                if routes is None:
                    ids = B.make_routes(T, 8, G, 0.0, gen)
                    g = ids.cpu().numpy()
                else:
                    starts = [rng.randrange(0, routes.shape[0] - bt + 1) for _ in range(nreq)]
                    li, rk = rng.randrange(1, 61), rng.randrange(8)
                    g = np.concatenate([routes[s : s + bt, li, :] for s in starts], 0)
                    g = (g - 32 * rk) % 256
                    ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32)
                cnt = np.bincount(g[g < 32], minlength=32)
                stats += [cnt.sum(), (cnt > 0).sum(), cnt.max()]
                x = torch.randn((T, H), device="cuda", dtype=dtype)
                w = torch.rand((T, 8), device="cuda") + 0.1
                w = (w / w.sum(-1, keepdim=True)).float().contiguous()
                mu = T * 8 / G
                bm = 8 if mu < 1 else next((b for b in (16, 32, 48, 64) if mu / b < 0.9), 64)

                def marlin():
                    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (bm,)
                    return layer._forward_marlin(x, w, ids, post, pre_expert_norm=pre)

                bm2 = 32 if bm == 16 else 16 if bm < 48 else 48

                def marlin2():
                    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (bm2,)
                    return layer._forward_marlin(x, w, ids, post, pre_expert_norm=pre)

                def own():
                    h = pre(x)
                    outs = [
                        kt._own_kernel_fn(
                            {"hidden_states": h[t0 : t0 + kt.MAX_M], "topk_ids": ids[t0 : t0 + kt.MAX_M],
                             "topk_weights": w[t0 : t0 + kt.MAX_M], "config": cfg}, state)
                        for t0 in range(0, T, kt.MAX_M)
                    ]
                    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

                gm, om = B.capture(marlin)
                go, oo = B.capture(own)
                tsum += np.array(B.time_graphs([gm, go], args.reps, fixed))
                gm.replay()
                go.replay()
                torch.cuda.synchronize()
                ref = reference(pre(x), w, ids, raw, postw, post.eps)
                errs += [rel(om, ref), rel(oo, ref), rel(oo, om)]
                om2 = marlin2()
                for i, (f, mx) in enumerate((bits(oo, om), bits(om2, om))):
                    bd[i] += f
                    bmax[i] = max(bmax[i], mx)
            t = tsum / args.cases
            s = stats / args.cases
            e = errs / args.cases
            print(f"{shape:>6s} {T:4d} | {s[0]:6.1f} {s[1]:8.1f} {s[2]:6.1f} | {t[0]:6.0f} {t[1]:6.0f}      | {t[1] / t[0]:9.2f}x "
                  f"|       {e[0]:.2e} {e[1]:.2e} | {e[2]:.2e} | {bd[0] / args.cases:.3%} ({bmax[0]})  {bd[1] / args.cases:.3%} ({bmax[1]})")
            sys.stdout.flush()
    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


if __name__ == "__main__":
    main()
