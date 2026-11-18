"""The JIT persistent NVFP4 expert kernel (wt-moe) against Marlin and the kernel-track build.

Run inside the okc-serve container with the port tree:
    cd /tmp && PYTHONPATH=/work/serving/wt-moe/python python /work/serving/rig/tests/test_nvfp4_experts.py \
        --routes /work/serving/rig/real/analysis/routes_night1.npy [--kt-file /work/serving/rig/kt/moe_sfs_m1024.py]
One EP8 rank (32 local experts of 256). For each shape (requests x block tokens, real routing):
  time     Marlin `_forward_marlin` (patched block rule) vs pre-norm + the new op, CUDA graphs, cold L2;
  bits     share of output elements whose BF16 bits differ between the two;
  kt       with --kt-file: the op's output must equal the kernel-track build's bit for bit.
Also edge cases: no local route at all, every route on one expert, one token.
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


def bits(a, b):
    d = a.view(torch.int16) != b.view(torch.int16)
    return float(d.float().mean())


def worst_steps(a, b):
    """Largest difference in BF16 steps of the larger magnitude's exponent."""
    af, bf = a.float(), b.float()
    ulp = torch.exp2(torch.floor(torch.log2(torch.maximum(af.abs(), bf.abs()).clamp(min=1e-30))) - 7)
    return float(((af - bf).abs() / ulp).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--shapes", default="1x8,1x16,4x8,4x16,16x8,16x16,32x8,32x16,1x1024,1x3000")
    ap.add_argument("--cases", type=int, default=4)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kt-file", default="")
    ap.add_argument("--real", default="", help="checkpoint dir: use this layer's real NVFP4 experts of one rank")
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--rank", type=int, default=3)
    args = ap.parse_args()
    B.hold_gpu_lock()
    import sglang
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M
    from sglang.test import test_marlin_utils as TMU

    print("sglang from", sglang.__file__)
    raw_list = []
    orig = TMU.make_nvfp4_weight_and_ref

    real = None
    if args.real:
        import json

        from safetensors import safe_open

        idx = json.load(open(f"{args.real}/model.safetensors.index.json"))["weight_map"]
        pre_ = f"model.language_model.layers.{args.layer}.mlp."

        def get(name):
            with safe_open(f"{args.real}/{idx[pre_ + name]}", "pt") as f:
                return f.get_tensor(pre_ + name)

        lo = 32 * args.rank
        real = {
            "w13": get("experts.gate_up_proj")[lo : lo + L].cuda(),
            "w13_sf": get("experts.gate_up_proj_weight_scale")[lo : lo + L].cuda(),
            "w13_gs": get("experts.gate_up_proj_weight_scale_2")[lo : lo + L].cuda(),
            "w2": get("experts.down_proj")[lo : lo + L].cuda(),
            "w2_sf": get("experts.down_proj_weight_scale")[lo : lo + L].cuda(),
            "w2_gs": get("experts.down_proj_weight_scale_2")[lo : lo + L].cuda(),
            "post": get("experts.post_expert_norm.weight").cuda(),
            "pre": get("pre_expert_norm.weight").cuda(),
        }
        print("real layer", args.layer, "rank", args.rank, {k: (tuple(v.shape), str(v.dtype)) for k, v in real.items()})
        print("  w13 global scale gate/up", real["w13_gs"][:3].tolist(), "w2", real["w2_gs"][:3].tolist())
    counter = {"w13": 0, "w2": 0}

    def recording(n, k, dtype, *a, **kw):
        if real is None:
            p, s, g, ref = orig(n, k, dtype, *a, **kw)
        else:
            # build_layer asks for 32 gate/up matrices (n = 8192), then 32 down matrices
            name = "w13" if n == 2 * H else "w2"
            e = counter[name]
            counter[name] += 1
            gs = real[name + "_gs"][e]
            g = (gs[0] if gs.dim() == 1 else gs).to(dtype)  # Marlin keeps the gate column
            p, s, ref = real[name][e], real[name + "_sf"][e], None
        raw_list.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, args.seed)
    TMU.make_nvfp4_weight_and_ref = orig
    raw13 = torch.stack([r[0] for r in raw_list[:L]])
    sf13 = torch.stack([r[1] for r in raw_list[:L]])
    gs13 = torch.stack([r[2] for r in raw_list[:L]]).float()
    raw2 = torch.stack([r[0] for r in raw_list[L:]])
    sf2 = torch.stack([r[1] for r in raw_list[L:]])
    gs2 = torch.stack([r[2] for r in raw_list[L:]]).float()
    del raw_list
    torch.cuda.synchronize()
    import time

    t0 = time.time()
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(w13=raw13, w13_scale=sf13, w2=raw2, w2_scale=sf2)
    torch.cuda.synchronize()
    print(f"pack: {time.time() - t0:.2f} s for {L} experts; {tuple(w13p.shape)} {tuple(w2p.shape)}")
    s13 = (gs13 * 128.0).contiguous()
    s2 = (gs2 * 128.0).contiguous()
    if real is not None:
        post.weight.data.copy_((real["post"].float() + 1.0).to(dtype))
        pre.weight.data.copy_((real["pre"].float() + 1.0).to(dtype))
        layer._post_expert_norm_weight = post.weight.detach()
    postw = post._get_effective_weight().float().contiguous()
    kt = state = None
    if args.kt_file:
        kt = load_kt(args.kt_file)
        state = kt._own_prepare({"w13": raw13, "w13_sf": sf13, "w13_gs": gs13, "w2": raw2, "w2_sf": sf2,
                                 "w2_gs": gs2, "post_norm_w": torch.zeros((H,), dtype=dtype, device="cuda")})
        state["postw"] = postw
        assert torch.equal(state["w1"], w13p) and torch.equal(state["w2"], w2p), "packed weights differ"
        print("packed weights equal the kernel-track repack")

    def op(h, ids, w):
        return E.muse_spark_nvfp4_experts(hidden_states=h, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                          w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

    routes = np.load(args.routes).astype(np.int64)
    rng = random.Random(args.seed)
    with torch.inference_mode():
        # edge cases
        for name, T, mk in (
            ("no local route", 16, lambda T: torch.full((T, 8), 200, dtype=torch.int32, device="cuda")
             + torch.arange(8, dtype=torch.int32, device="cuda")),
            ("all on expert 3 + non-local", 40, lambda T: torch.tensor([3, 40, 50, 60, 70, 80, 90, 100],
                                                                      dtype=torch.int32, device="cuda").repeat(T, 1)),
            ("one token, 8 local", 1, lambda T: torch.arange(8, dtype=torch.int32, device="cuda").view(1, 8) * 3),
            ("1024 tokens on expert 5", 1024, lambda T: torch.tensor([5, 40, 50, 60, 70, 80, 90, 100],
                                                                   dtype=torch.int32, device="cuda").repeat(T, 1)),
            ("3000 tokens, experts 0/31 alternating, 2 local each", 3000,
             lambda T: torch.stack([torch.tensor([0, 31, 50, 60, 70, 80, 90, 100], dtype=torch.int32, device="cuda"),
                                    torch.tensor([31, 7, 51, 61, 71, 81, 91, 101], dtype=torch.int32, device="cuda")]
                                   ).repeat((T + 1) // 2, 1)[:T]),
            ("2500 tokens, no local route", 2500, lambda T: torch.full((T, 8), 200, dtype=torch.int32, device="cuda")
             + torch.arange(8, dtype=torch.int32, device="cuda")),
        ):
            ids = mk(T).contiguous()
            x = torch.randn((T, H), device="cuda", dtype=dtype)
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            om = layer._forward_marlin(x, w, ids, post, pre_expert_norm=pre)
            oo = op(pre(x), ids, w)
            oo2 = op(pre(x), ids, w)
            torch.cuda.synchronize()
            print(f"edge '{name}': bits differ vs marlin {bits(oo, om):.3%}, worst {worst_steps(oo, om):.2f} steps, "
                  f"repeat equal {torch.equal(oo, oo2)}, marlin zero {bool((om == 0).all())} op zero {bool((oo == 0).all())}")
        fixed = B.fixed_cost(args.reps)
        print(" shape    T | routes distinct maxper | marlin    op (us) | op/marlin | bits differ (worst steps) | equals kernel-track build")
        for shape in args.shapes.split(","):
            nreq, bt = (int(v) for v in shape.split("x"))
            T = nreq * bt
            tsum = np.zeros(2)
            stats = np.zeros(3)
            bd = bd2 = 0.0
            rl = [0.0, 0.0]
            ws = 0.0
            eq = []
            for _ in range(args.cases):
                starts = [rng.randrange(0, routes.shape[0] - bt + 1) for _ in range(nreq)]
                li, rk = rng.randrange(1, 61), rng.randrange(8)
                if real is not None:
                    li, rk = args.layer, args.rank
                g = np.concatenate([routes[s : s + bt, li, :] for s in starts], 0)
                g = (g - 32 * rk) % 256
                ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32)
                cnt = np.bincount(g[g < 32], minlength=32)
                stats += [cnt.sum(), (cnt > 0).sum(), cnt.max()]
                x = torch.randn((T, H), device="cuda", dtype=dtype)
                w = torch.rand((T, 8), device="cuda") + 0.1
                w = (w / w.sum(-1, keepdim=True)).float().contiguous()

                def marlin():
                    return layer._forward_marlin(x, w, ids, post, pre_expert_norm=pre)

                def own():
                    return op(pre(x), ids, w)

                gm, om = B.capture(marlin)
                go, oo = B.capture(own)
                tsum += np.array(B.time_graphs([gm, go], args.reps, fixed))
                gm.replay()
                go.replay()
                torch.cuda.synchronize()
                bd += bits(oo, om)
                ws = max(ws, worst_steps(oo, om))
                rl[0] += float((oo.double() - om.double()).norm() / om.double().norm())
                # yardstick: Marlin against itself with another block size (stock switches sizes with batch size)
                rule = M._marlin_block_size_m
                cur = rule(T * 8 / G)
                M._marlin_block_size_m = lambda r: 32 if cur == 16 else 16
                om2 = marlin()
                M._marlin_block_size_m = rule
                torch.cuda.synchronize()
                bd2 += bits(om2, om)
                rl[1] += float((om2.double() - om.double()).norm() / om.double().norm())
                if kt is not None and T <= kt.MAX_M:
                    ok = kt._own_kernel_fn({"hidden_states": pre(x), "topk_ids": ids, "topk_weights": w,
                                            "config": {"local_start": 0, "local_count": L}}, state)
                    eq.append(torch.equal(ok, oo))
            t = tsum / args.cases
            s = stats / args.cases
            print(f"{shape:>6s} {T:4d} | {s[0]:6.1f} {s[1]:8.1f} {s[2]:6.1f} | {t[0]:6.0f} {t[1]:6.0f}      | {t[1] / t[0]:8.2f}x "
                  f"| {bd / args.cases:.3%} ({ws:.2f}) | {eq if eq else '-'} | relL2 op-marlin {rl[0] / args.cases:.2e}; "
                  f"marlin-marlin other block: bits {bd2 / args.cases:.3%} relL2 {rl[1] / args.cases:.2e}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
