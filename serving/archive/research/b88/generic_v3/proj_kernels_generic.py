"""Correctness and speed of the dense-projection kernels in wt-proj (muse_spark_dense_proj).

  docker exec -e PYTHONPATH=/work/serving/wt-proj/python okc-serve python /work/serving/rig/bench/proj_kernels.py check
  flock /home/ubuntu/okc-work/.gpu.lock docker exec -e PYTHONPATH=... okc-serve python .../proj_kernels.py time
  flock ... python .../proj_kernels.py sweep qkv|o 8,32       (config sweep, one module with every candidate)

check: every dispatched m (1..32) on random, large-dynamic-range and zero-heavy inputs, against an FP64
reference and against the stock path (F.linear / router stock), reporting max |err| / (sum |x||w|) bound.
time: CUDA-graph replay, cold L2 (256 MB flush before each replay), median, graph fixed cost subtracted.
"""

import itertools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

from sglang.kernels.ops.gemm import muse_spark_router_logits as R  # noqa: E402

SHAPES = {"qkv": (2304, 8192), "o": (8192, 1024)}
REPS = int(os.environ.get("REPS", "300"))


def make_inputs(kind, m, n, k, seed, xdtype=torch.bfloat16, wdtype=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g) * 0.02
    x = torch.randn(m, k, device="cuda", generator=g)
    if kind == "range":  # large dynamic range: per-row and per-column scales over 2^-20..2^20
        x = x * torch.exp2(torch.randint(-20, 21, (m, 1), device="cuda", generator=g).float())
        x = x * torch.exp2(torch.randint(-12, 13, (1, k), device="cuda", generator=g).float())
        w = w * torch.exp2(torch.randint(-12, 13, (n, 1), device="cuda", generator=g).float())
    elif kind == "zeros":  # mostly zeros, some exact cancellations
        x = x * (torch.rand(m, k, device="cuda", generator=g) < 0.05)
        w = w * (torch.rand(n, k, device="cuda", generator=g) < 0.3)
        if m > 1:
            x[1:2] = 0
    elif kind == "cancel":  # x row 0 and w rows pair up so products cancel exactly
        x[:, k // 2 :] = x[:, : k // 2]
        w[:, k // 2 :] = -w[:, : k // 2]
    return x.to(xdtype), w.to(wdtype)


def stock_router(x, w):
    """What MuseSpark1xRouter ran before this change: F.linear on FP32 x (TF32 allowed),
    the BF16 hi + lo split (forward_split2) on BF16 x."""
    if x.dtype == torch.float32:
        return lambda: F.linear(x, w)
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    hi_t, lo_t = hi.t().contiguous(), lo.t().contiguous()

    def split2():
        acc = torch.mm(x, hi_t, out_dtype=torch.float32)
        acc += torch.mm(x, lo_t, out_dtype=torch.float32)
        return acc

    return split2


def rel_err(out, ref, x, w):
    # error relative to the sum of |products| of each output (the FP32-accumulation scale)
    scale = x.double().abs() @ w.double().abs().t()
    err = (out.double() - ref).abs()
    return float((err / scale.clamp_min(1e-300)).max())


def check():
    torch.manual_seed(0)
    worst = {}
    for name, (n, k) in SHAPES.items():
        for m in list(range(1, 33)):
            for kind in ("rand", "range", "zeros", "cancel"):
                x, w = make_inputs(kind, m, n, k, seed=m * 7 + len(kind))
                cfg = P.skinny_gemm_key(x, w)
                assert cfg is not None, (name, m)
                out = P.skinny_gemm(x, w, cfg)
                ref = x.double() @ w.double().t()
                stock = F.linear(x, w)
                # one bf16 rounding of the exact result vs ours: count differing elements
                exact_bf16 = ref.to(torch.bfloat16)
                e_ours = rel_err(out, ref, x, w)
                e_stock = rel_err(stock, ref, x, w)
                diff_exact = int((out != exact_bf16).sum())
                diff_exact_stock = int((stock != exact_bf16).sum())
                diff_stock = int((out != stock).sum())
                nonfinite = int((~torch.isfinite(out)).sum())
                key = (name, kind)
                worst.setdefault(key, [0, 0, 0, 0, 0, 0, 0])
                wv = worst[key]
                wv[0] = max(wv[0], e_ours)
                wv[1] = max(wv[1], e_stock)
                wv[2] += diff_exact
                wv[3] += diff_stock
                wv[4] += nonfinite
                wv[5] += out.numel()
                wv[6] += diff_exact_stock
    print("skinny bf16: max rel err (|err| / sum|x w|), ours vs stock; elements != round(exact) / != stock")
    for (name, kind), (eo, es, de, ds, nf, tot, des) in worst.items():
        print(f"  {name:4s} {kind:6s} ours {eo:.2e} stock {es:.2e} | != bf16(exact): ours {de} stock {des} "
              f"of {tot} | ours != stock {ds} | nonfinite {nf}")
    # router: fp32 x for m <= 8 (stock = F.linear with TF32 allowed), bf16 x above (stock = hi + lo split)
    torch.set_float32_matmul_precision("high")
    rw = {}
    for m in range(2, 33):
        for kind in ("rand", "range", "zeros", "cancel"):
            xdt = torch.float32 if m <= 8 else torch.bfloat16
            x, w = make_inputs(kind, m, 256, 8192, seed=1000 + m * 7 + len(kind), xdtype=xdt, wdtype=torch.float32)
            key = P.skinny_gemm_key(x, w)
            assert key is not None, m
            out = P.skinny_gemm(x, w, key)
            ref = x.double() @ w.double().t()
            stock = stock_router(x, w)()
            # top-8 agreement with the exact logits, ours vs stock
            t_ref = ref.topk(8, dim=-1).indices.sort(-1).values
            agree_o = float((out.topk(8, dim=-1).indices.sort(-1).values == t_ref).all(-1).float().mean())
            agree_s = float((stock.topk(8, dim=-1).indices.sort(-1).values == t_ref).all(-1).float().mean())
            t_st = stock.topk(8, dim=-1).indices.sort(-1).values
            agree_os = (out.topk(8, dim=-1).indices.sort(-1).values == t_st).all(-1)
            key = ("fp32x(tf32)" if m <= 8 else "bf16x(split)", kind)
            rw.setdefault(key, [0, 0, 1, 1, 0, 0, 0, 0.0])
            v = rw[key]
            v[0] = max(v[0], rel_err(out, ref, x, w))
            v[1] = max(v[1], rel_err(stock, ref, x, w))
            v[2] = min(v[2], agree_o)
            v[3] = min(v[3], agree_s)
            v[4] += int((~torch.isfinite(out)).sum())
            v[5] += int((~agree_os).sum())
            v[6] += m
            v[7] = max(v[7], rel_err(out.double(), stock.double(), x, w))
    print("router fp32: max rel err vs exact, ours / stock; min fraction of rows whose top-8 set equals the exact one;")
    print("  rows whose top-8 set differs from stock's; max |ours - stock| / sum|xw|")
    for (xk, kind), (eo, es, ao, as_, nf, dif, rows, eos) in rw.items():
        print(f"  {xk:12s} {kind:6s} ours {eo:.2e} stock {es:.2e} | top8==exact ours {ao:.3f} stock {as_:.3f} | "
              f"top8 != stock {dif}/{rows} | ours-stock {eos:.2e} | nonfinite {nf}")
    # determinism: same inputs twice, bit-identical; graph replay matches eager
    x, w = make_inputs("rand", 32, 2304, 8192, seed=5)
    cfg = P.skinny_gemm_key(x, w)
    a, b = P.skinny_gemm(x, w, cfg), P.skinny_gemm(x, w, cfg)
    g, out_g = B.capture(lambda: P.skinny_gemm(x, w, cfg))
    g.replay()
    torch.cuda.synchronize()
    print("deterministic:", bool(torch.equal(a, b)), "graph == eager:", bool(torch.equal(out_g, a)))


def time_ops(ms):
    torch.set_float32_matmul_precision("high")
    fixed = B.fixed_cost(200)
    print(f"graph fixed cost {fixed:.2f} us (subtracted); reps {REPS}")
    rw = torch.randn(256, 8192, device="cuda") * 0.01
    with torch.inference_mode():
        for m in ms:
            row = []
            for name, (n, k) in SHAPES.items():
                x, w = make_inputs("rand", m, n, k, seed=m)
                cfg = P.skinny_gemm_key(x, w)
                fns = [lambda: F.linear(x, w)]
                if cfg is not None:
                    fns.append(lambda: P.skinny_gemm(x, w, cfg))
                t = B.time_graphs([B.capture(f)[0] for f in fns], REPS, fixed)
                row.append(f"{name} {t[0]:6.2f} -> {t[-1]:6.2f}" if cfg else f"{name} {t[0]:6.2f} (stock)")
            xr = torch.randn(m, 8192, device="cuda", dtype=torch.float32 if m <= 8 else torch.bfloat16)
            fns = [stock_router(xr, rw)]
            rkey = P.skinny_gemm_key(xr, rw)
            if rkey is not None:
                fns.append(lambda: P.skinny_gemm(xr, rw, rkey))
            t = B.time_graphs([B.capture(f)[0] for f in fns], REPS, fixed)
            row.append(f"router {t[0]:6.2f} -> {t[-1]:6.2f}" if len(fns) > 1 else f"router {t[0]:6.2f} (stock)")
            print(f"m={m:4d}  " + "  |  ".join(row))
            sys.stdout.flush()


def sweep(which, ms):
    """Every (steps, k-slice warps, row tiles, cluster) the kernel takes for this shape, one module."""
    n, k = SHAPES.get(which, (256, 8192))
    wdt = torch.float32 if which.startswith("router") else torch.bfloat16
    steps = k // 32
    xsz = 4 if which == "router8" else 2
    wv = 2 if wdt == torch.float32 else 1
    buckets = sorted({next(b for b in (8, 16, 32) if m <= b) for m in ms})

    def smem(c, mt):
        sl = c[0] * c[1] * 32
        return mt * (sl + (4 if xsz == 4 else 32)) * xsz + c[1] * c[2] * 64 * mt

    cands = [
        c
        for c in itertools.product((4, 8, 16, 32), (2, 4, 8), (1, 2, 4), (1, 2, 4, 8), (4, 8))
        if c[0] * c[1] * c[3] == steps and (n // 16) % c[2] == 0 and c[1] * c[2] <= 16
        and (xsz == 4 or (c[0] * c[1]) % 2 == 0) and c[4] <= c[0] and c[4] * wv <= 8
        and (n // 16 // c[2]) * c[3] >= 96 and all(smem(c, b) <= 200 * 1024 for b in buckets)
    ]
    fixed = 0.0 if os.environ.get("COMPILE_ONLY") else B.fixed_cost(200)
    torch.set_float32_matmul_precision("high")
    for m in ms:
        bucket = next(b for b in (8, 16, 32) if m <= b)
        xdt = torch.float32 if (which == "router8") else torch.bfloat16
        keyb = (bucket, n, k, xdt, wdt)
        mod = P._module(tuple((keyb, c) for c in cands))
        if os.environ.get("COMPILE_ONLY"):
            print(f"compiled {which} m={m}: {len(cands)} configs")
            continue
        x, w = make_inputs("rand", m, n, k, seed=m, xdtype=xdt, wdtype=wdt)
        if which.startswith("router"):
            stock = stock_router(x, w)
        else:
            stock = lambda: F.linear(x, w)  # noqa: E731
        ref = stock().float()
        fns = [stock]
        for c in cands:
            fn = getattr(mod, P._name(keyb, c))

            def run(fn=fn):
                out = torch.empty((m, n), dtype=wdt, device="cuda")
                fn(x, w, out)
                return out

            o = run().float()
            assert (o - ref).abs().max() <= 0.02 * ref.abs().max(), c
            fns.append(run)
        t = B.time_graphs([B.capture(f)[0] for f in fns], REPS, fixed)
        res = sorted(zip(t[1:], cands))
        print(f"{which} m={m} stock {t[0]:.2f} | best " + ", ".join(f"{c} {v:.2f}" for v, c in res[:8]))
        print(f"   worst {res[-1][1]} {res[-1][0]:.2f}  ({len(cands)} configs)")
        sys.stdout.flush()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        check()
    elif mode == "time":
        time_ops([int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "8,16,24,32").split(",")])
    elif mode == "sweep":
        sweep(sys.argv[2], [int(v) for v in sys.argv[3].split(",")])
