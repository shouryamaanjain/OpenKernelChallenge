"""Correctness and speed of the router-logits kernel in wt-proj (kernels/ops/gemm/muse_spark_router_logits.py).

  docker exec -e PYTHONPATH=/work/serving/wt-proj/python okc-serve python /work/serving/rig/bench/proj_kernels.py check
  flock /home/ubuntu/okc-work/.gpu.lock docker exec -e PYTHONPATH=... okc-serve python .../proj_kernels.py time [ms]
  flock ... python .../proj_kernels.py sweep 2,8,16,24,32       (config sweep: one module with every candidate)

check: every dispatched m on random, large-dynamic-range, sparse (zero-heavy) and exactly cancelling inputs, against
an FP64 reference and against the stock path (PL9p's router math: F.linear with TF32 allowed for FP32 x, the BF16
hi + lo split for BF16 x); top-8 sets; determinism; graph replay == eager; the dispatch rules.
time: CUDA-graph replay, cold L2 (256 MB flush before each replay), median, graph fixed cost subtracted.
(The generic BF16 qkv / o_proj version and its sweeps are in research/b88/generic_v3.)
"""

import itertools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args  # noqa: E402
from sglang.kernels.ops.gemm import muse_spark_router_logits as R  # noqa: E402

REPS = int(os.environ.get("REPS", "300"))
N, K = 256, 8192


def make_inputs(kind, m, n, k, seed, xdtype, wdtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g) * 0.02
    x = torch.randn(m, k, device="cuda", generator=g)
    if kind == "range":  # large dynamic range: per-row and per-column scales over 2^-20..2^20
        x = x * torch.exp2(torch.randint(-20, 21, (m, 1), device="cuda", generator=g).float())
        x = x * torch.exp2(torch.randint(-12, 13, (1, k), device="cuda", generator=g).float())
        w = w * torch.exp2(torch.randint(-12, 13, (n, 1), device="cuda", generator=g).float())
    elif kind == "zeros":  # mostly zeros, one all-zero token
        x = x * (torch.rand(m, k, device="cuda", generator=g) < 0.05)
        w = w * (torch.rand(n, k, device="cuda", generator=g) < 0.3)
        x[m // 2] = 0
    elif kind == "cancel":  # every product pair cancels exactly: the exact logits are 0
        x[:, k // 2 :] = x[:, : k // 2]
        w[:, k // 2 :] = -w[:, : k // 2]
    return x.to(xdtype).contiguous(), w.to(wdtype).contiguous()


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
    # error relative to the sum of |products| of each output (the scale of FP32 accumulation error)
    scale = x.double().abs() @ w.double().abs().t()
    return float(((out.double() - ref).abs() / scale.clamp_min(1e-300)).max())


def top8(t):
    return t.topk(8, dim=-1).indices.sort(-1).values


def check():
    torch.set_float32_matmul_precision("high")
    rows = {}
    for m in range(1, 33):
        for xdt in (torch.float32, torch.bfloat16):
            for kind in ("rand", "range", "zeros", "cancel"):
                x, w = make_inputs(kind, m, N, K, seed=1000 + 7 * m + len(kind), xdtype=xdt)
                key = R.router_logits_key(x, w)
                expect = (2 <= m <= 8) if xdt == torch.float32 else True
                assert (key is not None) == expect, (m, xdt, key)
                if key is None:
                    continue
                out = R.router_logits(x, w, key)
                ref = x.double() @ w.double().t()
                stock = stock_router(x, w)()
                name = ("fp32 x (TF32)", "bf16 x (split)")[xdt == torch.bfloat16]
                v = rows.setdefault((name, kind), [0.0, 0.0, 0.0, 0, 0, 0, 0])
                v[0] = max(v[0], rel_err(out, ref, x, w))
                v[1] = max(v[1], rel_err(stock, ref, x, w))
                v[2] = max(v[2], rel_err(out, stock.double(), x, w))
                v[3] += int((top8(out) != top8(stock)).any(-1).sum())
                v[4] += int((top8(stock) != top8(ref)).any(-1).sum())
                v[5] += m
                v[6] += int((~torch.isfinite(out)).sum())
    print("router logits, m = 2..8 (FP32 x) and 1..32 (BF16 x); errors are max |err| / sum|x||w| per logit")
    print(f"  {'path':15s} {'input':6s} {'ours-exact':>10s} {'stock-exact':>11s} {'ours-stock':>10s} "
          f"{'top8 ours!=stock':>16s} {'top8 stock!=exact':>17s} nonfinite")
    for (name, kind), (eo, es, eos, d_os, d_se, nrows, nf) in rows.items():
        print(f"  {name:15s} {kind:6s} {eo:10.2e} {es:11.2e} {eos:10.2e} {d_os:9d}/{nrows:<6d} "
              f"{d_se:10d}/{nrows:<6d} {nf}")
    # rules: m = 1 FP32 (cuBLAS runs FP32 there), TF32 not allowed, other shapes stay on stock
    x1, w = make_inputs("rand", 1, N, K, 1, torch.float32)
    x8, _ = make_inputs("rand", 8, N, K, 1, torch.float32)
    torch.set_float32_matmul_precision("highest")
    no_tf32 = R.router_logits_key(x8, w)
    torch.set_float32_matmul_precision("high")
    x40, _ = make_inputs("rand", 40, N, K, 1, torch.bfloat16)
    wodd = torch.randn(256, 4096, device="cuda")
    print("stock kept for: m=1 fp32", R.router_logits_key(x1, w) is None, "| fp32 without TF32", no_tf32 is None,
          "| m=40", R.router_logits_key(x40, w) is None,
          "| k=4096", R.router_logits_key(x8[:, :4096].contiguous(), wodd) is None,
          "| non-contiguous x", R.router_logits_key(x8.t().contiguous().t(), w) is None)
    # the model's router dispatches: the kernel where the key allows it, its own math elsewhere (bitwise)
    from sglang.srt.models.muse_spark import MuseSpark1xRouter

    router = MuseSpark1xRouter(K, N, torch.float32).cuda()
    router.weight.data.copy_(w)
    res = []
    for xdt, m, fwd in ((torch.float32, 8, router.forward), (torch.bfloat16, 32, router.forward_split2),
                        (torch.float32, 1, router.forward), (torch.bfloat16, 64, router.forward_split2)):
        x, _ = make_inputs("rand", m, N, K, seed=9, xdtype=xdt)
        key = R.router_logits_key(x, w)
        want = R.router_logits(x, w, key) if key is not None else stock_router(x, w)()
        res.append(f"{xdt} m={m} {'kernel' if key else 'stock'} {torch.equal(fwd(x), want)}")
    print("MuseSpark1xRouter output == expected path:", "; ".join(res))
    for xdt, m in ((torch.float32, 8), (torch.bfloat16, 32)):
        x, w = make_inputs("rand", m, N, K, seed=5, xdtype=xdt)
        key = R.router_logits_key(x, w)
        a, b = R.router_logits(x, w, key), R.router_logits(x, w, key)
        g, out_g = B.capture(lambda: R.router_logits(x, w, key))
        g.replay()
        torch.cuda.synchronize()
        print(f"{xdt} m={m}: deterministic {torch.equal(a, b)}, graph replay == eager {torch.equal(out_g, a)}")


def time_ops(ms):
    torch.set_float32_matmul_precision("high")
    fixed = B.fixed_cost(200)
    print(f"graph fixed cost {fixed:.2f} us (subtracted); reps {REPS}")
    w = torch.randn(N, K, device="cuda") * 0.01
    with torch.inference_mode():
        for m in ms:
            x = torch.randn(m, K, device="cuda", dtype=torch.float32 if m <= 8 else torch.bfloat16)
            fns = [stock_router(x, w)]
            key = R.router_logits_key(x, w)
            if key is not None:
                fns.append(lambda: R.router_logits(x, w, key))
            t = B.time_graphs([B.capture(f)[0] for f in fns], REPS, fixed)
            new = f"-> {t[1]:6.2f} us (x{t[1] / t[0]:.2f})" if key is not None else "(stock kept)"
            print(f"m={m:3d} {str(x.dtype):15s} router {t[0]:6.2f} us {new}")
            sys.stdout.flush()


def sweep(ms):
    """Every (steps, warps, cluster) the kernel takes for k = 8192, one module per m (4 steps in flight)."""
    fixed = 0.0 if os.environ.get("COMPILE_ONLY") else B.fixed_cost(200)
    torch.set_float32_matmul_precision("high")
    cands = [
        c
        for c in itertools.product((4, 8, 16), (2, 4, 8, 16), (1, 2, 4, 8))
        if c[0] * c[1] * c[2] == K // 32 and (N // 16) * c[2] >= 64
    ]
    for m in ms:
        xdt = torch.float32 if m <= 8 else torch.bfloat16
        bucket = 8 if m <= 8 else 16 if m <= 16 else 32
        pdl = is_arch_support_pdl()
        names = [f"c_{'_'.join(map(str, c))}" for c in cands]
        mod = load_jit(
            "proj_router_sweep",
            cuda_files=["muse_spark/router_logits.cuh"],
            cuda_wrappers=[
                (nm, f"MuseSparkRouterLogits<{make_cpp_args(xdt, bucket, *c, pdl)}>::run")
                for nm, c in zip(names, cands)
            ],
        )
        if os.environ.get("COMPILE_ONLY"):
            print(f"compiled m={m}: {len(cands)} configs")
            continue
        x, w = make_inputs("rand", m, N, K, seed=m, xdtype=xdt)
        stock = stock_router(x, w)
        ref = stock()
        fns = [stock]
        for nm, c in zip(names, cands):
            fn = getattr(mod, nm)

            def run(fn=fn):
                out = torch.empty((m, N), dtype=torch.float32, device="cuda")
                fn(x, w, out)
                return out

            assert (run() - ref).abs().max() <= 1e-3 * ref.abs().max(), c
            fns.append(run)
        t = B.time_graphs([B.capture(f)[0] for f in fns], REPS, fixed)
        res = sorted(zip(t[1:], cands))
        print(f"router m={m} stock {t[0]:.2f} | best " + ", ".join(f"{c} {v:.2f}" for v, c in res[:6])
              + f" | worst {res[-1][1]} {res[-1][0]:.2f} ({len(cands)} configs)")
        sys.stdout.flush()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        check()
    elif mode == "time":
        time_ops([int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8,16,24,32,64").split(",")])
    elif mode == "sweep":
        sweep([int(v) for v in sys.argv[2].split(",")])
