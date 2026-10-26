# Build one check-run file that holds several submission variants (top-level names suffixed _A, _B, ...) and, at
# import, times them interleaved on every scored shape (judge-style cold-L2 graph replays), printing a per-shape table.
# kernel_fn = the first variant (the judge then runs its own tests/timing on it).
# Usage: python3 make_ab.py out.py variant1.py variant2.py [...]
import ast, re, sys

out = sys.argv[1]
files, cfgs = [], []
for a in sys.argv[2:]:
    if a.startswith("cfg="):
        tag, kv = a[4:].split(":", 1)
        cfgs.append((tag, [x.split("=") for x in kv.split(",")]))
    else:
        files.append(a)
tags = "ABCDEFGH"
header = None
parts = []
for tag, path in zip(tags, files):
    src = open(path).read()
    tree = ast.parse(src)
    names = set()
    first_def = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for e in ([t] if isinstance(t, ast.Name) else list(getattr(t, "elts", []))):
                    if isinstance(e, ast.Name):
                        names.add(e.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    # shared header: everything before the CUDA source
    cut = src.index("CUDA_SRC = r\"\"\"")
    if header is None:
        header = src[:cut]
    body = src[cut:]
    for n in sorted(names, key=len, reverse=True):
        body = re.sub(r"(?<![\w.])" + re.escape(n) + r"\b", n + "_" + tag, body)
    parts.append(f"\n# ======================================================== variant {tag}: {path}\n" + body)


harness = r"""

# ======================================================== H200 phase profile at import (variant B = instrumented)
def _pp():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
    def prn(*a):
        print(*a, flush=True)
    def gen(batch, ctx, layer, q_len, spread="fixed", seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)
        if spread == "fixed":
            seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        else:
            u = torch.rand((batch,), generator=g, device=dev)
            seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
        pages_per = seq + q_len
        max_pages = longest + q_len
        total = batch * max_pages
        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        offs = torch.cumsum(pages_per, 0) - pages_per
        pp, oo = pages_per.tolist(), offs.tolist()
        for b in range(batch):
            pt[b, :pp[b]] = perm[oo[b]:oo[b] + pp[b]]
        kc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        vc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        qkv = torch.randn((batch, q_len, 2560), generator=g, device=dev).to(torch.bfloat16)
        positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
        cache_loc = torch.gather(pt.long(), 1, positions.view(batch, q_len)).reshape(-1)
        w = 2048 if layer == "sliding" else 0
        return {"qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (seq + q_len).to(torch.int32),
                "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
                "page_table": pt, "seq_lens": seq.to(torch.int32),
                "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                           "window": w, "rope_theta": 500000.0 if w else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    names = ["transpose", "mask+softmax", "rescale", "WG barrier", "PV issue", "QK issue(+full wait)", "wgmma wait"]
    gnames = ["wait slot free", "wait page-table", "gather issue", "idx issue"]
    for (B, L) in [(16, 8), (32, 8)]:
        try:
            d = gen(B, 80000, "full", L, "agentic")
            kernel_fn_B(d); torch.cuda.synchronize()
            tot = torch.zeros(8, dtype=torch.float64); gt = torch.zeros(5, dtype=torch.float64)
            for r in range(7):
                flush.sum(); PH_B.zero_(); torch.cuda.synchronize()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); kernel_fn_B(d); b.record(); torch.cuda.synchronize()
                P = PH_B.view(-1, 64).cpu().double()
                C = P[:, :32].reshape(-1, 8)
                C = C[C[:, 7] > 4]
                tot += C.sum(0)
                G = P[:, 48:53]
                G = G[G[:, 4] > 4]
                gt += G.sum(0)
            per = tot[:7] / tot[7]
            gper = gt[:4] / gt[4]
            prn(f"PP verify{B} full: kernel {a.elapsed_time(b) * 1e3:.1f} us; consumer per WG iteration (clk): " + ", ".join(f"{n} {v:.0f}" for n, v in zip(names, per)) + f" | total {per.sum():.0f}")
            prn(f"PP verify{B} full: gatherer per tile (clk): " + ", ".join(f"{n} {v:.0f}" for n, v in zip(gnames, gper)) + f" | total {gper.sum():.0f}")
            del d
            torch.cuda.empty_cache()
        except Exception as e:
            prn("PP ERR", B, repr(e)[:300])
    for (B, layer) in [(1, "sliding"), (1, "full"), (16, "sliding"), (32, "sliding")]:
        try:
            d = gen(B, 80000, layer, 8, "fixed" if B == 1 else "agentic")
            kernel_fn_C(d); torch.cuda.synchronize()
            tot = torch.zeros(5, dtype=torch.float64); tt = torch.zeros(4, dtype=torch.float64)
            for r in range(7):
                flush.sum(); PH_C.zero_(); torch.cuda.synchronize()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); kernel_fn_C(d); b.record(); torch.cuda.synchronize()
                P = PH_C.view(-1, 64).cpu().double()
                C = P[:, :16].reshape(-1, 8)[:, :5]; C = C[C[:, 4] > 0]; tot += C.sum(0)
                T = P[:, 32:36]; T = T[T[:, 3] > 0]; tt += T.sum(0)
            per = tot[:4] / tot[4]; tper = tt[:3] / tt[3]
            prn(f"PP8G verify{B} {layer}: kernel {a.elapsed_time(b) * 1e3:.1f} us; consumer per WG iteration (clk): softmax {per[0]:.0f}, PV issue(+vtfull) {per[1]:.0f}, QK issue(+kfull) {per[2]:.0f}, wgmma wait {per[3]:.0f} | total {per.sum():.0f}")
            prn(f"PP8G verify{B} {layer}: transposer per tile (clk): wait kfull {tper[0]:.0f}, wait empty {tper[1]:.0f}, transpose {tper[2]:.0f}")
            del d
            torch.cuda.empty_cache()
        except Exception as e:
            prn("PP8G ERR", B, layer, repr(e)[:300])
    prn(f"PP done t={time.time() - T0:.1f}s")

try:
    _pp()
except Exception as _e:
    print("PP failed", repr(_e)[:500], flush=True)
"""
text = header + "".join(parts) + "\n\ndef kernel_fn(data: Inputs) -> torch.Tensor:\n    return kernel_fn_A(data)\n" + harness
open(out, "w").write(text)
print("wrote", out, len(text), "bytes")
