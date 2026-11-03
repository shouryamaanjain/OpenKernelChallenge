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
        cfgs.append((tag, [x.split("=", 1) for x in kv.split(";")]))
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

harness = r'''

# ======================================================== A/B timing at import
def _ab():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn

    def prn(*a):
        print(*a, flush=True)

    def gen(batch, ctx, layer, q_len, spread="fixed", seed=1):
        SRT = spread == "srt"
        spread = "agentic" if SRT else spread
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
        if SRT:   # timing proxy: slots ascending inside aligned 4096-position blocks (the new tokens' rows stay last)
            for b in range(batch):
                n = pp[b] - q_len
                for b0 in range(0, n, 4096):
                    b1 = min(n, b0 + 4096)
                    pt[b, b0:b1] = torch.sort(pt[b, b0:b1])[0]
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

    def graph(fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        return gr

    xb = torch.zeros(1, device=dev)
    gbase = graph(lambda: xb.add_(1))
    entries = [VARIANTS]
    G = globals()

    def wrap(fn, sets):
        def call(d):
            old = [(k, G[k]) for k, _ in sets]
            for k, v in sets:
                G[k] = v
            try:
                return fn(d)
            finally:
                for k, v in old:
                    G[k] = v
        return call
    fns = [wrap(f, sets) for f, sets in entries]
    names = [NAMES]
    shapes = [(1, "sliding", 1, "fixed"), (1, "full", 1, "fixed"), (16, "sliding", 1, "agentic"), (16, "full", 1, "agentic"),
              (32, "sliding", 1, "agentic"), (32, "full", 1, "agentic"), (1, "sliding", 8, "fixed"), (1, "full", 8, "fixed"),
              (16, "sliding", 8, "agentic"), (16, "full", 8, "agentic"), (32, "sliding", 8, "agentic"), (32, "full", 8, "agentic"),
              (16, "full", 8, "srt"), (32, "full", 8, "srt"), (16, "full", 1, "srt"), (32, "full", 1, "srt")]
    prn("AB", torch.cuda.get_device_name(), " | ".join(names))
    for (B, layer, L, spread) in shapes:
        try:
            NSEED = 4 if spread in ("agentic", "srt") else 1   # several length draws (the judge times fresh inputs)
            ds = [gen(B, 80000, layer, L, spread, seed=1 + si) for si in range(NSEED)]
            d = ds[0]
            outs = [f(d).clone() for f in fns]
            for k in range(1, len(outs)):
                err = ((outs[k].float() - outs[0].float()).norm() / outs[0].float().norm()).item()
                if err > 2e-2:
                    prn(f"  !! {names[k]} differs on {B} {layer} L{L}: {err:.2e}")
            _warm = graph(lambda: fns[-1](d))   # throwaway first capture: absorbs the first-capture bias (all-dup tests)
            gs = [[graph(lambda f=f, dd=dd: f(dd)) for dd in ds] for f in fns]   # gs[column][input set]
            del _warm
            reps = 150 if layer == "sliding" or B == 1 else 40
            ts = [[] for _ in gs]
            tb = []
            for rep in range(reps):
                order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
                si = (rep // 2) % NSEED   # each input set in both orders
                for k in order + [-1]:
                    gr = gs[k][si] if k >= 0 else gbase
                    flush.sum()
                    a = torch.cuda.Event(enable_timing=True)
                    b = torch.cuda.Event(enable_timing=True)
                    a.record(); gr.replay(); b.record()
                    torch.cuda.synchronize()
                    (ts[k] if k >= 0 else tb).append(a.elapsed_time(b) * 1e3)
            base = statistics.median(tb)
            med = [statistics.median(t) - base for t in ts]
            prn(f"{('verify' if L == 8 else 'decode'):6s}{B:3d} {layer:8s} " + ("SORTED " if spread == "srt" else "") + "  ".join(f"{n}: {m:8.2f}" for n, m in zip(names, med)))
            del d, ds, gs, outs
            torch.cuda.empty_cache()
        except Exception as e:
            prn("ERR", B, layer, L, repr(e)[:300])
    prn(f"AB done t={time.time() - T0:.1f}s")


try:
    _ab()
except Exception as _e:
    print("AB failed", repr(_e)[:500], flush=True)
'''
entries, labels = [], []
for t, p in zip(tags, files):
    entries.append(f"(kernel_fn_{t}, [])")
    labels.append(repr(f"{t}:{p.split('/')[-1].replace('.py', '')}"))
for tag, kvs in cfgs:
    sets = ", ".join(f"('{k}_{tag}', {v})" for k, v in kvs)
    entries.append(f"(kernel_fn_{tag}, [{sets}])")
    labels.append(repr(tag + ":" + ",".join(f"{k}={v}" for k, v in kvs)))
variants = ", ".join(entries)
names = ", ".join(labels)
harness = harness.replace("[VARIANTS]", "[" + variants + "]").replace("[NAMES]", "[" + names + "]")
text = header + "".join(parts) + "\n\ndef kernel_fn(data: Inputs) -> torch.Tensor:\n    return kernel_fn_A(data)\n" + harness
open(out, "w").write(text)
print("wrote", out, len(text), "bytes")
