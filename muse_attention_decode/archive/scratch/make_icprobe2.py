# (icache probe variant of make_ab.py) Build one check-run file that holds several submission variants (top-level names suffixed _A, _B, ...) and, at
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


    import torch.utils.cpp_extension as _ce
    _lines = []
    for _i in range(16384):
        _lines.append(f"x{_i % 4} = fmaf(x{_i % 4}, a, {(_i * 0.000123 + 0.5):.6f}f);")
    _ev_src = ("__global__ void evict_k(float* out, float a) {\n float x0 = threadIdx.x, x1 = x0 + 1.f, x2 = x0 + 2.f, x3 = x0 + 3.f;\n"
               + "\n".join(_lines) + "\n if (x0 + x1 + x2 + x3 == 1234.5f) out[0] = x0;\n}\n"
               "void evict(torch::Tensor out) { evict_k<<<264, 128>>>(out.data_ptr<float>(), 0.999f); }\n")
    _evm = _ce.load_inline("icp_evict", cpp_sources="void evict(torch::Tensor out);", cuda_sources=_ev_src,
                           functions=["evict"], extra_cuda_cflags=["-O1", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    _evbuf = torch.zeros(4, device=dev)
    def evict():
        _evm.evict(_evbuf)
    evict(); torch.cuda.synchronize()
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
    shapes = [(1, "sliding", 1, "fixed"), (1, "full", 1, "fixed"), (1, "sliding", 8, "fixed"), (1, "full", 8, "fixed"),
              (16, "sliding", 1, "agentic"), (16, "sliding", 8, "agentic"), (32, "sliding", 8, "agentic")]
    prn("AB", torch.cuda.get_device_name(), " | ".join(names))
    for (B, layer, L, spread) in shapes:
        try:
            d = gen(B, 80000, layer, L, spread)
            outs = [f(d).clone() for f in fns]
            for k in range(1, len(outs)):
                err = ((outs[k].float() - outs[0].float()).norm() / outs[0].float().norm()).item()
                if err > 2e-2:
                    prn(f"  !! {names[k]} differs on {B} {layer} L{L}: {err:.2e}")
            gs = [graph(lambda f=f: f(d)) for f in fns]
            d2 = gen(B, 80000, layer, L, spread, seed=7)
            gs2 = [graph(lambda f=f: f(d2)) for f in fns]
            reps = 40 if layer == "sliding" or B == 1 else 10
            # modes: 0 cold (flush, replay), 1 code-warm (flush, replay on another input, replay), 2 all-warm (replay twice)
            ts = [[[] for _ in gs] for _ in range(4)]
            tb = []
            for rep in range(reps):
                order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
                for mode in (0, 1, 2, 3):
                    for k in order:
                        if mode == 3:
                            evict()
                        flush.sum()
                        if mode == 1:
                            gs2[k].replay()
                        elif mode == 2:
                            gs[k].replay()
                        a = torch.cuda.Event(enable_timing=True)
                        b = torch.cuda.Event(enable_timing=True)
                        a.record(); gs[k].replay(); b.record()
                        torch.cuda.synchronize()
                        ts[mode][k].append(a.elapsed_time(b) * 1e3)
                flush.sum()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record(); gbase.replay(); b.record()
                torch.cuda.synchronize()
                tb.append(a.elapsed_time(b) * 1e3)
            base = statistics.median(tb)
            for k in range(len(gs)):
                m = [statistics.median(ts[mode][k]) - base for mode in range(4)]
                prn(f"IC {('verify' if L == 8 else 'decode'):6s}{B:3d} {layer:8s} {names[k]:28s} flush {m[0]:7.2f}  evict+flush {m[3]:7.2f}  code-warm {m[1]:7.2f}  all-warm {m[2]:7.2f}")
            del d2, gs2
            del d, gs, outs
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
