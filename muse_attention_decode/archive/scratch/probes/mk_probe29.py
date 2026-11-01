# sub_probe29.py: H200 timelines of verify1 full on attn8q (module A = sub_v418tl, V1FQ (66,2) and (30,4)) and on attn8g3 V1F
# (module B = sub_v416v1ftl). kernel_fn = module B's (the production v416 path with stamps). Prints per-stamp CTA quantiles.
import re, sys
sys.argv = [sys.argv[0]]
def load(path, tag):
    src = open(path).read()
    import ast
    tree = ast.parse(src)
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for e in ([t] if isinstance(t, ast.Name) else list(getattr(t, "elts", []))):
                    if isinstance(e, ast.Name): names.add(e.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name): names.add(node.target.id)
    cut = src.index('CUDA_SRC = r"""')
    head, body = src[:cut], src[cut:]
    for n in sorted(names, key=len, reverse=True):
        body = re.sub(r"(?<![\w.])" + re.escape(n) + r"\b", n + "_" + tag, body)
    return head, body
hA, bA = load("sub_v418tl.py", "A")
hB, bB = load("sub_v416v1ftl.py", "B")
names8q = open("scratch/tl/names_8q_v418.json").read().strip()
namesg3 = open("scratch/tl/names_v1f_v416.json").read().strip()
harness = r'''

def kernel_fn(data: Inputs) -> torch.Tensor:
    return kernel_fn_B(data)


def _probe():
    import json, statistics, time
    T0 = time.time()
    import math
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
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

    data = gen(1, 80000, "full", 8)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    GHZ = 1.83
    def run(fn, PHget, names, label):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): fn(data); fn(data)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn(data)
        PH = PHget()
        acc = {k: [] for k in names}
        tot = []
        x = torch.zeros(1, device=dev)
        for r in range(25):
            flush.sum(); PH.zero_(); torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            tot.append(a.elapsed_time(b) * 1e3)
            P = PH.view(-1, 64).cpu().double(); P = P[P[:, 0] > 0]
            for k in names:
                m = P[:, k] > 0
                if m.any(): acc[k].append(((P[m, k] - P[m, 0]) / (GHZ * 1000)).tolist())
        print(f"PR29 {label}: graph replay p50 {statistics.median(tot):.2f} us; per-CTA us since own start (min/p10/p50/p90/max)", flush=True)
        for k, n in names.items():
            if not acc[k]: continue
            def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
            row = [statistics.median(q(v, f) for v in acc[k]) for f in (0, 0.1, 0.5, 0.9, 1.0)]
            print(f"PR29   {k:2d} {n:28s} " + " ".join(f"{x:7.3f}" for x in row) + f"  n={len(acc[k][0])}", flush=True)
    n8 = {int(k): v for k, v in json.loads(NAMES8Q).items()}
    ng = {int(k): v for k, v in json.loads(NAMESG3).items()}
    run(kernel_fn_B, _ph_B, ng, "attn8g3 V1F (production)")
    for kc in [(66, 2), (30, 4)]:
        globals()["V1FQ_A"] = kc
        run(kernel_fn_A, _ph_A, n8, f"attn8q V1FQ={kc}")
    print(f"PR29 done t={time.time() - T0:.1f}s", flush=True)


try:
    _probe()
except Exception as _e:
    print("PR29 failed", repr(_e)[:500], flush=True)
'''.replace("NAMES8Q", repr(names8q)).replace("NAMESG3", repr(namesg3))
text = hB + "\n# ======== module A: sub_v418tl.py\n" + bA + "\n# ======== module B: sub_v416v1ftl.py\n" + bB + harness
open("sub_probe29.py", "w").write(text)
print("wrote sub_probe29.py", len(text))
