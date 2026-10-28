# xq (src/m32_body.cu) correctness + judge-style timing on the local GPU (agent_m32).
# usage (container): python scratch/agent_m32/xqtest.py layer:m:NT:NWG:CL:KQ:GW:WS:XC:XS:XR[:ABL] ...
#   env BASE=1 also times the current v98 picks (wq / ol) of the same layer:m; TL=1 prints per-CTA timelines;
#   REPS (41), ROUNDS (3); NOCHK=1 skips the exactness checks.
import os, sys, statistics, time, importlib.util
import torch
sys.path.insert(0, '/work/muse_bf16_proj')
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m32')
import reference as ref
from torch.utils.cpp_extension import load_inline
import xq_host
ROOT = '/work/muse_bf16_proj'
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
spec = importlib.util.spec_from_file_location('sub', ROOT + '/sub_v98.py')
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

specs = []
for s in sys.argv[1:]:
    p = s.split(':')
    layer = p[0]
    v = list(map(int, p[1:]))
    m, cfg = v[0], v[1:]
    if len(cfg) == 9:
        cfg.append(0)
    specs.append((layer, m, tuple(cfg)))   # cfg = NT NWG CL KQ GW WS XC XS XR ABL


def xq_source(cfgs):
    lst = "#define XQ_LIST(X) " + " ".join("X(%s)" % ", ".join(map(str, c)) for c in sorted(set(cfgs))) + "\n"
    body = open(os.environ.get("XQBODY", ROOT + '/src/m32_body.cu')).read()
    body = body.replace('// @@WGRS@@', open(ROOT + '/src/wgrs.inc').read())
    return lst + body


t0 = time.time()
src = xq_source([c for _, _, c in specs])
name = "xq_" + str(abs(hash(src + os.environ.get("XQFLAGS", ""))) % 10 ** 10)
ext = load_inline(name, cpp_sources="void xq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor vek, int64_t base, torch::Tensor cfg, torch::Tensor dbg);",
                  cuda_sources=src, functions=["xq_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-Xptxas=-v"] + os.environ.get("XQFLAGS", "").split(),
                  extra_ldflags=["-lcuda"], verbose=os.environ.get("VERB") == "1")
print(f"compiled xq in {time.time() - t0:.0f}s", flush=True)

W = ref.generate_weights(int(os.environ.get('WSEED', ref.WEIGHTS_SEED)))
dev = 'cuda'
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nodbg = torch.zeros(0, dtype=torch.int64, device=dev)


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g


def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def inputs(m, seed, outliers, K):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, K), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(K, generator=g, device=dev)[: max(1, K // 100)]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(K, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def probe_x(w, m):
    K = w.shape[1]
    cols = (torch.argsort(w.float().abs().flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.zeros((m, K), device=dev)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=dev))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def check(fn, w, m):
    xp = probe_x(w, m)
    rp = (xp.double() @ w.double().t()).to(torch.bfloat16).double()
    out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
    for _ in range(3):
        out.fill_(float("nan")); fn(xp, out); torch.cuda.synchronize()
        d = float((out.double() - rp).abs().nan_to_num(1e30).max())
        if d != 0.0:
            return False, f"probe rows not exact (max |diff| {d:.2e})"
    worst = 0.0
    for sd, outl in ((11, False), (13, True)):
        x = inputs(m, sd, outl, w.shape[1])
        r = x.double() @ w.double().t()
        for _ in range(2):
            out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
            o = out.double()
            if not bool(torch.isfinite(o).all()):
                return False, "NaN/Inf"
            err = float((o - r).norm() / r.norm())
            rows = (o - r).norm(dim=1) / torch.maximum(r.norm(dim=1), 0.1 * r.norm(dim=1).mean())
            worst = max(worst, err)
            if not (err <= 1e-2 and float(rows.max()) <= 5e-2):
                return False, f"err {err:.2e} row {float(rows.max()):.2e}"
    return True, f"exact probes, relL2 {worst:.2e}"


cache = {}


def xq_runner(layer, cfg, dbg=None):
    NT, NWG, CL, KQ, GW, WS, XC, XS, XR, ABL = cfg
    w = W[layer].contiguous()
    if ('cn', layer) not in cache:
        cache[('cn', layer)] = sub.compress_nat(w)
    cn = cache[('cn', layer)]
    key = (layer, NWG, CL, KQ, GW)
    if key not in cache:
        cache[key] = xq_host.xq_pack(cn, w, NWG, CL, KQ, GW)
    pk = cache[key]
    cfg_t = torch.tensor(cfg, dtype=torch.int64)
    d = nodbg if dbg is None else dbg
    return lambda x, out: ext.xq_run(pk['stream'], x, out, pk['esc'], pk['vek'], cn['base'], cfg_t, d), pk


rows = []
named = []
keep = []
for layer, m, cfg in specs:
    w = W[layer].contiguous()
    n, K = w.shape
    fn, pk = xq_runner(layer, cfg)
    nm = f"xq {layer} m={m} {cfg}"
    if cfg[9]:
        x = inputs(m, 3, False, K); out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        fn(x, out); torch.cuda.synchronize(); msg = "DIAG"
    elif os.environ.get("NOCHK"):
        msg = "unchecked"
    else:
        ok, msg = check(fn, w, m)
        if not ok:
            print(f"FAIL {nm}: {msg}", flush=True)
            continue
    msg += f" (esc/warp max {pk['max_warp']}, /CTA max {pk['max_cta']})"
    x = inputs(m, 3, False, K); out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    keep += [x, out]
    named.append((nm, msg, graph(lambda fn=fn, x=x, out=out: fn(x, out))))

if os.environ.get("BASE"):
    # current v98 picks via the submission module's own runner (same run, same graphs / flush)
    import base98
    keys = sorted({(layer, m) for layer, m, _ in specs})
    brun = base98.load(W, keys)
    for layer, m in keys:
        w = W[layer]
        n, K = w.shape
        x = inputs(m, 3, False, K); out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep += [x, out]
        brun(layer, m, x, out); torch.cuda.synchronize()
        r_ = x.double() @ w.double().t()
        e_ = float((out.double() - r_).norm() / r_.norm())
        named.append((f"v98 {layer} m={m} {base98.PICKS[(layer, m)][0]}", f"relL2 {e_:.1e}",
                      graph(lambda layer=layer, m=m, x=x, out=out: brun(layer, m, x, out))))

z = torch.zeros(1, device=dev)
gfix = graph(lambda: z.add_(1))
gs = [g for _, _, g in named] + [gfix]
RN, RR = int(os.environ.get("REPS", 41)), int(os.environ.get("ROUNDS", 3))
tg(gs, 5)
res = [tg(gs, RN) for _ in range(RR)]
tf = statistics.median(r[-1] for r in res)
print(f"gfix {tf:.2f} us; t = graph - gfix, median of {RR} x {RN}")
for i, (nm, msg, _) in enumerate(named):
    v = [r[i] - r[-1] for r in res]
    print(f"{statistics.median(v):7.2f} [{min(v):6.2f}..{max(v):6.2f}] {nm}  {msg}", flush=True)

if os.environ.get("TL"):
    for layer, m, cfg in specs:
        w = W[layer]
        n, K = w.shape
        G = (n // (64 * cfg[1])) * cfg[2]
        dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
        fn, _ = xq_runner(layer, cfg, dbg)
        x = inputs(m, 3, False, K); out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        g = graph(lambda: fn(x, out))
        vals = []
        for _ in range(9):
            dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
            a_ = dbg.view(G, 16).double()
            t0_ = a_[:, 0].min()
            vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
        v = torch.stack(vals).nanmedian(dim=0).values
        names = {1: "first", 2: "loop", 10: "lastph", 3: "ve", 4: "kq", 6: "xchg", 7: "end", 9: "stg"}

        def st3(k):
            col = v[:, k]
            col = col[~torch.isnan(col)]
            return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
        print(f"TL xq {layer} m={m} {cfg}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 10, 3, 4, 6, 9, 7)), flush=True)
