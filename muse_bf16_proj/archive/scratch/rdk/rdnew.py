# new rd candidate codes: exactness (probe rows bit-exact, rel-L2) + graph timing vs the current picks (H100)
# usage: RDX="RDX(...) ..." rdnew.py layer:m:MT,ST,WK,CS,D9[:...] ...
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v55.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);"
SRC = open('/work/muse_bf16_proj/src/rd.cu').read()
HDR = ("#define RD_XLIST " + os.environ["RDX"] + "\n") if os.environ.get("RDX") else ""
ext = load_inline(os.environ.get("RDNAME", "rdnew1"), cpp_sources=CPP, cuda_sources=HDR + SRC, functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_SMALLM", "-DRD_ER4", "-DD9_LAYOUT"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep, cache = [], {}
for spec_ in sys.argv[1:]:
    layer, m, *cfgs = spec_.split(':')
    m = int(m)
    w = W[layer]
    if layer == "unpooler" and m <= 8: w = w[:1024]
    n, k = w.shape
    if (layer, n) not in cache: cache[(layer, n)] = sub.compress_bf16(w.contiguous())
    comp = cache[(layer, n)]
    S, KB = n // 16, comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    x = ref.generate_input(m, layer, seed=7)["x"]
    # extra probe rows at escape columns: their outputs must equal the weight column exactly
    x = x.clone()
    ecols = cols[:max(1, m // 2)].tolist()
    for i, c in enumerate(ecols[:m]):
        if i % 2 == 0:
            x[i] = 0; x[i, c] = 4.0
    refo = x.double() @ w.double().t()
    prow = ((x != 0).sum(1) == 1).nonzero().flatten()
    gs, names = [], []
    for cfg in cfgs:
        MT, ST, WK, CS, D9 = [int(v) for v in cfg.split(',')]
        KU = KB // CS // WK
        WR = 1 << ((D9 >> 11) & 3)
        esc = sub.plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0].contiguous().cuda()
        if (layer, n, WK, CS, WR) not in cache:
            cache[(layer, n, WK, CS, WR)] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        ust = cache[(layer, n, WK, CS, WR)]
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc]
        f = lambda o=o, esc=esc, MT=MT, ST=ST, WK=WK, CS=CS, ust=ust, D9=D9: ext.rd_run(ust, x, o, esc, KB, comp["base"], MT, ST, WK, CS, 1, D9)
        try:
            f(); torch.cuda.synchronize()
        except RuntimeError as e_:
            print("skip", cfg, str(e_)[:80]); continue
        err = float((o.double() - refo).norm() / refo.norm())
        exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
        ok = err < 5e-3 and exact
        names.append(f"({MT},{ST},{WK},{CS},{D9}){'' if ok else ' BAD %.1e exact=%s' % (err, exact)}"); gs.append(graph(f))
    res = []
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for rnd in range(3):
            ts = tg(gs + [gfix]); res.append([t - ts[-1] for t in ts[:-1]])
    med = [statistics.median(r[i] for r in res) for i in range(len(names))]
    print(f"{layer} m={m} probes={len(prow)}: " + " | ".join(f"{nm} {t:.2f}" for nm, t in zip(names, med)), flush=True)
