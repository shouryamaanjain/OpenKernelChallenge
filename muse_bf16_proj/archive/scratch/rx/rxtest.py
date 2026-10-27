# rx (x-resident rd) vs rd: exactness (probe rows at escape columns) + cold-L2 graph timing.
# usage: rxtest.py layer:m:rx:MT,ST,WK,CS,WR  layer:m:rd:MT,ST,WK,CS,D9 ...
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v72.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
KBS = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
cfgs = []
for a in sys.argv[1:]:
    layer, m, kind, c = a.split(':')
    cfgs.append((layer, int(m), kind, [int(v) for v in c.split(',')]))
xl = []
for layer, m, kind, c in cfgs:
    if kind == "rd":
        MT, ST, WK, CS, D9 = c
        KB = KBS[layer]
        kuc = KB // (CS * WK) if (D9 >> 5) & 1 else 0
        xl.append(f"RDX({MT}, {ST}, {WK}, {CS}, {kuc}, {D9})")
rxl = []
for layer, m, kind, c in cfgs:
    if kind == "rx":
        MT, ST, WK, CS, WR = c
        KU = KBS[layer] // (CS * WK)
        rxl.append(f"X({MT}, {ST}, {WK}, {CS}, {WR}, {KU})")
HDR = "#define RD_XLIST " + " ".join(xl) + "\n#define RX_LIST(X) " + " ".join(dict.fromkeys(rxl)) + "\n"
CPP = ("void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\n"
       "void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR);")
src = HDR + open('/work/muse_bf16_proj/src/rd.cu').read() + "\n" + open('/work/muse_bf16_proj/src/rx.cu').read()
ext = load_inline(os.environ.get("RXNAME", "rxtest1"), cpp_sources=CPP, cuda_sources=src, functions=["rd_run", "rx_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_SMALLM", "-DRD_ER4", "-DRD_ESR=16", "-DD9_LAYOUT", "-DRD_KUC", "-DRD_NO_LEGACY", "-Xptxas=-v" if os.environ.get("PTXV") else "-O3"], verbose=False)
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
keep, cache, groups = [], {}, {}
for layer, m, kind, c in cfgs:
    w = W[layer]
    if layer == "unpooler" and m <= 8: w = w[:1024]
    n, k = w.shape
    if (layer, n) not in cache: cache[(layer, n)] = sub.compress_bf16(w.contiguous())
    comp = cache[(layer, n)]
    S, KB = n // 16, comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    x = ref.generate_input(m, layer, seed=7)["x"].clone()
    ecols = cols[:max(1, m // 2)].tolist()
    for i, cc in enumerate(ecols[:m]):
        if i % 2 == 0: x[i] = 0; x[i, cc] = 4.0     # probe rows at escape columns: outputs must equal the column exactly
    refo = x.double() @ w.double().t()
    prow = ((x != 0).sum(1) == 1).nonzero().flatten()
    if kind == "rd":
        MT, ST, WK, CS, D9 = c; WR = 1 << ((D9 >> 11) & 3)
    else:
        MT, ST, WK, CS, WR = c
    KU = KB // CS // WK
    ust = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    pr = sub.plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0]
    assert bool((pr[:, 16:] == -1).all()), "more than 16 escape records in a warp"
    esc = pr[:, :16].contiguous().cuda()
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, ust, x]
    if kind == "rd":
        f = lambda o=o, esc=esc, ust=ust, x=x, c=c: ext.rd_run(ust, x, o, esc, KB, comp["base"], c[0], c[1], c[2], c[3], 1, c[4])
    else:
        f = lambda o=o, esc=esc, ust=ust, x=x, c=c: ext.rx_run(ust, x, o, esc, KB, comp["base"], c[0], c[1], c[2], c[3], c[4])
    try:
        f(); torch.cuda.synchronize()
    except RuntimeError as e_:
        print("skip", layer, m, kind, c, str(e_)[:160]); continue
    err = float((o.double() - refo).norm() / refo.norm())
    exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
    groups.setdefault((layer, m), []).append((f"{kind}{tuple(c)} err={err:.1e} exact={exact}", graph(f)))
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for (layer, m), items in groups.items():
        gs = [g for _, g in items]
        res = [tg(gs + [gfix]) for _ in range(3)]
        tf = statistics.median(r[-1] for r in res)
        print(f"{layer} m={m}: " + " | ".join(f"{nm} {statistics.median(r[i] for r in res) - tf:.2f}" for i, (nm, _) in enumerate(items)), flush=True)
