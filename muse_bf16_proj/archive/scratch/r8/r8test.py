# r8 (8-row strips, swapped mma operands) correctness (probe rows at escape columns bit-exact) + graph timing
# usage: r8test.py layer:m:NW[:OB] ...
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/r8')
import reference as ref
from r8host import compress_r8, plan_r8
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v60.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline(os.environ.get("R8NAME", "r8t1"), cpp_sources="void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);",
                  cuda_sources=open('/work/muse_bf16_proj/src/r8.cu').read(), functions=["r8_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-Xptxas=-v"], verbose=os.environ.get("R8VERB") == "1")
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
    pr = spec_.split(':')
    layer, m, NW = pr[0], int(pr[1]), int(pr[2])
    OB = int(pr[3]) if len(pr) > 3 else 1
    w = W[layer]
    if layer == "unpooler": w = w[:1024]
    n, k = w.shape
    if (layer, n) not in cache: cache[(layer, n)] = compress_r8(w.contiguous(), sub._d9)
    cp = cache[(layer, n)]
    esc = plan_r8(cp["S8"], cp["KH"], NW, cp["rows"], cp["cols"], cp["hb"]).cuda()
    x = ref.generate_input(m, layer, seed=7)["x"].clone()
    cols = cp["cols"]
    for i in range(0, m, 2):          # probe rows at escape columns: outputs must be the weight column, exactly
        x[i] = 0; x[i, int(cols[i * 37 % len(cols)])] = 4.0
    refo = x.double() @ w.double().t()
    prow = ((x != 0).sum(1) == 1).nonzero().flatten()
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, x]
    f = lambda: ext.r8_run(cp["units"], x, o, esc, cp["base"], NW, OB)
    f(); torch.cuda.synchronize()
    err = float((o.double() - refo).norm() / refo.norm())
    exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16)))
    ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg([graph(f), graph(lambda: torch.mm(x, w.t(), out=ob)), gfix]) for _ in range(3)]
    t = statistics.median(r[0] - r[2] for r in res); tc = statistics.median(r[1] - r[2] for r in res)
    print(f"{layer} m={m} r8 NW={NW} OB={OB} err={err:.1e} exact={exact} probes={len(prow)} t={t:.2f} cublas={tc:.2f}", flush=True)
