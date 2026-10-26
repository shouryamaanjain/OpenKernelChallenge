# rd (register-direct) correctness + timing vs cuBLAS for m <= 32
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
sys.path.insert(0, '/work/muse_bf16_proj/scratch')
from d9 import units_d9
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v37.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);"
ext = load_inline("rdt8", cpp_sources=CPP, cuda_sources=open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_MORE"], verbose=False)
ext4 = load_inline("rdt8e4", cpp_sources=CPP, cuda_sources=open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_MORE", "-DRD_ER4"], verbose=False)
def plan_rd(S, KB, WK, CS, rows, cols, hb, lb, RT=1):
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]; KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    # warp w: units [w KBc // WK, (w + 1) KBc // WK)
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    return sub._records((strip // RT) * CS + rank, w, n * RT + strip % RT, rows, cols, hb, lb, S // RT * CS, WK)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=25):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
cache = {}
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
    x = ref.generate_input(m, layer, seed=7)["x"] if not (layer == "unpooler" and m <= 8) else ref.generate_input(m, layer, seed=7)["x"]
    refo = x.double() @ w.double().t()
    gs, names = [], []
    for cfg in cfgs:
        vals = [int(v) for v in cfg.split(',')]
        MT, ST, WK, CS = vals[:4]
        RT = vals[4] if len(vals) > 4 else 1
        D9 = vals[5] if len(vals) > 5 else 0
        esc = plan_rd(S, KB, WK, CS, rows, cols, hb, lb, RT).cuda()
        KU = KB // CS // WK
        assert KU * CS * WK == KB
        if (layer, n, WK, CS, RT) not in cache:
            cache[(layer, n, WK, CS, RT)] = comp["units"][:S].view(S // RT, RT, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        ust = cache[(layer, n, WK, CS, RT)]
        if D9:
            if (layer, n, WK, CS, RT, 9) not in cache: cache[(layer, n, WK, CS, RT, 9)] = units_d9(ust)
            ust = cache[(layer, n, WK, CS, RT, 9)]
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc]
        esc4 = esc[:, :, 0].contiguous(); keep.append(esc4)
        for tag, e_, esc_ in (("", ext, esc), ("e4", ext4, esc4)):
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o)
            f = lambda o=o, esc_=esc_, e_=e_, MT=MT, ST=ST, WK=WK, CS=CS, ust=ust, RT=RT, D9=D9: e_.rd_run(ust, x, o, esc_, KB, comp["base"], MT, ST, WK, CS, RT, D9)
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            prb = float((o[::8].double() - refo[::8]).abs().max()) if m >= 8 else 0.0
            names.append(f"rd{tag}{(MT, ST, WK, CS, RT, D9)} err {err:.1e}"); gs.append(graph(f))
    ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
    gs.append(graph(lambda: torch.mm(x, w.t(), out=ob))); names.append("cublas")
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = tg(gs + [gfix])
    print(f"{layer} m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
