# is qkv (144 strips on 132 SMs) load-imbalanced? time rd (1,1,16,1,229) on the first 2112 / 2304 / 2048 rows of qkv
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v72.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);"
cfgs = [(1, 1, 16, 1, 229), (1, 1, 4, 4, 549)]
src = "#define RD_XLIST " + " ".join(f"RDX({a}, {b}, {c}, {d}, {128 // (c * d)}, {e})" for a, b, c, d, e in cfgs) + "\n" + open('/work/muse_bf16_proj/src/rd.cu').read()
ext = load_inline("qkvbal1", cpp_sources=CPP, cuda_sources=src, functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ER4", "-DRD_ESR=16", "-DD9_LAYOUT", "-DRD_NO_LEGACY"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)["qkv_gate"]
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=41):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
items, keep = [], []
for rows in (2048, 2112, 2304, 2560):
    w = (W[:rows] if rows <= 2304 else torch.cat([W, W[:rows - 2304]])).contiguous()
    comp = sub.compress_bf16(w)
    S, KB = rows // 16, comp["KB"]
    x = ref.generate_input(1, "qkv_gate", seed=7)["x"]
    for c in cfgs:
        MT, ST, WK, CS, D9 = c
        KU = KB // CS // WK
        ust = comp["units"][:S].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        pr = sub.plan_rd(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu(), 1)[:, :, 0]
        esc = pr[:, :16].contiguous().cuda()
        o = torch.empty((1, rows), dtype=torch.bfloat16, device='cuda'); keep += [ust, esc, o, x]
        f = lambda ust=ust, esc=esc, o=o, x=x, c=c, KB=KB, b=comp["base"]: ext.rd_run(ust, x, o, esc, KB, b, c[0], c[1], c[2], c[3], 1, c[4])
        f(); torch.cuda.synchronize()
        items.append((rows, c, graph(f)))
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    res = [tg([g for _, _, g in items] + [gfix]) for _ in range(3)]
tf = statistics.median(r[-1] for r in res)
for i, (rows, c, _) in enumerate(items):
    t = statistics.median(r[i] for r in res) - tf
    print(f"rows {rows} ({rows // 16} strips) cfg {c}: {t:.2f} us  -> {rows * 8192 * 1.5 / t / 1e6:.2f} TB/s (12-bit bytes)")
