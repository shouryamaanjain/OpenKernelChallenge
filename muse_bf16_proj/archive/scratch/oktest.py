import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v34.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("okt", cpp_sources="void ok_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base, int64_t MT, int64_t NW, int64_t R);",
                  cuda_sources=open('/work/muse_bf16_proj/src/ok.cu').read(), functions=["ok_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
st = sub.prepare.__globals__  # module globals
comp = sub.compress_bf16(W["o"]); S, KB = comp["S"], comp["KB"]
rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
def plan_ok(NW):
    strip = rows // 16
    return sub._records(strip // NW, strip % NW, cols // 64, rows, cols, hb, lb, S // NW, NW=NW).cuda()
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
mstate = {}
keep = []
plans = {nw: plan_ok(nw) for nw in (4, 8)}
for m in (5, 8, 16, 32):
    MT = 8 if m <= 8 else (16 if m <= 16 else 32)
    data = ref.generate_input(m, "o", seed=9 + m); x = data["x"]
    gs, names = [], []
    for NW, R in ((4, 8), (4, 6), (8, 6)) if MT < 32 else ((4, 8), (4, 6), (8, 4)):
        o = torch.full((m, 8192), float('nan'), dtype=torch.bfloat16, device='cuda'); keep.append(o)
        f = lambda o=o, NW=NW, R=R: ext.ok_run(comp["units"], x, o, plans[NW], KB, S, comp["base"], MT, NW, R)
        f(); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, o, W)
        print(f"m={m} ok(MT={MT},NW={NW},R={R}): {'OK' if ok else 'BAD'} {msg[:80]}", flush=True)
        gs.append(graph(f)); names.append(f"ok{NW},{R}")
    o = torch.empty((m, 8192), dtype=torch.bfloat16, device='cuda'); keep.append(o)
    gs.append(graph(lambda o=o: torch.mm(x, W["o"].t(), out=o))); names.append("cublas")
    ts = tg(gs + [gfix])
    print(f"  m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
