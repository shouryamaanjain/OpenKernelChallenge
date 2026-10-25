import os, sys, time, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
inc = '/opt/sglang/lib/python3.12/site-packages/flashinfer/data/cutlass/include'
inc2 = '/opt/sglang/lib/python3.12/site-packages/flashinfer/data/cutlass/tools/util/include'
t0 = time.time()
ext = load("ctb", sources=['/work/muse_bf16_proj/scratch/cutlass_test/ct.cu'], extra_include_paths=[inc, inc2],
           extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "-DNDEBUG"], verbose=False)
print(f"compile {time.time() - t0:.0f}s", flush=True)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
ws = torch.zeros(256 << 20, dtype=torch.uint8, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=21):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
for m in (128, 256):
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = W[layer].contiguous(); n = w.shape[0]
        x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
        refo = x.double() @ w.double().t()
        gs, names = [], []
        o0 = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o0)
        gs.append(graph(lambda: torch.mm(x, w.t(), out=o0))); names.append("cublas")
        for tile in (0, 1, 2):
            for mode, splits in ((0, 1), (1, 1), (2, 2), (2, 4), (3, 1)):
                o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o)
                f = lambda o=o, tile=tile, mode=mode, splits=splits: ext.ct_run(x, w, o, ws, tile, mode, splits)
                try:
                    f(); torch.cuda.synchronize()
                except Exception as e:
                    continue
                err = float((o.double() - refo).norm() / refo.norm())
                if err > 5e-3: print("bad", layer, m, tile, mode, err); continue
                gs.append(graph(f)); names.append(f"t{tile}m{mode}s{splits}")
        ts = tg(gs + [gfix])
        res = sorted(zip([t - ts[-1] for t in ts[:-1]], names))
        print(f"{layer:9s} m={m}: cublas {ts[0]-ts[-1]:.2f} | best: " + " ".join(f"{nm} {t:.2f}" for t, nm in res[:5]), flush=True)
