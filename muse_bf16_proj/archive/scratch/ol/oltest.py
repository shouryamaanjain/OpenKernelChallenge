import os, sys, statistics, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
e = load_inline("ol_t1", cpp_sources="void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);",
                cuda_sources=open('/work/muse_bf16_proj/src/ol.cu').read(), functions=["ol_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
W = ref.generate_weights(ref.WEIGHTS_SEED)["o"].contiguous()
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
keep = []
for m, nt in [(32, 32), (16, 16), (24, 32), (9, 16)]:
    x = ref.generate_input(m, "o", seed=7)["x"]
    refo = x.double() @ W.double().t()
    o = torch.empty((m, 8192), dtype=torch.bfloat16, device='cuda'); ob = torch.empty_like(o); keep += [o, ob, x]
    f = lambda o=o, x=x, nt=nt: e.ol_run(W, x, o, nt)
    f(); torch.cuda.synchronize()
    err = float((o.double() - refo).norm() / refo.norm()); errb = float((torch.mm(x, W.t()).double() - refo).norm() / refo.norm())
    gs = [graph(f), graph(lambda x=x, ob=ob: torch.mm(x, W.t(), out=ob))]
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg(gs + [gfix]) for _ in range(3)]
    med = [statistics.median(r[i] - r[-1] for r in res) for i in range(2)]
    print(f"o m={m} NT={nt}: ol {med[0]:.2f} err={err:.1e} (cublas err {errb:.1e}) | cublas {med[1]:.2f}", flush=True)
