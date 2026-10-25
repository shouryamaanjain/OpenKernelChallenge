# sk15 pooler m=1 ablations with timelines: which part of the prologue delays the first data?
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v35.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = open('/work/muse_bf16_proj/src/sk15.cu').read() + r'''
torch::Tensor sk_tl() {
  auto t = torch::empty({2048 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), sk15::tl, sizeof(sk15::tl), 0, cudaMemcpyDeviceToDevice);
  return t;
}'''
ext = load_inline("sk15abl", cpp_sources="""void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
torch::Tensor sk_tl();""", cuda_sources=src, functions=["sk15_run", "sk_tl"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DSK_ABL", "-DSK_TL"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
comp = sub.compress_bf16(W["pooler"])
S, KB = comp["S"], comp["KB"]
G = 128; spc = S // G
esc = sub.plan_sk15(S, KB, G, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()).cuda()
x = torch.randn((1, 8192), device='cuda').to(torch.bfloat16)
o = torch.empty((1, 4096), dtype=torch.bfloat16, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
abls = [0, 1, 32, 16, 48]
gs = []
for ab in abls:
    f = lambda ab=ab: ext.sk15_run(comp["units"], x, o, esc, KB, spc, comp["base"], comp["base"], G, 3, 2, 0, ab)
    f(); torch.cuda.synchronize()
    runs = []
    for rep in range(7):
        FL.sum(); torch.cuda.synchronize(); f(); torch.cuda.synchronize()
        d = ext.sk_tl().view(-1, 8)[:G, :5].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
    d = torch.stack(runs).median(dim=0).values
    print(f"abl {ab:2d}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(["start", "first", "loopend", "reduced", "end"])), flush=True)
    gs.append(graph(f))
ts = tgraphs(gs + [gfix])
print("graph times: " + " | ".join(f"abl {ab} {t - ts[-1]:.2f}" for ab, t in zip(abls, ts[:-1])))
