# rd MINI at m=16 (MT=2, 128 CTAs x 18 rows) vs the current qkv m=16 pick (2,1,4,4, 50275|V: cluster-4 K split, 576 CTAs)
import os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/bal')
import reference as ref
from mini import pack_mini, stream_mini
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
B35, B23, B33 = 1 << 35, 1 << 23, 1 << 33
PICK = 50275 | B23
MINI = [1 + 32 + B23 + B35, 1 + 32 + 64 + B23 + B35, 1 + 2 + 1024 + 32 + 64 + B23 + B35, 1 + 32 + B23 + B35 + B33, 1 + 32 + 16 + B23 + B35]
xl = " ".join(f"RDX(2, 1, 16, 1, 8, {c})" for c in MINI) + f" RDX(2, 1, 4, 4, 8, {PICK})"
ext = load_inline("mini16a", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=f"#define RD_XLIST {xl}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED)["qkv_gate"]
N, K = w.shape
pk = pack_mini(w, sub.compress_bf16)
G, KB, WK = pk["G"], pk["KB"], 16
c = pk["comp"]
plan = sub.plan_rd_ve(G, KB, WK, 1, c["rows"].cpu(), c["cols"].cpu(), c["hb"].cpu(), c["lb"].cpu())
esc = torch.cat([plan.flatten(), pk["perm"]]).contiguous().to(dev)
units = stream_mini(pk["units"], pk["words"], G, KB, WK).to(dev)
uvei = stream_mini(pk["units"], pk["words"], G, KB, WK, rec=plan.contiguous().view(torch.uint8).view(G * WK, 64)).to(dev)
cf = sub.compress_bf16(w.contiguous())
S0 = N // 16
u0 = cf["units"].view(S0, 1, 4, 4, 8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(8, S0 * 16, 1536).contiguous().to(dev)
p0 = sub.plan_rd_ve(S0, KB, 4, 4, cf["rows"].cpu(), cf["cols"].cpu(), cf["hb"].cpu(), cf["lb"].cpu()).to(dev)
def run(code, x, out):
    if (code >> 35) & 1:
        vei = (code >> 33) & 1
        ext.rd_run(uvei if vei else units, x, out, esc, KB, pk["base"] | ((64 << 8) if vei else 0), 2, 1, 16, 1, 1, code)
    else:
        ext.rd_run(u0, x, out, p0, KB, cf["base"], 2, 1, 4, 4, 1, code)
bad = 0
for code in MINI + [PICK]:
    for trial in range(2):
        g = torch.Generator(device=dev).manual_seed(5 + trial)
        x = torch.randn((16, K), generator=g, device=dev)
        if trial:
            cols = c["cols"].tolist()
            for i in range(16):
                x[i].zero_(); x[i, cols[(i * 13) % len(cols)]] = 2.0 ** (3 + i % 5)
        x = x.to(torch.bfloat16)
        out = torch.empty((16, N), dtype=torch.bfloat16, device=dev)
        run(code, x, out); torch.cuda.synchronize()
        r = (x.double() @ w.double().t()).to(torch.bfloat16).double()
        d = float((out.double() - r).abs().max()) if trial else float((out.double() - r).norm() / r.norm())
        ok = (d == 0.0) if trial else d < 5e-3
        bad += not ok
        print(f"code {code} trial {trial}: {'max|d|' if trial else 'rel'} {d:.2e} {'OK' if ok else 'BAD'}", flush=True)
print("bad", bad)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gg): fn()
    torch.cuda.synchronize(); return gg
def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
x = torch.randn((16, K), device=dev).to(torch.bfloat16)
gs, keep = [], []
for code in MINI + [PICK]:
    out = torch.empty((16, N), dtype=torch.bfloat16, device=dev); keep.append(out)
    gs.append(graph(lambda code=code, out=out: run(code, x, out)))
allg = gs + [gfix]
tg(allg, 5)
res = [tg(allg, 41) for _ in range(5)]
for i, code in enumerate(MINI + [PICK]):
    v = sorted(r[i] - r[-1] for r in res)
    print(f"{statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  m=16 {'MINI' if code >> 35 & 1 else 'pick (2,1,4,4)'} code {code}", flush=True)
