# MINI ablation timing (H100): RD_MINI_ABL 0 / 1 (no mma) / 3 (no decode, no mma) / 7 (no mini loads either)
import os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/bal')
import reference as ref
from mini import pack_mini, stream_mini
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
B35 = 1 << 35
P1, P8 = 8388725, 8389349
# MINI variants: as the picks (no order points, bit 6), with order points (bit 6 cleared), + order point after decode (bit 18)
V1 = [P1 - 4 + B35]
V8 = [P8 - 4 + B35]
codes = V1 + V8
xl = " ".join(f"RDX(1, 1, 16, 1, 8, {c})" for c in codes + [P1, P8])
exts = {}
for abl in (0, 1):
    exts[abl] = load_inline(f"miniabl{abl}", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=f"#define RD_MINI_ABL {abl}\n#define RD_XLIST {xl}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED)["qkv_gate"]
N, K = w.shape
pk = pack_mini(w, sub.compress_bf16)
G, KB, WK = pk["G"], pk["KB"], 16
units = stream_mini(pk["units"], pk["words"], G, KB, WK).to(dev)
c = pk["comp"]
plan = sub.plan_rd_ve(G, KB, WK, 1, c["rows"].cpu(), c["cols"].cpu(), c["hb"].cpu(), c["lb"].cpu())
esc = torch.cat([plan.flatten(), pk["perm"]]).contiguous().to(dev)
cf = sub.compress_bf16(w.contiguous())
S0 = N // 16
u0 = cf["units"].view(S0, 1, 1, WK, 8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(8, S0 * WK, 1536).contiguous().to(dev)
p0 = sub.plan_rd_ve(S0, KB, WK, 1, cf["rows"].cpu(), cf["cols"].cpu(), cf["hb"].cpu(), cf["lb"].cpu()).to(dev)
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
gs, names, keep = [], [], []
for m, vs, base in ((1, V1, P1), (8, V8, P8)):
    x = torch.randn((m, K), device=dev).to(torch.bfloat16)
    out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
    keep.append((x, out))
    gs.append(graph(lambda x=x, out=out, base=base: exts[0].rd_run(u0, x, out, p0, KB, cf["base"], 1, 1, 16, 1, 1, base))); names.append(f"m={m} base")
    for code in vs:
        for abl, e in exts.items():
            gs.append(graph(lambda e=e, x=x, out=out, code=code: e.rd_run(units, x, out, esc, KB, pk["base"], 1, 1, 16, 1, 1, code))); names.append(f"m={m} MINI code {code} abl {abl}")
allg = gs + [gfix]
tg(allg, 5)
res = [tg(allg, 41) for _ in range(5)]
for i, n_ in enumerate(names):
    v = sorted(r[i] - r[-1] for r in res)
    print(f"{statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
