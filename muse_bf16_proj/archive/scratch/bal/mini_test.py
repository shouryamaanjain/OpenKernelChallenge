# rd MINI exactness + H100 timing vs the current qkv m=1 / m=8 picks (144 CTAs)
# usage (container, GPU lock for timing): python scratch/bal/mini_test.py
import os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/bal')
import reference as ref
from mini import pack_mini, stream_mini
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
B35, B33, B31 = 1 << 35, 1 << 33, 1 << 31
P1, P8 = 8388725, 8389349                       # v87 qkv m=1 (CP2 117|V) / m=8 (NE 741|V) picks
M1 = [P1 - 4 + B35, P1 + B35, P1 - 4 + B35 + B33, P1 - 4 + B35 + B31]
M8 = [P8 - 4 + B35, P8 + B35, P8 - 4 + B35 + B33, P8 - 4 + B35 + B31]
BASE = [P1, P1 + B33, P8, P8 + B33]
xl = " ".join(f"RDX(1, 1, 16, 1, 8, {c})" for c in M1 + M8 + BASE)
ext = load_inline("minit1", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=f"#define RD_XLIST {xl}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
dev = 'cuda'
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W["qkv_gate"]
N, K = w.shape
# MINI packing
pk = pack_mini(w, sub.compress_bf16)
G, KB = pk["G"], pk["KB"]
WK = 16
units = stream_mini(pk["units"], pk["words"], G, KB, WK).to(dev)
c = pk["comp"]
plan = sub.plan_rd_ve(G, KB, WK, 1, c["rows"].cpu(), c["cols"].cpu(), c["hb"].cpu(), c["lb"].cpu())
esc = torch.cat([plan.flatten(), pk["perm"]]).contiguous().to(dev)
rec_ = plan.contiguous().view(torch.uint8).view(G * WK, 64).to(dev)
uvei = stream_mini(pk["units"], pk["words"], G, KB, WK, rec=rec_).to(dev)
# baseline (144 CTAs) packing
cf = sub.compress_bf16(w.contiguous())
S0 = N // 16
u0 = cf["units"].view(S0, 1, 1, WK, 8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(8, S0 * WK, 1536).contiguous().to(dev)
p0 = sub.plan_rd_ve(S0, KB, WK, 1, cf["rows"].cpu(), cf["cols"].cpu(), cf["hb"].cpu(), cf["lb"].cpu()).to(dev)
r0 = p0.contiguous().view(torch.uint8).view(u0.shape[1], 64)
u0v = torch.cat([torch.cat([u0[0], r0], dim=1).flatten(), u0[1:].flatten()]).contiguous()
print("MINI: G", G, "mini rows", 2 * G, "base", pk["base"], cf["base"], "stream bytes", units.numel(), uvei.numel(), "main escapes", c["rows"].numel(), flush=True)
def run(code, x, out):
    vei = (code >> 33) & 1
    if (code >> 35) & 1:
        ext.rd_run(uvei if vei else units, x, out, esc, KB, pk["base"] | ((64 << 8) if vei else 0), 1, 1, 16, 1, 1, code)
    else:
        ext.rd_run(u0v if vei else u0, x, out, p0, KB, cf["base"] | ((64 << 8) if vei else 0), 1, 1, 16, 1, 1, code)
# exactness: probe rows aimed at escape columns + every mini row's columns, normal rows
bad = 0
for m in (1, 8):
    for code in (M1 + BASE[:2]) if m == 1 else (M8 + BASE[2:]):
        for trial in range(3):
            g = torch.Generator(device=dev).manual_seed(100 + trial)
            x = torch.randn((m, K), generator=g, device=dev)
            if trial > 0:   # probe rows: single power-of-two entries at escape columns / random columns
                cols = c["cols"].tolist() + torch.randint(K, (m,), generator=g, device=dev).tolist()
                for i in range(m):
                    if trial == 2 or i % 2 == 0:
                        x[i].zero_(); x[i, cols[(i * 7 + trial) % len(cols)]] = 2.0 ** (3 + i % 5)
            x = x.to(torch.bfloat16)
            out = torch.full((m, N), float('nan'), dtype=torch.bfloat16, device=dev)
            run(code, x, out); torch.cuda.synchronize()
            r = x.double() @ w.double().t()
            rel = float((out.double() - r).norm() / r.norm())
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            perr = float(((out[pr].double() - r[pr]).norm(dim=-1) / r[pr].norm(dim=-1).clamp(min=1e-30)).max()) if len(pr) else 0.0
            exact_probe = perr < 1e-3 and not torch.isnan(out.float()).any()
            bad += (not exact_probe) or rel > 5e-3
            print(f"m={m} code {code} trial {trial}: rel {rel:.2e} probe {perr:.1e} {'OK' if exact_probe and rel <= 5e-3 else 'BAD'}", flush=True)
print("bad", bad, flush=True)
if bad or len(sys.argv) > 1 and sys.argv[1] == "nobench":
    sys.exit(0)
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
for m in (1, 8):
    x = torch.randn((m, K), device=dev).to(torch.bfloat16)
    for code in (M1 + BASE[:2]) if m == 1 else (M8 + BASE[2:]):
        out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
        keep.append((x, out))
        gs.append(graph(lambda code=code, x=x, out=out: run(code, x, out)))
        names.append(f"m={m} {'MINI' if code >> 35 & 1 else 'base'} code {code}{' VEI' if code >> 33 & 1 else ''}{' RS' if code >> 31 & 1 else ''}{' occ' if code >> 2 & 1 else ''}")
allg = gs + [gfix]
tg(allg, 5)
res = [tg(allg, 41) for _ in range(5)]
for i, n_ in enumerate(names):
    v = sorted(r[i] - r[-1] for r in res)
    print(f"{statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
