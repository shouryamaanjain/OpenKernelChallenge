# rd MW (two mini warps per CTA) exactness + H100 timing vs the current qkv m=1 / m=8 picks
import os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/bal')
import reference as ref
from mini import pack_mw
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
B36, B33 = 1 << 36, 1 << 33
P1, P8 = 8388725, 8389349
MW1 = [P1 - 4 + B36, P1 - 4 + B36 + B33]
MW8 = [P8 - 4 + B36, P8 - 4 + B36 + B33]
BASE = [P1, P1 + B33, P8, P8 + B33]
xl = " ".join(f"RDX(1, 1, 16, 1, 8, {c})" for c in MW1 + MW8 + BASE)
ext = load_inline("mwt1", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=f"#define RD_XLIST {xl}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED)["qkv_gate"]
N, K = w.shape
WK = 16
p0 = pack_mw(w, sub.compress_bf16)
G, KB, pk = p0["G"], p0["KB"], p0["pk"]
c = pk["comp"]
plan = sub.plan_rd_ve(G, KB, WK, 1, c["rows"].cpu(), c["cols"].cpu(), c["hb"].cpu(), c["lb"].cpu())
esc = torch.cat([plan.flatten(), pk["perm"]]).contiguous().to(dev)
s_plain = p0["stream"].to(dev)
s_vei = pack_mw(w, sub.compress_bf16, rec=plan.contiguous().view(torch.uint8).view(G * WK, 64))["stream"].to(dev)
cf = sub.compress_bf16(w.contiguous()); S0 = N // 16
u0 = cf["units"].view(S0, 1, 1, WK, 8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(8, S0 * WK, 1536).contiguous().to(dev)
pl0 = sub.plan_rd_ve(S0, KB, WK, 1, cf["rows"].cpu(), cf["cols"].cpu(), cf["hb"].cpu(), cf["lb"].cpu()).to(dev)
r0 = pl0.contiguous().view(torch.uint8).view(u0.shape[1], 64)
u0v = torch.cat([torch.cat([u0[0], r0], dim=1).flatten(), u0[1:].flatten()]).contiguous()
def run(code, x, out):
    vei = (code >> 33) & 1
    if (code >> 36) & 1:
        ext.rd_run(s_vei if vei else s_plain, x, out, esc, KB, pk["base"] | ((64 << 8) if vei else 0), 1, 1, 16, 1, 1, code)
    else:
        ext.rd_run(u0v if vei else u0, x, out, pl0, KB, cf["base"] | ((64 << 8) if vei else 0), 1, 1, 16, 1, 1, code)
bad = 0
ecols = (torch.argsort(w.float().abs().flatten())[:64] % K).tolist()
for m in (1, 8):
    for code in (MW1 + BASE[:2]) if m == 1 else (MW8 + BASE[2:]):
        for trial in range(3):
            g = torch.Generator(device=dev).manual_seed(100 + trial)
            x = torch.randn((m, K), generator=g, device=dev)
            if trial > 0:
                for i in range(m):
                    x[i].zero_(); x[i, ecols[(i * 7 + trial) % len(ecols)] if trial == 1 else int(torch.randint(K, (1,), generator=g, device=dev))] = 2.0 ** (3 + i % 5)
            x = x.to(torch.bfloat16)
            out = torch.full((m, N), float('nan'), dtype=torch.bfloat16, device=dev)
            run(code, x, out); torch.cuda.synchronize()
            r = (x.double() @ w.double().t())
            if trial == 0:
                d = float((out.double() - r).norm() / r.norm()); ok = d < 5e-3 and not torch.isnan(out.float()).any()
            else:
                d = float((out.double() - r.to(torch.bfloat16).double()).abs().max()); ok = d == 0.0
            bad += not ok
            print(f"m={m} code {code} trial {trial}: {'rel' if trial == 0 else 'max|d|'} {d:.2e} {'OK' if ok else 'BAD'}", flush=True)
print("bad", bad, flush=True)
if bad or (len(sys.argv) > 1 and sys.argv[1] == "nobench"):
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
    for code in (MW1 + BASE[:2]) if m == 1 else (MW8 + BASE[2:]):
        out = torch.empty((m, N), dtype=torch.bfloat16, device=dev); keep.append((x, out))
        gs.append(graph(lambda code=code, x=x, out=out: run(code, x, out)))
        names.append(f"m={m} {'MW' if code >> 36 & 1 else 'base'} code {code}{' VEI' if code >> 33 & 1 else ''}")
allg = gs + [gfix]
tg(allg, 5)
res = [tg(allg, 41) for _ in range(5)]
for i, n_ in enumerate(names):
    v = sorted(r[i] - r[-1] for r in res)
    print(f"{statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
