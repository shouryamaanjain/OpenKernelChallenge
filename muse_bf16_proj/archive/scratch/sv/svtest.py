# sv (balanced all-in-flight qkv GEMV) vs rd: exactness (escape-column probe rows, two replays for the self-resetting
# workspace) and cold-L2 graph timing. usage (container): python scratch/sv/svtest.py [WK=16]
import os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v83.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
WK = int(sys.argv[1]) if len(sys.argv) > 1 else 16
sv = load_inline("svt_" + str(abs(hash(open("/work/muse_bf16_proj/src/sv.cu").read() + os.environ.get("SVFLAGS", ""))) % 10**8),
                 cpp_sources="void sv_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ve, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t base, int64_t MT, int64_t WK, int64_t G, int64_t GE, int64_t XW, int64_t XS);",
                 cuda_sources=open('/work/muse_bf16_proj/src/sv.cu').read(), functions=["sv_run"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + os.environ.get("SVFLAGS", "").split(), verbose=False)
ext = M._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W["qkv_gate"]
comp = M.compress_bf16(w)
S, KB, base = comp["S"], comp["KB"], comp["base"]
rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
def pack(wk):
    ku = KB // wk
    return comp["units"][:S].view(S, 1, 1, wk, ku, 1536).permute(4, 0, 2, 3, 1, 5).reshape(ku, S * wk, 1536).contiguous()
U = {wk: pack(wk) for wk in (WK, 16)}
P = {wk: M.plan_rd_ve(S, KB, wk, 1, rows, cols, hb, lb, 1).cuda() for wk in (WK, 16)}
dev = 'cuda'
NE = 12
ws = torch.zeros(NE * 256, dtype=torch.float32, device=dev)
cnt = torch.zeros(NE, dtype=torch.int32, device=dev)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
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
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
flat = torch.argsort(w.float().abs().flatten())
V = 1 << 23
for m in (1, 8, 16):
    MT = 1 if m <= 8 else 2
    g_ = torch.Generator(device=dev).manual_seed(m)
    x = torch.randn((m, 8192), generator=g_, device=dev)
    for i in range(0, m, 2):   # probe rows at escape (smallest |w|) columns
        x[i] = 0; x[i, int(flat[i] % 8192)] = 2.0 ** (3 + i % 5)
    x = x.to(torch.bfloat16)
    r = (x.double() @ w.double().t())
    out = torch.empty((m, 2304), dtype=torch.bfloat16, device=dev)
    f = lambda: sv.sv_run(U[WK], x, out, P[WK], ws, cnt, KB, base, MT, WK, 132, 11, 4, 1 if m == 1 else 0)
    ok = True
    for rep in range(3):
        out.zero_(); f(); torch.cuda.synchronize()
        d = (out.double() - r.to(torch.bfloat16).double()).abs()
        pr = float(d[0::2].max())
        rel = float((out.double() - r).norm() / r.norm())
        ok &= pr == 0.0 and rel < 5e-3 and int(cnt.abs().sum()) == 0 and float(ws.abs().sum()) == 0.0
        print(f"m={m} rep{rep}: probe max {pr:.3e} rel {rel:.2e} ws/cnt clean {float(ws.abs().sum()) == 0 and int(cnt.abs().sum()) == 0}")
    out2 = torch.empty((m, 2304), dtype=torch.bfloat16, device=dev)
    code = (229 if MT == 1 else 50275) | V
    if MT == 1:
        frd = lambda: ext.rd_run(U[16], x, out2, P[16], KB, base, 1, 1, 16, 1, 1, code)
    else:
        u4 = comp["units"][:S].view(S, 1, 4, 4, 8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(8, S * 16, 1536).contiguous()
        p4 = M.plan_rd_ve(S, KB, 4, 4, rows, cols, hb, lb, 1).cuda()
        frd = lambda: ext.rd_run(u4, x, out2, p4, KB, base, 2, 1, 4, 4, 1, code)
    frd(); torch.cuda.synchronize()
    print(f"   rd agrees with sv: {bool((out2 == out).all())}")
    import fcntl
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = tg([graph(f), graph(frd), gfix])
    print(f"   m={m} sv(WK={WK}) {ts[0] - ts[2]:.2f} us  rd {ts[1] - ts[2]:.2f} us  {'EXACT' if ok else 'FAIL'}", flush=True)
