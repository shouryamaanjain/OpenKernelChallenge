# cg (compressed RS-wgmma GEMM) correctness + timing vs dg / cuBLAS at m = 33..256
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v30.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("cgt", cpp_sources="""void cg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t CL, int64_t XS, int64_t R, torch::Tensor dbg);""", cuda_sources=open('/work/muse_bf16_proj/src/cg.cu').read(),
                  functions=["cg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def plan_cg(S, KB, CL, rows, cols, hb, lb):
    strip = rows // 16
    grp, s = strip // 4, strip % 4
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    q, n = kbl % 2, kbl // 2
    return sub._records(grp * CL + kp, q * 4 + s, n, rows, cols, hb, lb, S // 4 * CL, NW=8, lane_elem=sub.nat_lane_elem)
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
CF = {("pooler", 128): [(128, 2, 3, 4), (128, 2, 4, 3)], ("unpooler", 128): [(128, 1, 3, 4), (128, 1, 4, 4)],
      ("qkv_gate", 128): [(128, 3, 3, 4)], ("o", 128): [(128, 1, 3, 4), (128, 1, 4, 4)],
      ("pooler", 256): [(256, 2, 2, 3)], ("unpooler", 256): [(256, 1, 2, 4), (256, 1, 2, 3)], ("qkv_gate", 256): [(256, 3, 2, 3)], ("o", 256): [(256, 1, 2, 4)]}
sel = sys.argv[1].split(',') if len(sys.argv) > 1 else None
keep = []
for (layer, mb), cfgs in CF.items():
    if sel and f"{layer}:{mb}" not in sel: continue
    w = W[layer]
    cn = sub.compress_nat(w); cb = sub.compress_bf16(w)
    S, KB = cn["S"], cn["KB"]
    rows, cols, hb, lb = cb["rows"].cpu(), cb["cols"].cpu(), cb["hb"].cpu(), cb["lb"].cpu()
    for m in sorted({mb, mb - 28 if mb == 128 else 200}):
        data = ref.generate_input(m, layer, seed=3 + m)
        x = data["x"]; n = w.shape[0]
        gs, names = [], []
        for cfg in cfgs:
            MT, CL, XS, R = cfg
            esc = plan_cg(S, KB, CL, rows, cols, hb, lb).cuda()
            o = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device='cuda'); keep += [o, esc]
            f = lambda o=o, esc=esc, cfg=cfg: ext.cg_run(cn["units"], x, o, esc, KB, S, cn["base"], *cfg, nodbg)
            try:
                f(); torch.cuda.synchronize()
            except Exception as e:
                print("ERR", layer, m, cfg, str(e)[:200], flush=True); continue
            ok, msg = ref.check_implementation(data, o, W)
            print(f"{layer} m={m} cg{cfg}: {'OK' if ok else 'BAD'} {msg[:100]}", flush=True)
            if m == mb: gs.append(graph(f)); names.append(f"cg{cfg}")
        if m == mb:
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o)
            gs.append(graph(lambda o=o, x=x, w=w: torch.mm(x, w.t(), out=o))); names.append("cublas")
            ts = tg(gs + [gfix])
            print(f"  {layer} m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
if os.environ.get("TL"):
    dbg = torch.zeros(8192, dtype=torch.int64, device='cuda')
    for spec_ in os.environ["TL"].split(';'):
        layer, m, *cfg = spec_.split(':'); m = int(m); cfg = tuple(int(v) for v in cfg)
        w = W[layer]; cn = sub.compress_nat(w); cb = sub.compress_bf16(w); S, KB = cn["S"], cn["KB"]
        esc = plan_cg(S, KB, cfg[1], cb["rows"].cpu(), cb["cols"].cpu(), cb["hb"].cpu(), cb["lb"].cpu()).cuda()
        x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16); o = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda')
        G = S // 4 * cfg[1]
        runs = []
        for rep in range(9):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            ext.cg_run(cn["units"], x, o, esc, KB, S, cn["base"], *cfg, dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :5].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        print(f"TL {layer} m={m} {cfg}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(["start", "first", "loopend", "reduced", "end"])), flush=True)
