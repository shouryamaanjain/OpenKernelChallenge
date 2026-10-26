# rrc (compressed hi/lo router) correctness + cold-L2 graph timing vs cuBLAS fp32 (H100)
import os, sys, statistics, torch, fcntl, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v55.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
RRCF = os.environ.get("RRCF", "").split()
e = load_inline("rrc_t1" + "".join(f.replace("-D", "_") for f in RRCF), cpp_sources="void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo, int64_t MT, int64_t CS, int64_t WK, int64_t P);",
                cuda_sources=open('/work/muse_bf16_proj/src/rrc.cu').read(), functions=["rrc_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + RRCF)
et = load_inline("rrt_ref1", cpp_sources="void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);",
                 cuda_sources=open('/work/muse_bf16_proj/src/rd_post_smallm_agent.cu').read(), functions=["rrt_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"])
W = ref.generate_weights(ref.WEIGHTS_SEED)["router"].float().contiguous()
hi = W.to(torch.bfloat16); lo = (W - hi.float()).to(torch.bfloat16)
ch, cl = sub.compress_bf16(hi.contiguous()), sub.compress_bf16(lo.contiguous())
print("bases", ch["base"], cl["base"], "escapes", ch["rows"].numel(), cl["rows"].numel())
def build(CS, WK):
    KU = 128 // CS // WK
    u = torch.stack([ch["units"].view(16, CS, WK, KU, 1536), cl["units"].view(16, CS, WK, KU, 1536)], dim=4)
    units = u.reshape(16 * CS * WK, 2 * KU, 1536).contiguous()
    recs = []
    for part, c in ((0, ch), (1, cl)):
        rows, cols = c["rows"].cpu(), c["cols"].cpu()
        strip, kb = rows // 16, cols // 64
        rank = kb // (WK * KU); w_ = (kb // KU) % WK; n = 2 * (kb % KU) + part
        recs.append((strip * CS + rank, w_, n, rows, cols, c["hb"].cpu(), c["lb"].cpu()))
    cat = [torch.cat([r[i] for r in recs]) for i in range(7)]
    tab = sub._records(*cat, 16 * CS, WK)[:, :, 0]
    assert bool((tab[:, 16:] == -1).all()), "more than 16 records in a warp"
    t16 = tab[:, :16].contiguous()
    if os.environ.get("RRC_EMPTY"): t16 = torch.full_like(t16, -1)
    if "-DRRC_EMB" in RRCF:   # per-warp block: units then the 16 records (64 B)
        nw = units.shape[0]
        blk = torch.cat([units.view(nw, -1), t16.view(torch.uint8).view(nw, -1).to(units.device)], dim=1).contiguous()
        return blk, t16.cuda()
    return units, t16.cuda()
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
keep, cache = [], {}
for spec_ in sys.argv[1:]:
    m, *cfgs = spec_.split(':'); m = int(m)
    x = ref.generate_input(m, "router", seed=7)["x"]
    refo = x.double() @ W.double().t()
    gs, names = [], []
    for cfg in cfgs:
        if cfg.startswith('t'):   # rrt on plane-major BF16 hi/lo units
            MT, CS, WK, P = [int(v) for v in cfg[1:].split(',')]
            KU = 128 // CS // WK
            if ('t', CS, WK) not in cache:
                bu = torch.stack([sub.bf16_units(hi.cuda()), sub.bf16_units(lo.cuda())], dim=2).reshape(16, 256, 2048)
                cache[('t', CS, WK)] = bu.view(16, CS, WK, 2 * KU, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS * WK, 2 * KU, 2048).contiguous()
            ut = cache[('t', CS, WK)]
            o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep += [o]
            f = lambda o=o, ut=ut, MT=MT, CS=CS, WK=WK, P=P: et.rrt_run(ut, x, o, MT, CS, WK, P)
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            names.append(f"rrt{(MT, CS, WK, P)} err={err:.1e}"); gs.append(graph(f)); continue
        MT, CS, WK, P = [int(v) for v in cfg.split(',')]
        if (CS, WK) not in cache: cache[(CS, WK)] = build(CS, WK)
        units, esc = cache[(CS, WK)]
        o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep += [o]
        f = lambda o=o, units=units, esc=esc, MT=MT, CS=CS, WK=WK, P=P: e.rrc_run(units, x, o, esc, ch["base"], cl["base"], MT, CS, WK, P)
        f(); torch.cuda.synchronize()
        err = float((o.double() - refo).norm() / refo.norm())
        names.append(f"rrc{(MT, CS, WK, P)} err={err:.1e}"); gs.append(graph(f))
    ob = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep.append(ob)
    gs.append(graph(lambda: torch.mm(x.float(), W.t(), out=ob))); names.append("cublas_fp32")
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg(gs + [gfix]) for _ in range(3)]
    med = [statistics.median(r[i] - r[-1] for r in res) for i in range(len(names))]
    print(f"router m={m}: " + " | ".join(f"{nm} {t:.2f}" for nm, t in zip(names, med)), flush=True)
