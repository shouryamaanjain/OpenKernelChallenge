import os, sys, importlib.util, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v19.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = open('/work/muse_bf16_proj/src/mk.cu').read()
exts = {xs: load_inline(f"mkxs{xs}", cpp_sources="void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base, int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router);",
                        cuda_sources=src, functions=["mk_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DMK_XS={xs}"], verbose=False) for xs in (16, 32)}
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=25):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for name, cfgs in [('pooler', [(4, 2), (2, 1)]), ('unpooler', [(4, 1)]), ('qkv_gate', [(4, 2), (2, 1)])]:
    comp = sub.compress_bf16(W[name]); S, KB, K, N = comp['S'], comp['KB'], comp['K'], comp['N']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    for m in (16, 32):
        x = ref.generate_input(m, name, seed=9)['x']
        o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        refo = x.double() @ W[name].double().t()
        fns, names = [], []
        for (spc, cl) in cfgs:
            esc = sub.plan_mk(S, KB, spc, cl, rows, cols, hb, lb).cuda()
            for xs, e in exts.items():
                f = lambda e=e, spc=spc, cl=cl, esc=esc: e.mk_run(comp['units'], x, o, esc, KB, S, comp['base'], 16 if m <= 16 else 32, spc, cl, 3, comp['base'], 0)
                f(); torch.cuda.synchronize()
                err = float((o.double() - refo).norm() / refo.norm())
                fns.append(f); names.append(f"{spc}x{cl}xs{xs}" + ("" if err < 5e-3 else "!!"))
        ts = tm([graph(f) for f in fns] + [gfix])
        print(f"{name} m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
