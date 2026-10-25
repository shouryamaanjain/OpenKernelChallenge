import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
exec(open('/work/muse_bf16_proj/src/wgpy.py').read())
ext = load_inline("wg5test", cpp_sources="void wg5_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa, int64_t dbuf, int64_t MCa);",
                  cuda_sources=open('/work/muse_bf16_proj/src/wg5.cu').read(), functions=["wg5_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
ws = torch.zeros(16 << 20, dtype=torch.float32, device='cuda'); cntall = torch.zeros(64 * 4096, dtype=torch.int32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=20):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
# (NWG, S, dbuf) per layer
cfgs = {'pooler': [(2, 4, 1, 2), (2, 4, 1, 1), (1, 2, 1, 2), (4, 8, 0, 2)], 'unpooler': [(2, 2, 1, 2), (2, 2, 1, 1), (1, 1, 1, 2)], 'qkv_gate': [(2, 7, 1, 2), (2, 7, 1, 1), (1, 4, 1, 2)], 'o': [(1, 1, 1, 2), (1, 1, 1, 1), (2, 2, 1, 2)]}
layers = [l for l in sys.argv[1].split(',') if l] if len(sys.argv) > 1 else list(cfgs)
ms = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "64,128,256").split(',')]
for name in layers:
    comp = compress_nat(W[name]); S, KB, K, N = comp['S'], comp['KB'], comp['K'], comp['N']
    built = {c: (wg_units(comp['units'], c[0]), plan_wg4(S, KB, c[0], c[1], comp['rows'], comp['cols'], comp['hb']).cuda()) for c in cfgs[name]}
    cnts = {c: cntall[(i + 8 * layers.index(name)) * 4096:(i + 1 + 8 * layers.index(name)) * 4096] for i, c in enumerate(cfgs[name])}
    for m in ms:
        x = ref.generate_input(m, name, seed=11)['x']
        out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        refo = x.double() @ W[name].double().t()
        nt = 64 if m <= 64 else 128
        fns, names = [], []
        for (nwg, spl, db, mc), (un, esc) in built.items():
            TT = (m + nt - 1) // nt
            G = (S // (4 * nwg)) * spl * TT
            if G > 132 or nt != 128: continue
            f = (lambda un=un, esc=esc, nwg=nwg, spl=spl, db=db, mc=mc, cn=cnts[(nwg, spl, db, mc)]: ext.wg5_run(un, x, out, esc, ws, cn, KB, spl, comp['base'], comp['base'], nt, nwg, 0, 0, nodbg, 1, db, mc))
            try:
                f(); torch.cuda.synchronize()
            except Exception as e:
                print(name, m, nwg, spl, 'ERR', str(e)[:120]); continue
            err = float((out.double() - refo).norm() / refo.norm())
            if err > 5e-3: print(f"  !! {name} m={m} w{nwg}s{spl} err {err:.3e}")
            fns.append(f); names.append(f"w{nwg}s{spl}{'d' if db else ''}c{mc}")
        wl = W[name]
        fns.append(lambda: torch.mm(x, wl.t())); names.append("cublas")
        ts = tm([graph(f) for f in fns] + [gfix])
        print(f"{name} m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)

