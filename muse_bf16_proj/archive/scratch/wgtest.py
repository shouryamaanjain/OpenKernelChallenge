# Test + time the wg kernel against cuBLAS for m in (33, 64, 128, 130, 256) on each bf16 layer.
import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = open('/work/muse_bf16_proj/src/wg.cu').read()
exec(open('/work/muse_bf16_proj/src/wgpy.py').read())
ext = load_inline("wgtest", cpp_sources="void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa);",
                  cuda_sources=src, functions=["wg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DWG_ABL"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
ws = torch.zeros(8192 * 256, dtype=torch.float32, device='cuda')
cnt = torch.zeros(4096, dtype=torch.int32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
dbg = torch.zeros(256, dtype=torch.int64, device='cuda')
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
layers = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] else []
cfgs = {'pooler': [(1, 2, 2), (2, 4, 2), (2, 4, 4), (2, 2, 2)], 'qkv_gate': [(1, 4, 2), (2, 8, 2), (2, 4, 2)], 'o': [(1, 1, 2), (2, 2, 2), (2, 1, 2)], 'unpooler': [(1, 1, 2), (2, 2, 2), (2, 1, 2)]}
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for name in layers:
    comp = compress_nat(W[name])
    S, KB, K, N = comp['S'], comp['KB'], comp['K'], comp['N']
    built = {}
    for (nwg, spl, sq) in cfgs[name]:
        built[(nwg, spl, sq)] = (wg_units(comp['units'], nwg), plan_wg(S, KB, nwg, spl, comp['rows'], comp['cols'], comp['hb']).cuda())
    for m in (33, 64, 128, 130, 256):
        x = ref.generate_input(m, name, seed=11)['x']
        out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        refo = (x.double() @ W[name].double().t())
        fns, names = [], []
        for (nwg, spl, sq), (un, esc) in built.items():
            nt = 64 if m <= 64 else (128 if m <= 128 else 256)
            if nt != 128 and sq == 4: continue
            f = (lambda un=un, esc=esc, nwg=nwg, spl=spl, nt=nt, sq=sq: ext.wg_run(un, x, out, esc, ws, cnt, KB, spl, comp['base'], comp['base'], nt, nwg, 0, 0, nodbg, sq))
            try:
                f(); torch.cuda.synchronize()
            except Exception as e:
                print(name, m, nwg, spl, 'ERR', str(e)[:100]); continue
            err = float((out.double() - refo).norm() / refo.norm())
            if err > 5e-3: print(f"  !! {name} m={m} nwg={nwg} S={spl} err {err:.3e}")
            fns.append(f); names.append(f"w{nwg}s{spl}q{sq}")
        wl = W[name]
        fns.append(lambda: torch.mm(x, wl.t())); names.append("cublas")
        ts = tm([graph(f) for f in fns] + [gfix])
        print(f"{name} m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)

