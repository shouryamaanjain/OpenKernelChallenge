# qkv at m = 1, 8, 16, 32: sk16 NW=16/SPC=2 (72 CTAs) vs NW=8/SPC=1 (144 CTAs, 2 per SM)
import os, sys, importlib.util, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v18.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
ext = sub._get_ext()
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
comp = sub.compress_bf16(W['qkv_gate'])
S, KB, K, N = comp['S'], comp['KB'], comp['K'], comp['N']
rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
e16 = sub.plan_sk16(S, KB, 2, rows, cols, hb, lb, 16).cuda()
e8 = sub.plan_sk16(S, KB, 1, rows, cols, hb, lb, 8).cuda()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for m in (1, 8, 16, 32):
    x = ref.generate_input(m, 'qkv_gate', seed=3)['x']
    o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
    mt = 8 if m <= 8 else (16 if m <= 16 else 32)
    cf = {8: [((8, 2, 4), (8, 1, 4)), ((8, 2, 3), (8, 1, 3))], 16: [((16, 2, 4), (16, 1, 3)), ((16, 2, 3), (16, 1, 2))], 32: [((32, 2, 3), (32, 1, 2))]}[mt]
    fns, names = [], []
    refo = x.double() @ W['qkv_gate'].double().t()
    for (a16, a8) in cf:
        f1 = lambda a16=a16: ext.sk16_run(comp['units'], x, o, e16, KB, comp['base'], comp['base'], a16[0], a16[1], a16[2], 0, 16)
        f2 = lambda a8=a8: ext.sk16_run(comp['units'], x, o, e8, KB, comp['base'], comp['base'], a8[0], a8[1], a8[2], 0, 8)
        for f, nm in ((f1, f"nw16s2R{a16[2]}"), (f2, f"nw8s1R{a8[2]}")):
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            fns.append(f); names.append(nm + ("" if err < 5e-3 else f"!!{err:.1e}"))
    fns.append(lambda: torch.mm(x, W['qkv_gate'].t())); names.append('cublas')
    ts = tm([graph(f) for f in fns] + [gfix])
    print(f"qkv m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
