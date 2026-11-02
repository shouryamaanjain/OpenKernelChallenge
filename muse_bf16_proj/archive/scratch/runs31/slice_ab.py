# Unpooler slice (m=1 / 8, 1024 rows) A/B (H100, cold read flush, interleaved, median of 201): every candidate of the
# bucket, dense-x correctness vs float64 + BF16 agreement with the first candidate, then us per candidate.
#   (container, under the GPU lock) python scratch/runs31/slice_ab.py scratch/runs31/exp_slice.py
import importlib.util, sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = ['unpooler']
M.CANDS = {k: v for k, v in M.CANDS.items() if k[0] == 'unpooler' and k[1] in (1, 8)}
st = M.prepare(W)
w = W['unpooler'][:1024]
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
z = torch.zeros(1, device='cuda'); gfix = M._graph(lambda: z.add_(1))
for m in (1, 8):
    x = torch.randn((m, 4096), generator=torch.Generator(device='cuda').manual_seed(5 + m), device='cuda').to(torch.bfloat16)
    r = x.double() @ w.double().t()
    cands = M.CANDS[('unpooler', m)]
    outs = [torch.empty((m, 1024), dtype=torch.bfloat16, device='cuda') for _ in cands]
    for c, o in zip(cands, outs): M._run(st, 'unpooler', c, x, o)
    torch.cuda.synchronize()
    gs = [M._graph(lambda c=c, o=o: M._run(st, 'unpooler', c, x, o)) for c, o in zip(cands, outs)]
    ev = [[] for _ in gs + [gfix]]
    for i in range(201):
        order = list(range(len(gs) + 1)) if i % 2 == 0 else list(reversed(range(len(gs) + 1)))
        for j in order:
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); (gs + [gfix])[j].replay(); b.record(); ev[j].append((a, b))
    torch.cuda.synchronize()
    t = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    for c, o, tt in zip(cands, outs, t[:-1]):
        err = float((o.double() - r).abs().max() / r.abs().max()); eq = float((o == outs[0]).double().mean())
        print(f"m={m} {c[1:5]} {c[5]}: err {err:.1e} eq {eq:.3f} | cold us {tt - t[-1]:.2f}", flush=True)
