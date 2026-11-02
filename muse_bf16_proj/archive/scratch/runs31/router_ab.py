# Router A/B (H100, cold 256 MB read flush before each replay, interleaved, median of REPS): every candidate of the
# router buckets given; FP32 error vs float64.
#   (container, under the GPU lock) python scratch/runs31/router_ab.py <module.py> 128 256
import importlib.util, sys, os, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
REPS = int(os.environ.get('REPS', 201))
ms = [int(a) for a in sys.argv[2:]]
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.CANDS = {k: v for k, v in M.CANDS.items() if k[0] == 'router' and k[1] in ms}
st = M.prepare(W)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for m in ms:
    cands = M.CANDS[('router', m)]
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    r = x.double() @ W['router'].double().t()
    gs, outs, errs = [], [], []
    for ch in cands:
        out = torch.empty((m, 256), dtype=torch.float32, device='cuda')
        M._run(st, 'router', ch, x, out); torch.cuda.synchronize()
        errs.append(float((out.double() - r).norm() / r.norm()))
        outs.append(out)
        gs.append(M._graph(lambda ch=ch, out=out: M._run(st, 'router', ch, x, out)))
    ev = [[] for _ in gs]
    for rep in range(REPS):
        for i in (range(len(gs)) if rep % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    ts = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    for ch, t, e in sorted(zip(cands, ts, errs), key=lambda z: z[1]):
        print(f"router m={m} {t:6.2f} us | {ch} | err {e:.1e}", flush=True)
