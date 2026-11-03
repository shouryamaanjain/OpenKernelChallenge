# Can the m=256-tuned cuBLASLt (lt) picks run at off-bucket m (129..255)? correctness vs fp64 + judge-style time vs F.linear
import importlib.util, sys, statistics, torch, torch.nn.functional as F
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
keep = [(l, b) for (l, b), v in M.CANDS.items() if b in (128, 256) and any(c[0] == 'lt' for c in v)]
M.CANDS = {k: [c for c in M.CANDS[k] if c[0] == 'lt'] for k in keep}
M.LAYER_NAMES = sorted({l for l, _ in keep})
st = M.prepare({k: v.clone() for k, v in W.items()})
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda'); z = torch.zeros(1, device='cuda')
def times(gs, reps=61):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
gz = M._graph(lambda: z.add_(1))
for (layer, b) in keep:
    ch = st["choice"].get((layer, b))
    for m in ([160, 200, 240] if b == 256 else [72, 100, 120]):
        w = W[layer]; x = torch.randn(m, w.shape[1], device='cuda').to(torch.bfloat16)
        out = torch.empty(m, w.shape[0], device='cuda', dtype=torch.bfloat16)
        try:
            M._run(st, layer, ch, x, out); torch.cuda.synchronize()
            r = x.double() @ w.double().t(); err = float((out.double() - r).norm() / r.norm())
            g1 = M._graph(lambda: M._run(st, layer, ch, x, out)); g2 = M._graph(lambda: F.linear(x, w))
            t0, t1, t2 = times([gz, g1, g2])
            print(f"{layer:9s} bucket {b} pick {ch[:2]} at m={m}: err {err:.1e} | lt {t1-t0:6.2f} vs F.linear {t2-t0:6.2f} us", flush=True)
        except Exception as e:
            print(f"{layer} b={b} m={m}: failed {str(e)[:120]}", flush=True)
