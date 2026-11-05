# Per-CTA streaming rate of an m=32 kernel on a reduced matrix (fewer CTAs than SMs, so the GPU's DRAM is never the
# limit): does the H100 show the H200's ~33 GB/s per CTA cap of the TMA-ring kernels? (RESEARCH.md Session 38)
#   python scratch/runs34/percta.py <module.py> <layer> <K> "<cand>" N1 [N2 ...]    (container; takes the GPU lock)
import importlib.util, sys, ast, fcntl, math, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
SRC, layer, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
cand = ast.literal_eval(sys.argv[4])
Ns = [int(a) for a in sys.argv[5:]]
spec = importlib.util.spec_from_file_location('m', SRC); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import os
m = int(os.environ.get('M', '32'))
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    for N in Ns:
        gen = torch.Generator(device='cuda').manual_seed(5151)
        W = ref.generate_weights(ref.WEIGHTS_SEED)
        W[layer] = (torch.randn((N, K), generator=gen, device='cuda') / math.sqrt(K)).to(torch.bfloat16)
        M.LAYER_NAMES = [layer]
        M.CANDS = {(layer, m): [cand]}
        try:
            st = M.prepare(W)
        except Exception as e:
            print(f"N={N}: prepare failed: {str(e)[:200]}", flush=True); continue
        x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
        out = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
        M._run(st, layer, cand, x, out); torch.cuda.synchronize()
        r64 = x.double() @ W[layer].double().t()
        err = float((out.double() - r64).norm() / r64.norm())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): M._run(st, layer, cand, x, out)
        z = torch.zeros(1, device='cuda'); gz = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gz): z.add_(1)
        ts, tz = [], []
        for r in range(201):
            for gg, acc in ((g, ts), (gz, tz)):
                fl.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); b.record(); torch.cuda.synchronize()
                acc.append(a.elapsed_time(b) * 1e3)
        t = statistics.median(ts) - statistics.median(tz)
        wbytes = N * K * 1.5
        ctas = (N // (64 * cand[2])) * cand[3] if cand[0] == 'wq' else (N // (32 * cand[2])) * (cand[8] if len(cand) > 8 else 1) if cand[0] == 'mq' else (N // (16 * cand[2] * (1 << ((cand[5] >> 11) & 3)))) * cand[4] if cand[0] == 'rd' else None
        print(f"N={N:5d} K={K} {cand}: {t:6.2f} us (graph - trivial, cold) | W {wbytes / 1e6:6.1f} MB | "
              f"{wbytes / max(t - 1.3, 0.1) / 1e6:6.2f} TB/s past a 1.3 us start | CTAs {ctas} | per CTA "
              f"{(wbytes / ctas) / max(t - 1.3, 0.1) / 1e3 if ctas else float('nan'):6.1f} GB/s | err {err:.1e}", flush=True)
        del st, g, gz
        torch.cuda.empty_cache()
