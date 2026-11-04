# rd small-m picks timed like stream50.py (cold L2, event span, 21 reps median) on the H100
import importlib.util, sys, torch, fcntl, statistics, ast
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', 'scratch/runs34/sub_v181.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
tests = [('pooler', 1, ('rd', 1, 1, 16, 1, 13511073768407781)), ('pooler', 8, ('rd', 1, 1, 16, 1, 9007474141038821)),
         ('unpooler', 16, ('rd', 2, 1, 8, 1, 9007199263163491)), ('qkv_gate', 1, ('rd', 1, 1, 16, 1, 292733975821025893))]
M.LAYER_NAMES = sorted({t[0] for t in tests})
M.CANDS = {(l, m): [c] for l, m, c in tests}
st_ = M.prepare(W)
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for l, m, c in tests:
        K = W[l].shape[1]; n = 1024 if (l == 'unpooler' and m <= 8) else W[l].shape[0]
        x = torch.randn(m, K, device='cuda').to(torch.bfloat16); out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
        ts = []
        for r in range(21):
            fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); M._run(st_, l, c, x, out); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
        print(f"{l} m={m} {c}: {statistics.median(ts):.2f} us (bytes 12-bit ~{n * K * 1.5 / 1e6:.1f} MB)", flush=True)
