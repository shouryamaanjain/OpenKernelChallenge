# Determinism / exactness stress of dg candidates for qkv m=128: N calls with fresh random x, each compared with the
# FP64 reference (rel L2 err) and with a re-run on the same x (bitwise). Takes the GPU lock.
import importlib.util, sys, ast, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
cands = [ast.literal_eval(c) for c in sys.argv[2:]]
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = ['qkv_gate']
M.CANDS = {('qkv_gate', 128): cands}
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    st = M.prepare(W)
    w = W['qkv_gate'].double()
    for c in cands:
        worst, nondet = 0.0, 0
        for it in range(200):
            x = torch.randn(128, 8192, device='cuda').to(torch.bfloat16)
            o1 = torch.empty(128, 2304, device='cuda', dtype=torch.bfloat16); o2 = torch.empty_like(o1)
            M._run(st, 'qkv_gate', c, x, o1); M._run(st, 'qkv_gate', c, x, o2); torch.cuda.synchronize()
            r = x.double() @ w.t()
            e = float((o1.double() - r).norm() / r.norm()); worst = max(worst, e)
            if not torch.equal(o1, o2): nondet += 1
        print(f"{c}: worst rel err {worst:.2e} over 200 calls, nondeterministic pairs {nondet}", flush=True)
