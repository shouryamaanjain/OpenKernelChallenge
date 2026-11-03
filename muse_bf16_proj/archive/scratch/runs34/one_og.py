# one og candidate in isolation for o (LAYER_NAMES = ['o'], CANDS one entry); FP64 check at m and nearby m
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
m, c = int(sys.argv[2]), ast.literal_eval(sys.argv[3])
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = ['o']
M.CANDS = {('o', m): [c]}
st = M.prepare(W)
for mm in (m,):
    x = torch.randn(mm, 1024, device='cuda').to(torch.bfloat16)
    x[3] = 0; x[3, 77] = 16.0   # a probe row
    out = torch.empty(mm, 8192, device='cuda', dtype=torch.bfloat16)
    r = (x.double() @ W['o'].double().t())
    for i in range(20):
        M._run(st, 'o', c, x, out)
    torch.cuda.synchronize()
    e = float((out.double() - r).norm() / r.norm()); pr = float((out[3].double() - r[3]).abs().max())
    print('OK' if e < 1e-2 and pr == 0 else 'BAD', c, 'm', mm, f'err {e:.2e} probe maxdiff {pr:.1e}', flush=True)
