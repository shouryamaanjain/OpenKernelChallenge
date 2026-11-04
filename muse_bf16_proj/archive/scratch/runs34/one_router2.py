# one router candidate in isolation (LAYER_NAMES empty: the router has its own prepare path); compare with float64
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
m, c = int(sys.argv[2]), ast.literal_eval(sys.argv[3])
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = []
M.CANDS = {('router', m): [c]}
st = M.prepare(W)
for mm in ([256, 249, 200, 129] if m > 128 else [128, 121, 65]):
    x = torch.randn(mm, 8192, device='cuda').to(torch.bfloat16)
    out = torch.empty(mm, 256, device='cuda', dtype=torch.float32)
    r = x.double() @ W['router'].double().t()
    for i in range(20):
        M._run(st, 'router', c, x, out)
    torch.cuda.synchronize()
    print('OK' if float((out.double() - r).norm() / r.norm()) < 1e-4 else 'BAD', c, 'm', mm, 'err', f"{float((out.double() - r).norm() / r.norm()):.2e}")
