# one candidate of any non-router layer in isolation (LAYER_NAMES = [layer], CANDS one entry): FP64 check + a probe row
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m, c = sys.argv[2], int(sys.argv[3]), ast.literal_eval(sys.argv[4])
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = [layer]
M.CANDS = {(layer, m): [c]}
st = M.prepare(W)
N, K = W[layer].shape
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
x[3] = 0; x[3, 77] = 16.0
out = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
r = x.double() @ W[layer].double().t()
for i in range(20):
    M._run(st, layer, c, x, out)
torch.cuda.synchronize()
e = float((out.double() - r).norm() / r.norm()); pr = float((out[3].double() - r[3]).abs().max())
print('OK' if e < 1e-2 and pr == 0 else 'BAD', layer, m, c, f'err {e:.2e} probe maxdiff {pr:.1e}', flush=True)
