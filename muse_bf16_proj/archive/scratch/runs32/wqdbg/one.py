# Run ONE candidate of one bucket (prepare restricted to it), REPS graph-free runs, compare with float64.
#   python scratch/runs32/wqdbg/one.py <module.py> layer m "<cand tuple>" [REPS]
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m, c = sys.argv[2], int(sys.argv[3]), ast.literal_eval(sys.argv[4])
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 20
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = [layer]
M.CANDS = {(layer, m): [c]}
st = M.prepare(W)
N, K = W[layer].shape
n = 1024 if (layer == 'unpooler' and m <= 8) else N
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
r = x.double() @ W[layer][:n].double().t()
for i in range(reps):
    M._run(st, layer, c, x, out)
torch.cuda.synchronize()
err = ((out.double() - r).norm() / r.norm()).item()
print('OK', c, 'err', f'{err:.2e}')
