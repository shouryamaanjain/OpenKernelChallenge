# SWQ vs base on structured inputs: (a) x = 0, (b) one nonzero column; report rows with differences
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
a, b = ast.literal_eval(sys.argv[3]), ast.literal_eval(sys.argv[4])
M.CANDS = {(layer, m): [a, b]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
n, K = W[layer].shape
def run(x):
    oa = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); ob = torch.empty_like(oa)
    M._run(st, layer, a, x, oa); M._run(st, layer, b, x, ob); torch.cuda.synchronize()
    return oa.float(), ob.float()
x = torch.zeros(m, K, device='cuda', dtype=torch.bfloat16)
oa, ob = run(x)
d = (oa - ob).abs()
print("ZERO-x: max |a|", float(oa.abs().max()), "max |b|", float(ob.abs().max()), "rows with b != 0:", torch.unique((ob != 0).nonzero()[:, 1]).tolist()[:40])
for k0 in (100, 3000, 6000):
    x = torch.zeros(m, K, device='cuda', dtype=torch.bfloat16); x[:, k0] = 1.0
    oa, ob = run(x)
    d = (oa - ob).abs()
    print(f"COL {k0}: max diff {float(d.max()):.3e} rows:", torch.unique((d > 1e-6).nonzero()[:, 1]).tolist()[:40])
