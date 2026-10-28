# compare two candidates' outputs on the same random input: where do they differ? (rows, tokens)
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
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
oa = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); ob = torch.empty_like(oa)
M._run(st, layer, a, x, oa); M._run(st, layer, b, x, ob); torch.cuda.synchronize()
d = (oa.float() - ob.float()).abs()
bad = (d > 1e-2 * oa.float().abs().clamp(min=1e-3)).nonzero()
print("DIFF max", float(d.max()), "n bad", bad.shape[0])
if bad.shape[0]:
    rows = bad[:, 1]; toks = bad[:, 0]
    print("DIFF rows (unique, first 20):", torch.unique(rows)[:20].tolist())
    print("DIFF row // 64:", torch.unique(rows // 64).tolist()[:40])
    print("DIFF row % 64 hist:", torch.bincount(rows % 64, minlength=64).tolist())
    print("DIFF tokens:", torch.unique(toks).tolist())
