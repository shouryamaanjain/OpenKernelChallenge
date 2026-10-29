# run one candidate of a built module a few times (cold L2 between runs) for ncu: ncu ... python scratch/pp/ncu1.py <module.py> <layer>:<m> "<cand>"
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
ch = ast.literal_eval(sys.argv[3])
M.CANDS = {(layer, m): [ch]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
w = W[layer]; n = 1024 if (layer == 'unpooler' and m <= 8) else w.shape[0]; K = w.shape[1]
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
out = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
fl = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
for r in range(4):
    fl.view(torch.int64).sum(); torch.cuda.synchronize()
    M._run(st, layer, ch, x, out)
torch.cuda.synchronize()
print("done", flush=True)
