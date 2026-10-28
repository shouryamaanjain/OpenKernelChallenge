# run one candidate of a built submission once (after its prepare) and compare with the bf16-rounded FP64 reference
# usage (container): python scratch/pp/onecand.py <module.py> <layer>:<m> "<cand tuple>"
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
ch = ast.literal_eval(sys.argv[3])
M.CANDS = {(layer, m): [ch]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
import time; _t0 = time.time(); print("prepare start", flush=True)
st = M.prepare(W)
print(f"prepare done {time.time() - _t0:.0f}s", flush=True)
w = W[layer]; n = 1024 if (layer == 'unpooler' and m <= 8) else w.shape[0]; w = w[:n]; K = w.shape[1]
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
a = w.float().abs(); cols = (torch.argsort(a.flatten())[:4 * m] % K).tolist()
for i in range(0, m, 2): x[i].zero_(); x[i, cols[i]] = 8.0
out = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
M._run(st, layer, ch, x, out); torch.cuda.synchronize()
r = (x.double() @ w.double().t())
probe = list(range(0, m, 2))
d = float((out[probe].double() - r[probe].to(torch.bfloat16).double()).abs().max())
rel = float(((out.double() - r).norm() / r.norm()))
print(f"ONECAND {layer} m={m} {ch}: probe-row max|diff| {d:.3e}  rel L2 {rel:.3e}", flush=True)
