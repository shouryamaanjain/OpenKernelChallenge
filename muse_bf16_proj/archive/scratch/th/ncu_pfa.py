# one replay of qkv m=1 rd pick and its PFA twin (for ncu dram byte counts); module already built (ext cache)
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', 'scratch/runs31/sub_v119pf.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
P = 1 << 44
cands = [('rd', 1, 1, 16, 1, 274886296165), ('rd', 1, 1, 16, 1, 274886296165 + P)]
M.CANDS = {('qkv_gate', 1): cands}
M.TUNE = False if hasattr(M, 'TUNE') else None
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
x = torch.randn(1, 8192, device='cuda').to(torch.bfloat16)
out = torch.empty((1, 2304), dtype=torch.bfloat16, device='cuda')
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for c in cands:
    for r in range(3):
        fl.add_(1); torch.cuda.synchronize()
        M._run(st, 'qkv_gate', c, x, out); torch.cuda.synchronize()
print('done')
