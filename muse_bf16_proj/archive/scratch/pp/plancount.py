import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.CANDS = {('pooler', 16): [('rd', 2, 2, 8, 1, 137447342193)], ('pooler', 1): [('rd', 1, 1, 16, 1, 137447342821)]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
for key, p in st['plans'].items():
    if not torch.is_tensor(p): continue
    q = p.view(torch.int32) if p.dtype != torch.int32 else p
    print(key, tuple(p.shape), p.dtype, 'valid', int((q != -1).sum()), 'per-row max', int((q != -1).sum(-1).max()) if q.dim() > 1 else '-')
    print('  first rows', q[:2].tolist() if q.dim() > 1 else q[:16].tolist())
