# which buffer does the partial-warm wrapper capture for each qkv m=1 candidate?
import importlib.util, sys, os, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = ['qkv_gate']
M.CANDS = {k: v for k, v in M.CANDS.items() if k == ('qkv_gate', 1)}
st = M.prepare(W)
ext = M._get_ext(); last = {}
rd = ext.rd_run
def wrap(*a):
    last['w'] = a[0]; last['n'] = len(a)
    return rd(*a)
ext.rd_run = wrap
x = torch.randn(1, 8192, device='cuda').to(torch.bfloat16); out = torch.empty(1, 2304, device='cuda', dtype=torch.bfloat16)
for c in M.CANDS[('qkv_gate', 1)]:
    last.clear(); M._run(st, 'qkv_gate', c, x, out)
    w = last.get('w')
    print(c[5], 'captured' if w is not None else 'NOT CAPTURED', (w.numel() * w.element_size() / 1e6) if w is not None else '', w.data_ptr() if w is not None else '')
