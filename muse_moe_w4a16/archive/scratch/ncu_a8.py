"""run v226's bs-8 kernel a few times (cold L2 before each) for ncu profiling"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
import os
_G = int(os.environ.get('GRID', '0'))
if _G:
    st['own']['grid'] = _G
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
d = ref.generate_input(bs, 'ep8', seed=20053, device='cuda')
for i in range(3):
    flush.add_(1.0)
    out = sub.kernel_fn(d, st)
torch.cuda.synchronize()
print("done", flush=True)
