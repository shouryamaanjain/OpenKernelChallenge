"""run a hybrid submission's W path (bs >= 17) a few times (cold L2 before each) for ncu profiling.
usage: python scratch/ncu_w.py sub.py bs [seed]   (env GRID=n: W-path grid override, H200 emulation)"""
import sys, os, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20059
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
_G = int(os.environ.get('GRID', '0'))
if _G:
    st['ext']['grid'] = _G
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
d = ref.generate_input(bs, 'ep8', seed=seed, device='cuda')
for i in range(3):
    flush.add_(1.0)
    out = sub.kernel_fn(d, st)
torch.cuda.synchronize()
print("done", flush=True)
