"""run D1K a few times (cold L2 before each) on one judge-like E=2 routing, for ncu. usage: ncu_d1k.py [grid] [flags]"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
sys.path.insert(0, '/work/muse_moe_w4a16/dev')
import reference as R
import d1k
spec = importlib.util.spec_from_file_location('d1t', '/work/muse_moe_w4a16/dev/d1k_test.py'); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
grid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
flags = [f for f in (sys.argv[2].split(',') if len(sys.argv) > 2 else []) if f]
sub = T.load('/work/muse_moe_w4a16/sub_v180f.py', 'subbase')
w = R.generate_weights(R.WEIGHTS_SEED)
own = T.own_weights(sub, w)
if grid:
    own['grid'] = grid
mod = d1k.build(flags)
st = d1k.make_state(own, 'cuda')
for s in range(100):
    d = R.generate_input(1, 'ep8', seed=20000 + s)
    if T.nexp(d) == 2:
        break
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for i in range(4):
    flush.add_(1.0)
    out = d1k.run(mod, d, own, st)
torch.cuda.synchronize()
print('done', flush=True)
