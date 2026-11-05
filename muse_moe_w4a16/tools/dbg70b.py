import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_moe_w4a16/sub_v70k2c.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(bs=256, sharding='ep8', seed=0, device='cuda')
out = sub.kernel_fn(d, st); torch.cuda.synchronize()
print('dbg', sub._module().get_dbg().tolist())
print(ref.check_implementation(d, out, w))
