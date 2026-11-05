"""Run a submission's prepare() locally (lab dry run) under the GPU lock."""
import sys, importlib.util, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch, reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
st = S.prepare(w)
d = ref.generate_input(1, 'ep8', 5, device='cuda')
print('kernel_fn check', ref.check_implementation(d, S.kernel_fn(d, st), w))
