"""run one shape a few times (for ncu): python scratch/one.py sub.py layer m [reps]"""
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
path, layer, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); sys.modules['sub'] = sub; spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = sub.prepare(W)
data = ref.generate_input(m, layer, seed=3)
for _ in range(reps):
    out = sub.kernel_fn(data, st)
torch.cuda.synchronize()
print(ref.check_implementation(data, out, W))
