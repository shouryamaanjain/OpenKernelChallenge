# correctness of kernel_fn at off-bucket m (judge's checker: reference.check_implementation)
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('s', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = mod.prepare(W)
bad = 0
for a in sys.argv[2:]:
    layer, m = a.split(':')[0], int(a.split(':')[1])
    for dist in ('normal', 'outliers'):
        data = ref.generate_input(m, layer, seed=1000 + m, dist=dist)
        out = mod.kernel_fn(data, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, W)
        bad += not ok
        print(f"{layer} m={m} {dist}: {'PASS' if ok else 'FAIL'} {msg}", flush=True)
print("nearcheck bad", bad)
