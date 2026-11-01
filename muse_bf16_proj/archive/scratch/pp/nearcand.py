# correctness of ONE forced candidate at off-bucket m (judge's checker): python scratch/pp/nearcand.py <sub> layer:bucket "<cand>" m1 m2 ..
import sys, ast, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('s', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
layer, bk = sys.argv[2].split(':'); bk = int(bk)
cand = ast.literal_eval(sys.argv[3])
mod.CANDS = {k: v for k, v in mod.CANDS.items() if k[0] != layer or k[1] != bk}
mod.CANDS[(layer, bk)] = [cand]
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = mod.prepare(W)
print("pick", st["choice"].get((layer, bk)), flush=True)
bad = 0
for m in [int(v) for v in sys.argv[4:]]:
    for dist in ('normal', 'outliers'):
        data = ref.generate_input(m, layer, seed=2000 + m, dist=dist)
        out = mod.kernel_fn(data, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, W)
        bad += not ok
        print(f"NEARCAND {layer} m={m} {dist} {cand}: {'PASS' if ok else 'FAIL'} {msg}", flush=True)
print("NEARCAND bad", bad)
