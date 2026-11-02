# og MW=2 guard check: o m=256 bucket forced to an MW=2 og pick; kernel_fn at m = 129 / 200 / 255 must route to the
# MW=1 og(256) candidate (and m = 256 run the MW=2 kernel); judge checker on every m, normal + outliers.
#   (container, GPU lock) python scratch/runs31/og_guard.py scratch/runs31/exp2.py
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('s', sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.LAYER_NAMES = ['o']
mod.CANDS = {k: v for k, v in mod.CANDS.items() if k == ('o', 256)}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = mod.prepare(W)
bad = 0
for mw2 in [c for c in mod.CANDS[('o', 256)] if c[0] == 'og' and len(c) > 6]:
    st["choice"][('o', 256)] = mw2
    calls = []
    run0 = mod._run
    mod._run = lambda st_, layer, ch, x, out: (calls.append(ch), run0(st_, layer, ch, x, out))[1]
    for m in (129, 200, 255, 256):
        for dist in ('normal', 'outliers'):
            calls.clear()
            data = ref.generate_input(m, 'o', seed=3000 + m, dist=dist)
            out = mod.kernel_fn(data, st); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, out, W)
            bad += not ok
            print(f"OGGUARD pick {mw2} m={m} {dist}: ran {calls[0] if calls else 'torch'}: {'PASS' if ok else 'FAIL'} {msg}", flush=True)
    mod._run = run0
print("OGGUARD bad", bad)
