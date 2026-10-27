# memcheck one rd candidate: prepare() with only that candidate, then a few kernel_fn calls
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
probe, layer, b, code = sys.argv[1], sys.argv[2], int(sys.argv[3]), eval(sys.argv[4])
spec = importlib.util.spec_from_file_location("pm", probe)
pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
import reference as ref
pm.CANDS = {(layer, b): [code]}
if hasattr(pm, "TUNE_REPS"): pm.TUNE_REPS = 3
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = pm.prepare(W)
print("choice", st["choice"])
for m in (b, max(1, b - 3)):
    data = ref.generate_input(m, layer, seed=7)
    out = pm.kernel_fn(data, st)
    torch.cuda.synchronize()
    r = ref.ref_kernel(data, W)
    print(m, ref.compare(out, r, 1e-2) if hasattr(ref, "compare") else "")
print("done")
