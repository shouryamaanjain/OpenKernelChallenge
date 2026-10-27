# agent_router3: run a probe's prepare() + kernel_fn on the 9 judge test shapes locally (smoke test). Wrap in flock for timing.
import sys, importlib.util, time, torch
sys.path.insert(0, '/work/muse_bf16_proj')
spec = importlib.util.spec_from_file_location("pm", sys.argv[1])
pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time()
st = pm.prepare(W)
print(f"prepare {time.time() - t0:.0f}s", flush=True)
for m, layer, dist in [(8, "router", "normal"), (9, "router", "outliers"), (130, "unpooler", "normal"), (33, "o", "normal")]:
    data = ref.generate_input(m, layer, seed=5, dist=dist)
    out = pm.kernel_fn(data, st); torch.cuda.synchronize()
    print(m, layer, ref.check_implementation(data, out, W), flush=True)
