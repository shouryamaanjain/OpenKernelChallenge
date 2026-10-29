# run a probe file's prepare() locally (weights from reference.generate_weights), then a kernel_fn sanity check.
# usage (container): flock /work/.gpu.lock python scratch/agent_m256/probe_local.py scratch/agent_m256/probe_m256.py
import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location("pm", sys.argv[1]); pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time()
st = pm.prepare(W)
print(f"prepare {time.time() - t0:.0f}s", flush=True)
for layer, m in (("router", 128), ("router", 256), ("qkv_gate", 1), ("router", 9)):
    d = ref.generate_input(m, layer, seed=5)
    o = pm.kernel_fn(d, st)
    ok, msg = ref.check_implementation(d, o, W)
    print("kernel_fn check", layer, m, ok, msg[:100])
