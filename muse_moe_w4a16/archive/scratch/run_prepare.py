import sys, importlib.util, time, torch
sys.path.insert(0, "/work/muse_moe_w4a16")
import reference as R
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("labsub", path)
mod = importlib.util.module_from_spec(spec); sys.modules["labsub"] = mod; spec.loader.exec_module(mod)
w = R.generate_weights(R.WEIGHTS_SEED)
t0 = time.time()
st = mod.prepare(w)
print(f"prepare {time.time() - t0:.1f} s", flush=True)
for bs in (1, 8, 32):
    d = R.generate_input(bs, "ep8", seed=123 + bs)
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    print(bs, R.check_implementation(d, out, w))
