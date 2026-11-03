# production kernel_fn on the xlab seeds (optionally after MAIN-at-bs32 calls, as the lab does), for memcheck
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
lab = importlib.util.spec_from_file_location('lab', 'sub_xlab108.py'); L = importlib.util.module_from_spec(lab); lab.loader.exec_module(L)
st = sub.prepare(w); torch.cuda.synchronize()
mode = sys.argv[2]
if mode == "main32":
    old = sub._X_W32_MAX_M; sub._X_W32_MAX_M = 0
    for seed in (41001, 41007):
        d = L._xlab_inputs(32, seed); d["config"] = {"bs": 32, "local_start": 0, "local_count": 32}
        sub._X_kernel_fn(d, st["ext"]); torch.cuda.synchronize(); print("main bs32", seed, flush=True)
    sub._X_W32_MAX_M = old
for bs, seed in ((128, 31001), (128, 20221), (256, 20059), (256, 31003), (256, 31004)):
    d = L._xlab_inputs(bs, seed); d["config"] = {"bs": bs, "local_start": 0, "local_count": 32}
    for _ in range(2):
        sub._X_kernel_fn(d, st["ext"]); torch.cuda.synchronize()
    print("ran", bs, seed, flush=True)
print("SANCHECK DONE", flush=True)
