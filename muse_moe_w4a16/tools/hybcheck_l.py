import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w); torch.cuda.synchronize()
import fcntl
_lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)  # after the compile
import threading, os as _os
threading.Timer(600, lambda: (print('WATCHDOG: checks took > 600 s (hang?)', flush=True), _os._exit(3))).start()  # GPU part only
bad = 0; n = 0
for bs in (1, 8, 16, 31, 32, 33, 48, 64, 100, 128, 200, 256, 300, 384, 400, 512):
    for seed in (11, 12, 13):
        for dist in ("normal", "skewed"):
            d = ref.generate_input(bs, 'ep8', seed=seed * 1000 + bs, dist=dist, device='cuda')
            out = sub.kernel_fn(d, st); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(d, out, w)
            n += 1
            if not ok:
                bad += 1; print('FAIL', bs, seed, dist, msg)
print(f'{n - bad}/{n} pass', flush=True)
_os._exit(0)
