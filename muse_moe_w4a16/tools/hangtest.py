"""Repeated calls of one case with a per-call watchdog: python tools/hangtest.py sub.py bs seed reps"""
import sys, importlib.util, torch, threading, os
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
bs, seed, reps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(bs=bs, sharding='ep8', seed=seed, device='cuda')
for r in range(reps):
    done = threading.Event()
    def wd():
        if not done.wait(20):
            print(f'HANG at rep {r}', flush=True); os._exit(3)
    th = threading.Thread(target=wd, daemon=True); th.start()
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    done.set()
print('ok', reps, 'reps', flush=True)
