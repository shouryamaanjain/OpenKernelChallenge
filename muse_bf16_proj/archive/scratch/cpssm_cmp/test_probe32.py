# Local dry run of probe/probe32.py's _probe32 (timing sections under the shared GPU lock); also times prepare()
# of the probe (CANDS cleared, no main-extension build) and checks kernel_fn on one shape.
import os, sys, time, fcntl, contextlib, importlib.util
import torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref


@contextlib.contextmanager
def gpu_lock():
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        yield


spec = importlib.util.spec_from_file_location('probe32', '/work/muse_bf16_proj/probe/probe32.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
p.P32_TIMING_LOCK = gpu_lock
p.P32_BUDGET_S = 100000          # local lock waits are not probe time
if len(sys.argv) > 2:
    p.P32_LAYERS = tuple(sys.argv[2].split(','))
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time()
if len(sys.argv) > 1 and sys.argv[1] == 'full':
    st = p.prepare(W)
    print(f"prepare() total {time.time() - t0:.0f}s", flush=True)
    data = ref.generate_input(16, 'pooler', seed=3)
    out = p.kernel_fn(data, st)
    print('kernel_fn pooler m=16 check:', ref.check_implementation(data, out, W), flush=True)
else:
    p._probe32(torch.device('cuda'), W)
    print(f"_probe32 total {time.time() - t0:.0f}s", flush=True)
