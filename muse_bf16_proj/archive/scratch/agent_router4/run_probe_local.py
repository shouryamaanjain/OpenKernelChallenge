# agent_router4: run probe_rtz.py's prepare() locally (container; takes the GPU lock itself) + one kernel_fn smoke call.
import os, sys, time, fcntl, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import torch
import reference as ref
spec = importlib.util.spec_from_file_location('probe', '/work/muse_bf16_proj/scratch/agent_router4/probe_rtz.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    t0 = time.time()
    st = M.prepare(W)
    print(f'[local] prepare {time.time() - t0:.0f}s', flush=True)
    data = ref.generate_input(128, 'router', seed=1)
    out = M.kernel_fn(data, st)
    ok, msg = ref.check_implementation(data, out, W)
    print('[local] kernel_fn router m=128:', ok, msg, flush=True)
