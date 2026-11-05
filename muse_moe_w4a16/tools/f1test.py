"""F1 (moe8 fork) correctness + timing vs moe8+moe8c and our kernel, judge-like inputs.
usage (container): python tools/f1test.py sub_v118.py [seeds] [bs list]   env F1FLAGS (extra -D flags), F1DYN"""
import os, sys, json, importlib.util, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
def load_src(path):
    sp = importlib.util.spec_from_file_location('src_' + os.path.basename(path).replace('.', '_'), path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
f1s = load_src('/work/muse_moe_w4a16/tools/f1_src.py')
m8s = load_src('/work/muse_moe_w4a16/tools/moe8_src_snap.py')
base_fl = ['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-DM8_NCW=16', '-DM8_NSLOT=3', '-DM8_NOFUSED']
extra = [f for f in os.environ.get('F1FLAGS', '').split() if f]
f1 = load_inline('f1test_f1_' + str(abs(hash(tuple(extra))) % 10**6), cpp_sources=f1s.MOE8_CPP, cuda_sources=f1s.MOE8_SRC,
                 functions=['f1_run'], extra_cuda_cflags=base_fl + ['-DF1_COMBINE'] + extra, verbose=False)
m8 = load_inline('f1test_m8', cpp_sources=m8s.MOE8_CPP, cuda_sources=m8s.MOE8_SRC, functions=['moe8_run', 'moe8c_run'],
                 extra_cuda_cflags=base_fl, verbose=False)
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
BSL = [int(b) for b in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 8]
DYN = int(os.environ.get('F1DYN', '25'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
w2q = m8s.w2_quads(st['w2'].view(32, 256, 32, 1152))
G = torch.cuda.get_device_properties(0).multi_processor_count
z = torch.zeros((32 * 8, 4096), dtype=torch.float32, device='cuda')
z2 = torch.zeros((32 * 8, 4096), dtype=torch.float32, device='cuda')
E0 = torch.empty(0, device='cuda')
pool1 = torch.zeros(4, dtype=torch.int32, device='cuda'); pool2 = torch.zeros(4, dtype=torch.int32, device='cuda')
done = torch.zeros(2, dtype=torch.int32, device='cuda')
ls = torch.zeros(1, dtype=torch.int32, device='cuda')
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)

def gtime(fn, reps=25):
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts), o, g

for bs in BSL:
    for k in range(NS):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=5000 + 17 * bs + k, device='cuda')
        x = d['hidden_states'].contiguous(); ids = d['topk_ids'].contiguous(); wts = d['topk_weights'].contiguous()
        loc = ids[(ids >= 0) & (ids < 32)]; cnt = torch.bincount(loc.long(), minlength=32)
        T = x.shape[0]
        out1 = torch.empty((T, 4096), dtype=torch.bfloat16, device='cuda')
        out2 = torch.empty((T, 4096), dtype=torch.bfloat16, device='cuda')
        def runf1():
            f1.f1_run(x, ids, ls, st['w1'], w2q, st['gs1'], st['gs2'], z, G, DYN, wts, st['postw'], out1, pool1, done)
            return out1
        def runm8():
            m8.moe8_run(x, ids, ls, st['w1'], w2q, st['gs1'], st['gs2'], z2, G | (DYN << 32), E0, E0, E0, E0, wts, pool2)
            m8.moe8c_run(z2, ids, ls, wts, st['postw'], out2, E0, E0, st['gs2'], E0)
            return out2
        def runs():
            return sub.kernel_fn(d, st)
        tf, of, gf = gtime(runf1); tm, om, _ = gtime(runm8); ts, os_, _ = gtime(runs)
        okf, msgf = ref.check_implementation(d, of, w); okm, _ = ref.check_implementation(d, om, w)
        # fresh-input replays of the F1 graph: change ids / x / wts in place, check every replay
        bad = 0
        for r in range(6):
            d2 = ref.generate_input(bs=bs, sharding='ep8', seed=9000 + 31 * bs + 7 * k + r, device='cuda')
            x.copy_(d2['hidden_states']); ids.copy_(d2['topk_ids']); wts.copy_(d2['topk_weights'])
            flush.sum(); gf.replay(); torch.cuda.synchronize()
            ok2, _ = ref.check_implementation(d2, out1, w)
            bad += 0 if ok2 else 1
        print(f"bs {bs:2d} seed {k}: experts {int((cnt > 0).sum()):2d} | F1 {tf:6.1f} us {'ok' if okf else 'FAIL ' + str(msgf)[:60]} fresh-bad {bad}"
              f" | moe8+c {tm:6.1f} {'ok' if okm else 'FAIL'} | ours {ts:6.1f} | F1/ours {tf / ts:.3f}", flush=True)
