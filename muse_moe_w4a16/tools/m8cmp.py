"""Standalone A/B: the decode-layer session's moe8 (+ moe8c combine) vs our kernel on judge-like inputs.
usage (in the container): python tools/m8cmp.py sub_v116c.py [seeds per shape]"""
import os, sys, json, importlib.util, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
m8spec = importlib.util.spec_from_file_location('m8src', os.environ.get('M8SRC', '/work/muse_decode_layer/dev/moe8_src.py'))
m8src = importlib.util.module_from_spec(m8spec); m8spec.loader.exec_module(m8src)
m8 = load_inline('m8cmp_moe8', cpp_sources=m8src.MOE8_CPP, cuda_sources=m8src.MOE8_SRC,
                 functions=['moe8_run', 'moe8c_run', 'moe8c_slices'],
                 extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
w2q = m8src.w2_quads(st['w2'].view(32, 256, 32, 1152))
G = torch.cuda.get_device_properties(0).multi_processor_count
z = torch.zeros((256 * 8, 4096), dtype=torch.float32, device='cuda')
E0 = torch.empty(0, device='cuda'); E0i = torch.zeros(4, device='cuda', dtype=torch.int32)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))['benchmarks']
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
    return statistics.median(ts), o

for c in cases:
    if c['bs'] > int(os.environ.get('MAXBS', '32')):
        continue
    for k in range(NS):
        case = dict(c); case['seed'] = c['seed'] + 1000 * k
        args = {kk: case[kk] for kk in ('bs', 'sharding', 'seed') if kk in case}
        for kk in case:
            if kk not in ('bs', 'sharding', 'seed', 'load', 'weight') and kk not in args: args[kk] = case[kk]
        d = ref.generate_input(**args, device='cuda')
        x = d['hidden_states'].contiguous(); ids = d['topk_ids'].contiguous(); wts = d['topk_weights'].contiguous()
        ls = torch.tensor([d['config']['local_start']], dtype=torch.int32, device='cuda')
        loc = ids[(ids >= d['config']['local_start']) & (ids < d['config']['local_start'] + 32)]
        cnt = torch.bincount((loc - d['config']['local_start']).long(), minlength=32)
        T = x.shape[0]
        def run8():
            out = torch.empty((T, 4096), dtype=torch.bfloat16, device='cuda')
            m8.moe8_run(x, ids, ls, st['w1'], w2q, st['gs1'], st['gs2'], z, G, E0, E0, E0, E0, wts, E0i)
            m8.moe8c_run(z, ids, ls, wts, st['postw'], out, E0, E0, st['gs2'], E0)
            return out
        def runs():
            return sub.kernel_fn(d, st)
        def run8k():   # moe8 alone (no combine): its z rows stay dirty, so re-zero them outside the timed graph
            m8.moe8_run(x, ids, ls, st['w1'], w2q, st['gs1'], st['gs2'], z, G, E0, E0, E0, E0, wts, E0i)
            return None
        t8, o8 = gtime(run8); ts, os_ = gtime(runs)
        t8k, _ = gtime(run8k, reps=10); z.zero_()
        ok8, m8msg = ref.check_implementation(d, o8, w); oks, smsg = ref.check_implementation(d, os_, w)
        print(f"{c['load']:>10s} seed+{k}: experts {int((cnt > 0).sum()):2d} max {int(cnt.max()):2d} | moe8 {t8:6.1f} us {'ok' if ok8 else 'FAIL ' + str(m8msg)[:40]} | ours {ts:6.1f} us {'ok' if oks else 'FAIL'} | ratio {t8 / ts:.3f} | moe8 kernel alone {t8k:6.1f}", flush=True)
