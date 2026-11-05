"""Split the cold-code cost: call B (cold weights) after a flush (code cold everywhere), after call A + a big dummy
kernel (our code warm in L2, SM i-caches overwritten by ~200 KB of other code), and right after call A (code warm in
L2 and probably in the i-caches). usage: python tools/coldcode2.py sub.py [shapes]"""
import sys, importlib.util, torch, fcntl, statistics, re
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['d1', 'v1', 'd16n']
# dummy kernel: ~200 KB of straight-line code (distinct constants so nothing folds), run on all SMs
body = "\n".join(f"  x = x * {1.0001 + i * 1e-7:.9f}f + {i * 1e-6:.9f}f; y = y * x + {i * 3e-7:.9f}f;" for i in range(6000))
DUMMY = r'''
#include <torch/extension.h>
__global__ void __launch_bounds__(128) big(float* o, float s) {
  float x = s + threadIdx.x, y = s;
''' + body + r'''
  if (x + y == 12345.f) o[threadIdx.x] = x + y;
}
void run(torch::Tensor o, double s) { big<<<264, 128>>>(o.data_ptr<float>(), (float)s); }
'''
dm = load_inline("bigcode2", cpp_sources="void run(torch::Tensor o, double s);", cuda_sources=DUMMY, functions=["run"],
                 extra_cuda_cflags=["-O1", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
o = torch.zeros(256, device='cuda')
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    dA = ns['_diag_inputs'](bs, counts, 'cuda'); dB = ns['_diag_inputs'](bs, counts, 'cuda')
    ids = dB['topk_ids'].clone(); loc = ids < 32; ids[loc] = (ids[loc] + 16) % 32; dB['topk_ids'] = ids
    gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    for _ in range(2):
        sub.kernel_fn(dA, st); sub.kernel_fn(dB, st)
    torch.cuda.synchronize()
    with torch.cuda.graph(gA):
        sub.kernel_fn(dA, st)
    with torch.cuda.graph(gB):
        sub.kernel_fn(dB, st)
    res = {0: [], 1: [], 2: []}
    for rep in range(24):
        for mode in ((0, 1, 2) if rep % 2 == 0 else (2, 1, 0)):
            flush.sum()
            if mode >= 1:
                gA.replay()
            if mode == 1:
                dm.run(o, 1.0)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gB.replay(); b.record()
            torch.cuda.synchronize()
            res[mode].append(a.elapsed_time(b) * 1e3)
    m = {k: statistics.median(v) for k, v in res.items()}
    print(f"{name:5s} cold {m[0]:7.1f} | L2-warm code, i-cache evicted {m[1]:7.1f} | warm {m[2]:7.1f} us", flush=True)
