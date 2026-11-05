"""CUPTI timeline of flush -> graph(moe) replays: gap between the flush kernel's end and moe_kernel's start, and every
device activity in the graph. usage: python bench/gapprobe2.py sub.py [shape]"""
import sys, importlib.util, torch, fcntl, re, statistics, json, tempfile, os
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
name = sys.argv[2] if len(sys.argv) > 2 else 'd1'
bs, counts = ns['_DIAG_COUNTS'][name]
d = ns['_diag_inputs'](bs, counts, 'cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): sub.kernel_fn(d, st)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    for rep in range(6):
        flush.sum()
        g.replay()
        torch.cuda.synchronize()
fn = tempfile.mktemp(suffix='.json'); prof.export_chrome_trace(fn)
tr = json.load(open(fn)); os.remove(fn)
evs = [e for e in tr['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memset', 'gpu_memcpy', 'cuda_runtime', 'cuda_driver')]
evs.sort(key=lambda e: e['ts'])
gpu = [e for e in evs if e['cat'] in ('kernel', 'gpu_memset', 'gpu_memcpy')]
prev_end = None
for e in gpu:
    gap = e['ts'] - prev_end if prev_end is not None else 0
    print(f"{e['cat']:10s} {e['name'][:60]:60s} start+{gap:8.2f} dur {e['dur']:8.2f}")
    prev_end = e['ts'] + e['dur']
rt = [e for e in evs if e['cat'] in ('cuda_runtime', 'cuda_driver')]
for e in rt[-6:]:
    print('rt', e['name'], e['dur'])
