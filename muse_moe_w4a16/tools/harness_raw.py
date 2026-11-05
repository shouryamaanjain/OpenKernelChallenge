import sys, os, json, statistics
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work/muse_moe_w4a16')
import run as H
import torch
ref = H.load_module('/work/muse_moe_w4a16/reference.py', 'reference')
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
sub = H.Impl(sys.argv[1], 'submission', w)
base = H.Impl('/work/muse_moe_w4a16/baseline.py', 'baseline', w)
case = cases['benchmarks'][int(sys.argv[2])]
data = H.gen(ref, case, w, seed=case['seed'])
graphs = []
for impl in (sub, base):
    impl(data); torch.cuda.synchronize()
    g, _ = H.capture(impl, data); graphs.append(g)
with H.gpu_lock():
    fixed = H.graph_fixed_cost()
    times = H.time_pair(graphs, 20, fixed)
print('sub ', ' '.join(f'{t:.0f}' for t in times[0]))
print('base', ' '.join(f'{t:.0f}' for t in times[1]))
