import sys, os, json, statistics
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work/muse_moe_w4a16')
import run as H
import torch
ref = H.load_module('/work/muse_moe_w4a16/reference.py', 'reference')
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
sub = H.Impl(sys.argv[1], 'submission', w)
base = H.Impl('/work/muse_moe_w4a16/baseline.py', 'baseline', w)
idx = int(sys.argv[2])
order = sys.argv[3] if len(sys.argv) > 3 else 'all'
for i, case in enumerate(cases['benchmarks']):
    if order != 'all' and i != idx: continue
    data = H.gen(ref, case, w, seed=case['seed'])
    graphs = []
    for impl in (sub, base):
        impl(data); torch.cuda.synchronize()
        g, _ = H.capture(impl, data); graphs.append(g)
    if i != idx:
        continue
    with H.gpu_lock():
        fixed = H.graph_fixed_cost()
        t_pair = H.time_pair(graphs, 10, fixed)
        t_solo = H.time_pair(graphs[:1], 10, fixed)
    print(case['load'], 'paired sub ', ' '.join(f'{t:.0f}' for t in t_pair[0]))
    print(case['load'], 'paired base', ' '.join(f'{t:.0f}' for t in t_pair[1]))
    print(case['load'], 'solo sub   ', ' '.join(f'{t:.0f}' for t in t_solo[0]))
