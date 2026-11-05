import sys, os, json, statistics
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work/muse_moe_w4a16')
import run as H
import torch
ref = H.load_module('/work/muse_moe_w4a16/reference.py', 'reference')
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
sub = H.Impl(sys.argv[1], 'submission', w)
st = sub.state
def show(tag):
    torch.cuda.synchronize()
    c = st['ctrl'].cpu().tolist()
    nz_inter = int((st['inter'].view(torch.int16) != -1).sum())
    nz_z = int((st['zbuf'].view(torch.int16) != -1).sum())
    print(f'{tag}: queue {c[0]} exit {c[1]} cnt1 {sum(c[64:96])} cnt2 {sum(c[96:128])} | non-sentinel inter {nz_inter} zbuf {nz_z}')
for case in cases['benchmarks']:
    data = H.gen(ref, case, w, seed=case['seed'])
    out = sub(data); show(case['load'] + ' eager')
    g, gout = H.capture(sub, data); show(case['load'] + ' captured')
    ts = []
    for r in range(5):
        H.flush_l2(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    show(case['load'] + ' replays ' + ' '.join(f'{t:.0f}' for t in ts))
    del g, gout
