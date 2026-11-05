"""Paired A-path A/B (our moe_kernel, b8 / b32 builds) on judge-like routings, cold L2, alternating order.
usage: SUB=sub_x.py AFLAGS='...' BFLAGS='...' python scratch/apair.py [grid] [reps] [bs]"""
import os, sys, importlib.util, statistics, re
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
grid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 150
bs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
sub = os.environ.get('SUB', 'sub_v338pk2.py')
spec = importlib.util.spec_from_file_location('subm', '/work/muse_moe_w4a16/' + sub)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
own = m._own_prepare(w)
if grid: own['grid'] = grid
b = m._bucket(bs)
def build(extra, tag):
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + m.BASE_FLAGS + m._bucket_flags(b) + m.EXTRA_FLAGS + extra
    name = "apair_%s_b%d_" % (re.sub(r'\W', '', sub), b) + "".join(re.sub(r"\W", "_", f.replace("-D", "_")) for f in extra) + tag
    return load_inline(name, cpp_sources=m.CPP_SRC, cuda_sources=m.CUDA_SRC, functions=["moe_forward"], extra_cuda_cflags=flags, verbose=False)
fa = [f for f in os.environ.get('AFLAGS', '').split() if f]; fb = [f for f in os.environ.get('BFLAGS', '').split() if f]
ma = build(fa, 'A'); mb = build(fb, 'B')
def mkstate():
    st = dict(own)
    for k in ('inter', 'zbuf', 'prevr', 'ctrl', 'xp', 'ip'):
        st[k] = own[k].clone()
    return st
sa, sb = mkstate(), mkstate()
d0 = ref.generate_input(bs, 'ep8', 1, device=dev)
sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
oa = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev); ob = torch.empty_like(oa)
def run(mod, st, out):
    mod.moe_forward(sx, sid, stw, d0['config']['local_start'], st['w1'], st['w2'], st['gs1'], st['gs2'], st['postw'], st['inter'],
                    st['zbuf'], out, st['ctrl'], st['xp'], st['ip'], st['prevr'], st['grid'], m.RR)
fns = {'A': lambda: run(ma, sa, oa), 'B': lambda: run(mb, sb, ob)}
graphs = {}
for k, f in fns.items():
    f(); torch.cuda.synchronize(); f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    graphs[k] = g
flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
ta, tb = [], []
bad = 0
for r in range(reps):
    d = ref.generate_input(bs, 'ep8', 888000 + r, device=dev)
    sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
    t = {}
    for k in (('A', 'B') if r % 2 == 0 else ('B', 'A')):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); graphs[k].replay(); e1.record(); torch.cuda.synchronize()
        t[k] = e0.elapsed_time(e1) * 1e3
    ta.append(t['A']); tb.append(t['B'])
    if r % 20 == 0:
        ok, msg = ref.check_implementation(d, ob, w)
        if not ok or not torch.equal(oa, ob):
            bad += 1; print('MISMATCH/DIFF r', r, ok, msg, torch.equal(oa, ob), flush=True)
rat = [a / b_ for a, b_ in zip(ta, tb)]
print('A path bs %d grid %d A=%s B=%s: A %.2f | B %.2f us | median A/B %.4f (>1: B faster) | bad %d' % (
    bs, own['grid'], ' '.join(fa), ' '.join(fb), statistics.median(ta), statistics.median(tb), statistics.median(rat), bad), flush=True)
