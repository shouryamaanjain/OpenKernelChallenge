"""Correctness check of a submission against reference.py on many routings.
usage: python tools/check.py sub.py [bs,bs,...] [--seeds N] [--dist skewed]"""
import argparse, importlib.util, sys, time
import torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref


def load(path):
    spec = importlib.util.spec_from_file_location('sub', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


ap = argparse.ArgumentParser()
ap.add_argument('sub')
ap.add_argument('bs', nargs='?', default='1,4,8,16,32,33,128,256,257')
ap.add_argument('--seeds', type=int, default=2)
ap.add_argument('--dist', default='normal')
ap.add_argument('--twice', action='store_true')
a = ap.parse_args()
sub = load(a.sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
t0 = time.time(); st = sub.prepare(w); torch.cuda.synchronize(); print(f'prepare {time.time()-t0:.1f}s')
worst = 0
for bs in [int(b) for b in a.bs.split(',')]:
    for seed in range(a.seeds):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=1000 + 17 * seed + bs, dist=a.dist, device='cuda')
        out = sub.kernel_fn(d, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(d, out, w)
        if a.twice:
            out2 = sub.kernel_fn(d, st); torch.cuda.synchronize()
            msg += f' | repeat maxdiff {float((out2.float()-out.float()).abs().max()):.2e}'
        ids = d['topk_ids']; loc = ids[ids < 32]
        cnt = torch.bincount(loc.long(), minlength=32)
        print(f'bs {bs:4d} seed {seed}: {"PASS" if ok else "FAIL"} {msg}  (pairs {loc.numel()}, experts {(cnt>0).sum().item()}, max {cnt.max().item()})')
