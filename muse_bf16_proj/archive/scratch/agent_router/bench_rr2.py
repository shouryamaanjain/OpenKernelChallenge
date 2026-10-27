# rr2 (rrt with RT strips per warp) vs rrt baselines at m = 16 / 32.
# usage: python3 bench_rr2.py m:MT,RT,CS,WK,P,OPT ...
import sys
from common import *

cfgs = []
for a in sys.argv[1:]:
    m, c = a.split(':')
    cfgs.append((int(m), tuple(int(v) for v in c.split(','))))
inst = sorted({c for _, c in cfgs})
src = '#define RR2_LIST ' + ' '.join(f'RR2X({a}, {b}, {c}, {d}, {e}, {f})' for a, b, c, d, e, f in inst) + '\n' + open(HERE + '/rr2.cu').read()
ext = build('ar_rr2', src, 'void rr2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t RT, int64_t CS, int64_t WK, int64_t P);', ['rr2_run'],
            flags=['-Xptxas=-v'] if os.environ.get('PTXV') else [])
RRT = [(2, 16, 8, 4, 9), (4, 16, 4, 4, 0)]
src_rrt = '#define RRT_LIST ' + ' '.join(f'RRTX({a}, {b}, {c}, {d}, {e})' for a, b, c, d, e in RRT) + '\n' + open(HERE + '/rtr_base.cu').read()
ext_rrt = build('ar_rrt', src_rrt, 'void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);', ['rrt_run'])
W, w, hi, lo = weights()
_b = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).cuda()
_uc = {}


def rr2_units(RT, CS, WK):
    if (RT, CS, WK) not in _uc:
        KU = 128 // CS // WK
        _uc[(RT, CS, WK)] = _b.view(16 // RT, RT, CS, WK, KU, 2, 32, 4, 16).permute(0, 2, 3, 4, 1, 5, 7, 6, 8).reshape(16 // RT * CS * WK, 2 * KU * RT, 2048).contiguous()
    return _uc[(RT, CS, WK)]


for m in sorted({m for m, _ in cfgs}):
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    lst = [(f'rrt({cs},{wk},{p | (o << 8)})', lambda x, out, cs=cs, wk=wk, p=p, o=o: ext_rrt.rrt_run(rrt_units(hi, lo, cs, wk), x, out, mt, cs, wk, p | (o << 8)))
           for (a, cs, wk, p, o) in RRT if a == mt]
    for mm, c in cfgs:
        if mm == m:
            MT, RT, CS, WK, P, O = c
            lst.append((f'rr2{c}', lambda x, out, c=c: ext.rr2_run(rr2_units(c[1], c[2], c[3]), x, out, c[0], c[1], c[2], c[3], c[4] | (c[5] << 8))))
    named, keep = [], []
    for nm, fn in lst:
        try:
            ok, msg = check(fn, m)
        except Exception as e:
            ok, msg = False, str(e)[:300]
        print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
        if not ok and not (len(nm) > 3 and nm.startswith('rr2') and eval(nm[3:])[5] & 96):
            continue
        x = make_inputs(m, 3)['x']
        out = torch.empty((m, 256), device='cuda')
        keep += [x, out]
        named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
    rows, tf = time_fns(named)
    report(m, rows, tf)
