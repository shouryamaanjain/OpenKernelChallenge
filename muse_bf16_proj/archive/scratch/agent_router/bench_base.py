# Baselines: the current judge picks (rrt / rtc2 / rtw from snapshots of src/) at m = 16, 32, 128, 256 on this GPU.
# usage (container): python3 bench_base.py [m,...]
import sys
from common import *

MS = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else '16,32,128,256').split(',')]
RRT = [(2, 16, 8, 4, 9), (4, 16, 4, 4, 0), (2, 16, 8, 4, 0), (4, 16, 4, 4, 9)]
src_rrt = '#define RRT_LIST ' + ' '.join(f'RRTX({a}, {b}, {c}, {d}, {e})' for a, b, c, d, e in RRT) + '\n' + open(HERE + '/rtr_base.cu').read()
ext_rrt = build('ar_rrt', src_rrt, 'void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);', ['rrt_run'])
ext_rtc2 = build('ar_rtc2', open(HERE + '/rtc2_snap.cu').read(), 'void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);', ['rtc2_run'])
ext_rtw = build('ar_rtw', open(HERE + '/rtw_snap.cu').read(), 'void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);', ['rtw_run'])

W, w, hi, lo = weights()
pk64 = rtc2_pack(hi, lo).cuda()
sync = {}


def cands(m):
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    c = []
    if m <= 32:
        for (a, cs, wk, p, o) in RRT:
            if a == mt:
                c.append((f'rrt({cs},{wk},{p | (o << 8)})', lambda x, out, cs=cs, wk=wk, p=p, o=o: ext_rrt.rrt_run(rrt_units(hi, lo, cs, wk), x, out, mt, cs, wk, p | (o << 8))))
    rtc = {16: [(16, 16, 4, 64)], 32: [(32, 16, 4, 64), (16, 8, 8, 64)], 128: [(64, 8, 8, 128), (64, 8, 8, 64)], 256: [(64, 4, 8, 64)]}[m]
    for (nt, cs, stg, pr) in rtc:
        c.append((f'rtc2({nt},{cs},{stg},{pr})', lambda x, out, a=(nt, cs, stg, pr): ext_rtc2.rtc2_run(pk64, x, out, *a)))
    if m >= 128:
        rw = {128: [(128, 32, 16, 6)], 256: [(128, 32, 8, 6), (128, 64, 16, 4)]}[m]
        for a in rw:
            if a not in sync:
                sync[a] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
            tk, rd = sync[a]
            c.append((f'rtw{a}', lambda x, out, a=a, tk=tk, rd=rd: ext_rtw.rtw_run(hi, lo, x, out, tk, rd, *a)))
    return c


for m in MS:
    named, keep = [], []
    for nm, fn in cands(m):
        ok, msg = check(fn, m)
        print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
        if not ok:
            continue
        x = make_inputs(m, 3)['x']
        out = torch.empty((m, 256), device='cuda')
        keep += [x, out]
        named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
    rows, tf = time_fns(named)
    report(m, rows, tf)
