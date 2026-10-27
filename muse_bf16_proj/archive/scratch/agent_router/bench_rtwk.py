# rtwk (rtws + K-phase consumer warpgroups) vs rtws / rtw / rtc2 baselines.
# usage: python3 bench_rtwk.py m:MT,NC,KSPL,STG,KQ ...   (KQ = 0: plain rtws of that MT,NC,KSPL,STG)
import sys
from common import *

cfgs = []
for a in sys.argv[1:]:
    m, c = a.split(':')
    cfgs.append((int(m), tuple(int(v) for v in c.split(','))))
inst = sorted({c[0:2] + (c[3],) for _, c in cfgs if c[4] == 0} | {(128, 16, 8), (64, 32, 8), (128, 32, 8)})
src = '#define RTWS_LIST ' + ' '.join(f'RTWL({a}, {b}, {c})' for a, b, c in inst) + '\n' + open(HERE + '/rtws.cu').read()
instk = sorted({c[0:2] + (c[3], c[4]) for _, c in cfgs if c[4] > 0})
srck = '#define RTWK_LIST ' + ' '.join(f'RTWK({a}, {b}, {c}, {d})' for a, b, c, d in instk) + '\n' + open(HERE + '/rtwk.cu').read()
DECL = 'torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);'
ext = build('ar_rtws', src, 'void rtws_run(' + DECL, ['rtws_run'], flags=['-Xptxas=-v'] if os.environ.get('PTXV') else [])
extk = build('ar_rtwk', srck, 'void rtwk_run(' + DECL.replace('int64_t STG);', 'int64_t STG, int64_t KQ);'), ['rtwk_run'], flags=['-Xptxas=-v'] if os.environ.get('PTXV') else [])
ext_rtw = build('ar_rtw', open(HERE + '/rtw_snap.cu').read(), 'void rtw_run(' + DECL, ['rtw_run'])
ext_rtc2 = build('ar_rtc2', open(HERE + '/rtc2_snap.cu').read(), 'void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);', ['rtc2_run'])
W, w, hi, lo = weights()
pk64 = rtc2_pack(hi, lo).cuda()
empty = torch.empty(0, dtype=BF, device='cuda')
_pk = {}


def packed(NC):
    if NC not in _pk:
        _pk[NC] = torch.stack([hi.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64)
    return _pk[NC]


def sync_bufs():
    return (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))


BASE = {128: [('rtc2', (64, 8, 8, 128)), ('rtw', (128, 32, 16, 6)), ('rtws', (128, 16, 8, 8)), ('rtws', (128, 32, 8, 8))],
        256: [('rtw', (128, 32, 8, 6)), ('rtws', (64, 32, 4, 8))]}
for m in sorted({m for m, _ in cfgs}):
    lst = BASE.get(m, []) + [('rtws' if c[4] == 0 else 'rtwk', c[:4] if c[4] == 0 else c) for mm, c in cfgs if mm == m]
    named, keep = [], []
    for kind, c in lst:
        sb = sync_bufs()
        keep.append(sb)
        if kind == 'rtc2':
            fn = lambda x, out, c=c: ext_rtc2.rtc2_run(pk64, x, out, *c)
        elif kind == 'rtw':
            fn = lambda x, out, c=c, sb=sb: ext_rtw.rtw_run(hi, lo, x, out, sb[0], sb[1], *c)
        elif kind == 'rtwp':
            fn = lambda x, out, c=c, sb=sb: ext_rtw.rtw_run(packed(c[1]), empty, x, out, sb[0], sb[1], *c)
        elif kind == 'rtws':
            fn = lambda x, out, c=c, sb=sb: ext.rtws_run(packed(c[1]), empty, x, out, sb[0], sb[1], *c)
        else:
            fn = lambda x, out, c=c, sb=sb: extk.rtwk_run(packed(c[1]), empty, x, out, sb[0], sb[1], *c)
        nm = f'{kind}{c}'
        try:
            ok, msg = check(fn, m)
        except Exception as e:
            ok, msg = False, str(e)[:300]
        print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
        if not ok:
            continue
        x = make_inputs(m, 3)['x']
        out = torch.empty((m, 256), device='cuda')
        keep += [x, out]
        named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
    rows, tf = time_fns(named)
    report(m, rows, tf)
