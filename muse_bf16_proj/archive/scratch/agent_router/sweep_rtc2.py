# rtc2 geometry sweep (rtc2x.cu = rtc2 snapshot + NT=128 + instantiation list) vs the baselines, per m.
# usage: python3 sweep_rtc2.py m:NT,CS,STG,PROMO ...   (baselines of that m are added automatically)
import sys
from common import *

cfgs = []
for a in sys.argv[1:]:
    m, c = a.split(':')
    cfgs.append((int(m), tuple(int(v) for v in c.split(','))))
inst = sorted({c[:3] for _, c in cfgs} | {(64, 8, 8), (64, 4, 8)})
src = '#define RTC2_LIST ' + ' '.join(f'RTC2L({a}, {b}, {c})' for a, b, c in inst) + '\n' + open(HERE + '/rtc2x.cu').read()
ext = build('ar_rtc2x', src, 'void rtc2x_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);', ['rtc2x_run'])
ext_rtw = build('ar_rtw', open(HERE + '/rtw_snap.cu').read(), 'void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);', ['rtw_run'])
W, w, hi, lo = weights()
pk64 = rtc2_pack(hi, lo).cuda()
BASE = {128: [('rtc2', (64, 8, 8, 128)), ('rtw', (128, 32, 16, 6))], 256: [('rtw', (128, 32, 8, 6))], 32: [], 16: []}
sync = {}
for m in sorted({m for m, _ in cfgs}):
    lst = BASE.get(m, []) + [('rtc2', c) for mm, c in cfgs if mm == m]
    named, keep = [], []
    for kind, c in lst:
        if kind == 'rtc2':
            fn = lambda x, out, c=c: ext.rtc2x_run(pk64, x, out, *c)
        else:
            if c not in sync:
                sync[c] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
            fn = lambda x, out, c=c: ext_rtw.rtw_run(hi, lo, x, out, sync[c][0], sync[c][1], *c)
        nm = f'{kind}{c}'
        try:
            ok, msg = check(fn, m)
        except Exception as e:
            ok, msg = False, str(e)[:200]
        if not ok:
            print(f'  m={m} {nm}: FAIL {msg}', flush=True)
            continue
        x = make_inputs(m, 3)['x']
        out = torch.empty((m, 256), device='cuda')
        keep += [x, out]
        named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
    rows, tf = time_fns(named)
    report(m, rows, tf)
