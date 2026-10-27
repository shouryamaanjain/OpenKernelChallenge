# Repeated A/B of the m = 128 / 256 candidates vs the current judge picks: T independent trials (each: GPU lock, 7 rounds
# x 61 interleaved cold-L2 graph replays, median), then per-candidate median over trials of (t - t_baseline).
# usage: python3 ab_final.py [trials]
import sys
from common import *

T = int(sys.argv[1]) if len(sys.argv) > 1 else 5
DECL = 'torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);'
RTWS = [(128, 32, 8), (128, 16, 8), (128, 16, 6), (64, 32, 8), (64, 32, 10), (64, 32, 7)]
src = '#define RTWS_LIST ' + ' '.join(f'RTWL({a}, {b}, {c})' for a, b, c in RTWS) + '\n' + open(HERE + '/rtws.cu').read()
ext = build('ar_rtws', src, 'void rtws_run(' + DECL, ['rtws_run'])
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


CANDS = {128: [('rtc2', (64, 8, 8, 128)), ('rtw', (128, 32, 16, 6)), ('rtws', (128, 32, 8, 8)), ('rtws', (128, 16, 8, 8)), ('rtws', (128, 16, 8, 6))],
         256: [('rtw', (128, 32, 8, 6)), ('rtc2', (64, 4, 8, 64)), ('rtws', (64, 32, 4, 8)), ('rtws', (64, 32, 4, 10)), ('rtws', (64, 32, 4, 7))]}
keep = []
for m, lst in CANDS.items():
    named = []
    for kind, c in lst:
        sb = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
        keep.append(sb)
        if kind == 'rtc2':
            fn = lambda x, out, c=c: ext_rtc2.rtc2_run(pk64, x, out, *c)
        elif kind == 'rtw':
            fn = lambda x, out, c=c, sb=sb: ext_rtw.rtw_run(hi, lo, x, out, sb[0], sb[1], *c)
        else:
            fn = lambda x, out, c=c, sb=sb: ext.rtws_run(packed(c[1]), empty, x, out, sb[0], sb[1], *c)
        ok, msg = check(fn, m, seeds=(7, 11, 13))
        print(f'  m={m} {kind}{c}: {"OK" if ok else "FAIL"} {msg}', flush=True)
        if not ok:
            continue
        x = make_inputs(m, 3)['x']
        out = torch.empty((m, 256), device='cuda')
        keep += [x, out]
        named.append((f'{kind}{c}', lambda fn=fn, x=x, out=out: fn(x, out)))
    trials = []
    for t in range(T):
        rows, tf = time_fns(named)
        trials.append({nm: v for nm, v, _, _ in rows})
        print(f'  m={m} trial {t}: ' + ' | '.join(f'{nm} {v:.2f}' for nm, v, _, _ in rows), flush=True)
        time.sleep(2)
    base = named[0][0]
    print(f'== m={m}: median over {T} trials (t us) and median of (t - {base})', flush=True)
    for nm, _ in named:
        v = statistics.median(tr[nm] for tr in trials)
        d = statistics.median(tr[nm] - tr[base] for tr in trials)
        print(f'   {v:6.2f}  {d:+6.2f}  {nm}', flush=True)
