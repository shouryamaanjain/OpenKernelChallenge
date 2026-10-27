# Final m = 128 / 256 A/B: rtws vs the current judge picks (rtc2 / rtw). Every trial re-allocates the packed weights,
# x and out (fresh DRAM placement), re-captures the graphs and times all candidates interleaved (cold L2, 7 x 61 replays).
# usage: NOLOCK=1 timeout 600 flock /work/.gpu.lock python3 ab_big_final.py trials
import sys
from common import *

T = int(sys.argv[1]) if len(sys.argv) > 1 else 6
DECL = 'torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);'
RTWS = [(128, 32, 8), (128, 16, 8), (128, 16, 6), (64, 32, 8), (64, 32, 10), (64, 32, 6)]
ext = build('ar_rtws', '#define RTWS_LIST ' + ' '.join(f'RTWL({a}, {b}, {c})' for a, b, c in RTWS) + '\n' + open(HERE + '/rtws.cu').read(), 'void rtws_run(' + DECL, ['rtws_run'])
ext_rtw = build('ar_rtw', open(HERE + '/rtw_snap.cu').read(), 'void rtw_run(' + DECL, ['rtw_run'])
ext_rtc2x = build('ar_rtc2x', '#define RTC2_LIST RTC2L(128, 8, 4) RTC2L(128, 8, 5)\n' + open(HERE + '/rtc2x.cu').read(), 'void rtc2x_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);', ['rtc2x_run'])
ext_rtc2 = build('ar_rtc2', open(HERE + '/rtc2_snap.cu').read(), 'void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);', ['rtc2_run'])
W, w, hi, lo = weights()
empty = torch.empty(0, dtype=BF, device='cuda')
PK = {NC: torch.stack([hi.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64) for NC in (16, 32)}
PK64 = rtc2_pack(hi, lo).cuda()
CANDS = {128: [('rtc2', (64, 8, 8, 128)), ('rtc2', (64, 8, 8, 64)), ('rtw', (128, 32, 16, 6)), ('rtws', (128, 32, 8, 8)), ('rtws', (128, 16, 8, 8)), ('rtws', (128, 16, 8, 6))],
         256: [('rtw', (128, 32, 8, 6)), ('rtc2x', (128, 8, 4, 64)), ('rtc2x', (128, 8, 5, 64)), ('rtws', (64, 32, 4, 8)), ('rtws', (64, 32, 4, 6))]}
MS = [int(v) for v in os.environ.get('MS', '128,256').split(',')]
CANDS = {m: CANDS[m] for m in MS}


def mk(kind, c, tensors):
    sb = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
    tensors.append(sb)
    if kind == 'rtc2':
        p = PK64.clone(); tensors.append(p)
        return lambda x, out: ext_rtc2.rtc2_run(p, x, out, *c)
    if kind == 'rtc2x':
        p = PK64.clone(); tensors.append(p)
        return lambda x, out: ext_rtc2x.rtc2x_run(p, x, out, *c)
    if kind == 'rtw':
        h, l = hi.clone(), lo.clone(); tensors += [h, l]
        return lambda x, out: ext_rtw.rtw_run(h, l, x, out, sb[0], sb[1], *c)
    p = PK[c[1]].clone(); tensors.append(p)
    return lambda x, out: ext.rtws_run(p, empty, x, out, sb[0], sb[1], *c)


for m, lst in CANDS.items():
    for kind, c in lst:
        ok, msg = check(mk(kind, c, []), m, seeds=(7, 11, 13))
        print(f'  m={m} {kind}{c}: {"OK" if ok else "FAIL"} {msg}', flush=True)
    trials = []
    for t in range(T):
        named, keep = [], []
        for kind, c in lst:
            fn = mk(kind, c, keep)
            x = make_inputs(m, 3 + t)['x'].clone(); out = torch.empty((m, 256), device='cuda'); keep += [x, out]
            named.append((f'{kind}{c}', lambda fn=fn, x=x, out=out: fn(x, out)))
        rows, tf = time_fns(named)
        trials.append({nm: v for nm, v, _, _ in rows})
        print(f'  m={m} trial {t}: ' + ' | '.join(f'{nm} {trials[-1][nm]:.2f}' for nm, _ in named), flush=True)
        del keep
    b0 = f'{lst[0][0]}{lst[0][1]}'
    print(f'== m={m}: median over {T} trials (t us), median of (t - {b0}), trials faster than it', flush=True)
    for nm in trials[0]:
        d = [tr[nm] - tr[b0] for tr in trials]
        print(f'   {statistics.median(tr[nm] for tr in trials):6.2f}  {statistics.median(d):+6.2f}  {sum(v < 0 for v in d)}/{T}  {nm}', flush=True)
