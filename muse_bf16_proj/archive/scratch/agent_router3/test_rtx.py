# agent_router3: correctness + local (H100) judge-style timing of rtx next to the current router picks (rtc2 / rtw / rtws).
# usage: flock-free (takes /work/.gpu.lock itself): python scratch/agent_router3/test_rtx.py [m ...]
#   env RTX="nt,es,kbc,stg[,promo];..." overrides the rtx list; TL=1 prints per-CTA timelines; TRIALS=n timing repeats
from common3 import *
import common3

RTX = [  # (NT, ES, KBC, STG, PROMO)
    (128, 1, 8, 8, 128), (128, 0, 4, 4, 128), (64, 0, 8, 8, 128), (64, 1, 16, 12, 128), (128, 1, 16, 8, 128),
    (256, 1, 8, 4, 128), (128, 0, 8, 6, 128), (256, 0, 4, 4, 128),
]
if os.environ.get('RTX'):
    RTX = [tuple(int(v) for v in c.split(',')) for c in os.environ['RTX'].split(';')]
RTX = [c if len(c) >= 5 else c + (128,) for c in RTX]
RTX = [c if len(c) >= 6 else c + (0,) for c in RTX]   # (NT, ES, KBC, STG, PROMO, ABL)
RTXP = [tuple(int(v) for v in c.split(',')) for c in os.environ.get('RTXP', '').split(';') if c]
RTXP = [c + (128, 0)[len(c) - 4:] for c in RTXP]          # (NT, EP, KBC, WSTG, PROMO, ABL)
RTXH = [tuple(int(v) for v in c.split(',')) for c in os.environ.get('RTXH', '').split(';') if c]
RTXH = [c + (128, 0)[len(c) - 4:] for c in RTXH]          # (NTP, TP, KBC, XSTG, PROMO, ABL)
lsth = []
for c in RTXH:
    if c[:4] not in lsth:
        lsth.append(c[:4])
lstp = []
for c in RTXP:
    if c[:4] not in lstp:
        lstp.append(c[:4])
lst = []
for c in RTX:
    if c[:4] not in lst:
        lst.append(c[:4])
ext = build('ar3_rtx', cuda_source(lst, rtxp_list=lstp or None, rtxh_list=lsth or None))
if os.environ.get('BUILD_ONLY'):
    sys.exit(0)
ms = [int(a) for a in sys.argv[1:]] or [128, 256]
T = int(os.environ.get('TRIALS', '1'))
W, w, hi, lo = weights()
PK = {}


def pk(key, f):
    if key not in PK:
        PK[key] = f()
    return PK[key]


SYNC = {}


def sync(key):
    if key not in SYNC:
        SYNC[key] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
    return SYNC[key]


empty_bf = torch.empty(0, dtype=BF, device='cuda')
nol = torch.empty(0, dtype=torch.int64, device='cuda')


def rtx_fn(c, tl=nol):
    nt, es, kbc, stg, promo, abl = c
    def f(x, out):
        tk, rd = sync(('rtx',) + c)
        ext.rtx_run(pk(('es', es), lambda: pack(hi, lo, es)), x, out, tk, rd, tl, nt, es, kbc, stg, promo, abl)
    return f


def rtxp_fn(c, tl=nol):
    nt, ep, kbc, wstg, promo, abl = c
    def f(x, out):
        tk, rd = sync(('rtxp',) + c)
        ext.rtxp_run(pk(('es', 1), lambda: pack(hi, lo, 1)), x, out, tk, rd, tl, nt, ep, kbc, wstg, promo, abl)
    return f


def rtxh_fn(c, tl=nol):
    ntp, tp, kbc, xstg, promo, abl = c
    def f(x, out):
        tk, rd = sync(('rtxh',) + c)
        ext.rtxh_run(pk(('es', 1), lambda: pack(hi, lo, 1)), x, out, tk, rd, tl, ntp, tp, kbc, xstg, promo, abl)
    return f


def base_list(m):
    L = []
    if m <= 128:
        L += [('rtc2(64,8,8,64)', lambda x, out: ext.rtc2_run(pk(('es', 0), lambda: pack(hi, lo, 0)), x, out, 64, 8, 8, 64)),
              ('rtc2(64,8,8,128)', lambda x, out: ext.rtc2_run(pk(('es', 0), lambda: pack(hi, lo, 0)), x, out, 64, 8, 8, 128)),
              ('rtws(128,16,8,6)', lambda x, out: ext.rtws_run(pk(('nc', 16), lambda: pack_nc(hi, lo, 16)), empty_bf, x, out, *sync('rtws16'), 128, 16, 8, 6))]
    else:
        L += [('rtw(128,32,8,6)', lambda x, out: ext.rtw_run(hi, lo, x, out, *sync('rtw32'), 128, 32, 8, 6)),
              ('rtws(64,32,4,8)', lambda x, out: ext.rtws_run(pk(('nc', 32), lambda: pack_nc(hi, lo, 32)), empty_bf, x, out, *sync('rtws32'), 64, 32, 4, 8))]
    return L


with gpu_lock():
    for m in ms:
        gx = lambda c: ((m + c[0] - 1) // c[0]) * (256 // (32 if c[1] else 64)) * (128 // c[2])
        gp = lambda c: ((m + c[0] - 1) // c[0]) * (8 // c[1]) * (128 // c[2])
        gh = lambda c: ((m + c[0] * c[1] - 1) // (c[0] * c[1])) * 8 * (128 // c[2])
        lst_ = ((base_list(m) if not os.environ.get('NOBASE') else []) + [(f'rtx{c}', rtx_fn(c)) for c in RTX if gx(c) <= 132]
                + [(f'rtxp{c}', rtxp_fn(c)) for c in RTXP if gp(c) <= 132] + [(f'rtxh{c}', rtxh_fn(c)) for c in RTXH if gh(c) <= 132])
        named, keep = [], []
        for nm, fn in lst_:
            try:
                if 'rtx' in nm and eval(nm[4:] if nm.startswith(('rtxp', 'rtxh')) else nm[3:])[5]:   # ablation: inexact by design, run once
                    fn(ref.generate_input(m, 'router', seed=3)['x'], torch.empty((m, 256), device='cuda')); torch.cuda.synchronize()
                    ok, msg = True, 'ablation (not checked)'
                else:
                    ok, msg = check(fn, m)
            except Exception as e:
                ok, msg = False, str(e)[:300]
            print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
            if not ok:
                continue
            x = ref.generate_input(m, 'router', seed=3)['x']
            out = torch.empty((m, 256), device='cuda')
            keep += [x, out]
            named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
        if os.environ.get('CHECK_ONLY'):
            continue
        trials = []
        for t in range(T):
            rows, tf = time_fns(named)
            report(m, rows, tf)
            trials.append({nm: v for nm, v, _, _ in rows})
        if T > 1:
            base = named[0][0]
            print(f'== m={m}: median over {T} trials, median of (t - {base})', flush=True)
            for nm, _ in sorted(named, key=lambda r: statistics.median(tr[r[0]] for tr in trials)):
                print(f'   {statistics.median(tr[nm] for tr in trials):6.2f}  {statistics.median(tr[nm] - tr[base] for tr in trials):+6.2f}  {nm}', flush=True)
        if os.environ.get('TL'):
            named_tl = []
            for c in [c for c in RTX if gx(c) <= 132] + [('p',) + c for c in RTXP if gp(c) <= 132] + [('h',) + c for c in RTXH if gh(c) <= 132]:
                isp, ish = c[0] == 'p', c[0] == 'h'
                c = c[1:] if (isp or ish) else c
                nt, es, kbc = c[0], c[1], c[2]
                G = gh(c) if ish else ((m + nt - 1) // nt) * ((8 // es) if isp else (256 // (32 if es else 64))) * (128 // kbc)
                tl = torch.zeros(G * 8, dtype=torch.int64, device='cuda')
                x = ref.generate_input(m, 'router', seed=3)['x']
                out = torch.empty((m, 256), device='cuda')
                f = rtxh_fn(c, tl) if ish else (rtxp_fn(c, tl) if isp else rtx_fn(c, tl))
                g = graph(lambda: f(x, out))
                vals = []
                for _ in range(9):
                    common3.FL.sum(); g.replay(); torch.cuda.synchronize()
                    a = tl.view(G, 8).double()
                    t0 = a[:, 0].min()
                    vals.append((a - t0) / 1e3)
                v = torch.stack(vals).median(dim=0).values   # [G, 8] us, median over replays
                names = ['start', 'first', 'last', 'loop', 'staged', 'epoch', 'reduced']
                print(f'   TL rtx{"p" if isp else ("h" if ish else "")}{c} m={m}: ' + '  '.join(f'{names[i]} {float(v[:, i].median()):.2f}/{float(v[:, i].max()):.2f}' for i in range(7)), flush=True)
