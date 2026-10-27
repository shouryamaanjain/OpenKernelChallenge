# rrz (13-bit lossless hi / lo units of SGLang's exact split, lo zero code; rrt structure) vs rrt (BF16 units).
# usage: python3 bench_rrz.py m:MT,CS,WK,P,OPT[,WR] ...   [env TRIALS=n: repeat the timing n times]
import sys
from common import *
from z13 import pack_z13, z13_split

cfgs = []
for a in sys.argv[1:]:
    m, c = a.split(':')
    cfgs.append((int(m), tuple(int(v) for v in c.split(','))))
cfgs = [(m, c if len(c) == 6 else c + (1,)) for m, c in cfgs]
inst = sorted({c for _, c in cfgs})
src = '#define RRZ_LIST ' + ' '.join(f'RRZW({a}, {b}, {c}, {d}, {e}, {f})' for a, b, c, d, e, f in inst) + '\n' + open(HERE + '/rrz.cu').read()
ext = build('ar_rrz', src, 'void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);', ['rrz_run'],
            flags=['-Xptxas=-v'] if os.environ.get('PTXV') else [])
RRT = [(1, 16, 8, 4, 9), (2, 16, 8, 4, 9), (4, 16, 4, 4, 0)]
src_rrt = '#define RRT_LIST ' + ' '.join(f'RRTX({a}, {b}, {c}, {d}, {e})' for a, b, c, d, e in RRT) + '\n' + open(HERE + '/rtr_base.cu').read()
ext_rrt = build('ar_rrt', src_rrt, 'void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);', ['rrt_run'])
W, w, hi, lo = weights()
rhi, rlo, nres = z13_split(w)   # re-split pair (no lo zeros) for the plain-window variants (OPT without 64 / 128)
print(f're-split {nres} zero-lo weights for the plain variants', flush=True)
_zc = {}


def zunits(CS, WK, WR=1, zc=True):
    if (CS, WK, WR, zc) not in _zc:
        _zc[(CS, WK, WR, zc)] = pack_z13(hi, lo, CS, WK, WR, True) if zc else pack_z13(rhi, rlo, CS, WK, WR, False)
        print(f'  z13 units CS={CS} WK={WK} WR={WR} zc={zc}: {_zc[(CS, WK, WR, zc)][0].numel() / 1e6:.2f} MB, bases {_zc[(CS, WK, WR, zc)][1]} {_zc[(CS, WK, WR, zc)][2]}', flush=True)
    return _zc[(CS, WK, WR, zc)]


T = int(os.environ.get('TRIALS', '1'))
for m in sorted({m for m, _ in cfgs}):
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    lst = [(f'rrt({cs},{wk},{p | (o << 8)})', lambda x, out, cs=cs, wk=wk, p=p, o=o: ext_rrt.rrt_run(rrt_units(hi, lo, cs, wk), x, out, mt, cs, wk, p | (o << 8)))
           for (a, cs, wk, p, o) in RRT if a == mt]
    for mm, c in cfgs:
        if mm == m:
            lst.append((f'rrz{c}', lambda x, out, c=c, z=bool(c[4] & 192): ext.rrz_run(zunits(c[1], c[2], c[5], z)[0], x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), zunits(c[1], c[2], c[5], z)[1], zunits(c[1], c[2], c[5], z)[2], c[5])))
    named, keep = [], []
    for nm, fn in lst:
        try:
            ok, msg = check(fn, m, seeds=(7, 11, 13))
        except Exception as e:
            ok, msg = False, str(e)[:300]
        print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
        if not ok:
            continue
        x = make_inputs(m, 3)['x']
        out = torch.empty((m, 256), device='cuda')
        keep += [x, out]
        named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
    trials = []
    for t in range(T):
        rows, tf = time_fns(named)
        report(m, rows, tf)
        trials.append({nm: v for nm, v, _, _ in rows})
    if T > 1:
        base = named[0][0]
        print(f'== m={m}: median over {T} trials and median of (t - {base})', flush=True)
        for nm, _ in named:
            print(f'   {statistics.median(tr[nm] for tr in trials):6.2f}  {statistics.median(tr[nm] - tr[base] for tr in trials):+6.2f}  {nm}', flush=True)
