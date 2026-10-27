# Final small-m A/B: rrz (13-bit) vs rrt (BF16). Every trial re-allocates units / x / out (fresh DRAM placement) and
# re-captures the graphs, then times all candidates interleaved (GPU lock, 7 rounds x 61 cold-L2 replays).
# usage: python3 ab_small_final.py trials m:MT,CS,WK,P,OPT ...
import sys
from common import *
from z13 import pack_z13, z13_split

T = int(sys.argv[1])
cfgs = []
for a in sys.argv[2:]:
    m, c = a.split(':')
    cfgs.append((int(m), tuple(int(v) for v in c.split(','))))
inst = sorted({c for _, c in cfgs})
src = '#define RRZ_LIST ' + ' '.join(f'RRZW({a}, {b}, {c}, {d}, {e}, 1)' for a, b, c, d, e in inst) + '\n' + open(HERE + '/rrz.cu').read()
ext = build('ar_rrz', src, 'void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);', ['rrz_run'])
RRT = [(1, 16, 8, 4, 9), (2, 16, 8, 4, 9), (4, 16, 4, 4, 0)]
src_rrt = '#define RRT_LIST ' + ' '.join(f'RRTX({a}, {b}, {c}, {d}, {e})' for a, b, c, d, e in RRT) + '\n' + open(HERE + '/rtr_base.cu').read()
ext_rrt = build('ar_rrt', src_rrt, 'void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);', ['rrt_run'])
W, w, hi, lo = weights()
rhi, rlo, nres = z13_split(w)
packs = {}
for m, c in cfgs:
    zc = bool(c[4] & 192)
    k = (c[1], c[2], zc)
    if k not in packs:
        packs[k] = pack_z13(hi, lo, c[1], c[2], 1, True) if zc else pack_z13(rhi, rlo, c[1], c[2], 1, False)
for m in sorted({m for m, _ in cfgs}):
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    base = [(a, cs, wk, p, o) for (a, cs, wk, p, o) in RRT if a == mt]
    mine = [c for mm, c in cfgs if mm == m]
    # correctness once (fresh copies are bitwise equal)
    for (a, cs, wk, p, o) in base:
        ok, msg = check(lambda x, out: ext_rrt.rrt_run(rrt_units(hi, lo, cs, wk), x, out, mt, cs, wk, p | (o << 8)), m, seeds=(7, 11, 13))
        print(f'  m={m} rrt({cs},{wk},{p | (o << 8)}): {"OK" if ok else "FAIL"} {msg}', flush=True)
    for c in mine:
        u, bh, bl = packs[(c[1], c[2], bool(c[4] & 192))]
        ok, msg = check(lambda x, out, c=c, u=u, bh=bh, bl=bl: ext.rrz_run(u, x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), bh, bl, 1), m, seeds=(7, 11, 13))
        print(f'  m={m} rrz{c}: {"OK" if ok else "FAIL"} {msg}', flush=True)
    trials = []
    for t in range(T):
        named, keep = [], []
        for (a, cs, wk, p, o) in base:
            u = rrt_units(hi, lo, cs, wk).clone()
            x = make_inputs(m, 3 + t)['x'].clone(); out = torch.empty((m, 256), device='cuda'); keep += [u, x, out]
            named.append((f'rrt({cs},{wk},{p | (o << 8)})', lambda u=u, x=x, out=out, cs=cs, wk=wk, p=p, o=o: ext_rrt.rrt_run(u, x, out, mt, cs, wk, p | (o << 8))))
        for c in mine:
            u0, bh, bl = packs[(c[1], c[2], bool(c[4] & 192))]
            u = u0.clone()
            x = make_inputs(m, 3 + t)['x'].clone(); out = torch.empty((m, 256), device='cuda'); keep += [u, x, out]
            named.append((f'rrz{c}', lambda u=u, x=x, out=out, c=c, bh=bh, bl=bl: ext.rrz_run(u, x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), bh, bl, 1)))
        rows, tf = time_fns(named)
        trials.append({nm: v for nm, v, _, _ in rows})
        print(f'  m={m} trial {t}: ' + ' | '.join(f'{nm} {trials[-1][nm]:.2f}' for nm, _ in named), flush=True)
        del keep
    b0 = f'rrt({base[0][1]},{base[0][2]},{base[0][3] | (base[0][4] << 8)})'
    print(f'== m={m}: median over {T} trials (t us), median of (t - {b0}), trials faster than it', flush=True)
    for nm in trials[0]:
        d = [tr[nm] - tr[b0] for tr in trials]
        print(f'   {statistics.median(tr[nm] for tr in trials):6.2f}  {statistics.median(d):+6.2f}  {sum(v < 0 for v in d)}/{T}  {nm}', flush=True)
