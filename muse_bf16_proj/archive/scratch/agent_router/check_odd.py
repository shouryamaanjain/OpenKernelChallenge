# Correctness of the new candidates at odd token counts and outlier inputs (reference.check_implementation, FP64, router
# tolerance 1e-4 + probe rows; plus rel L2 < 2e-5 and bitwise-exact one-hot rows), and on two other weight seeds (rrz).
import sys
from common import *
from z13 import pack_z13, z13_split

DECL = 'torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);'
RTWS = [(128, 32, 8), (128, 16, 8), (128, 16, 6), (64, 32, 8)]
ext = build('ar_rtws', '#define RTWS_LIST ' + ' '.join(f'RTWL({a}, {b}, {c})' for a, b, c in RTWS) + '\n' + open(HERE + '/rtws.cu').read(), 'void rtws_run(' + DECL, ['rtws_run'])
RRZ = [(1, 16, 8, 4, 9, 1), (1, 16, 8, 4, 137, 1), (2, 16, 8, 4, 0, 1), (2, 16, 8, 4, 128, 1), (2, 16, 8, 4, 160, 1), (4, 16, 8, 8, 297, 1), (4, 16, 8, 8, 425, 1), (4, 16, 8, 8, 41, 1)]
extz = build('ar_rrz', '#define RRZ_LIST ' + ' '.join(f'RRZW({a}, {b}, {c}, {d}, {e}, {f})' for a, b, c, d, e, f in RRZ) + '\n' + open(HERE + '/rrz.cu').read(),
             'void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);', ['rrz_run'])
empty = torch.empty(0, dtype=BF, device='cuda')
bad = 0


def check_w(fn, m, W, hi, lo):
    """check() against the given weight set: FP64 rel L2 < 2e-5 + reference checks + bitwise one-hot rows."""
    w = W['router']
    data = make_inputs(m, 7)
    out = torch.full((m, 256), float('nan'), device='cuda')
    fn(data['x'], out); torch.cuda.synchronize()
    refo = data['x'].double() @ w.double().t()
    err = float((out.double() - refo).norm() / refo.norm())
    ok, msg = ref.check_implementation(data, out, W)
    if not ok or not err < 2e-5:
        return False, f'err {err:.2e} {msg}'
    xo, cols, vals = onehot_inputs(m)
    out = torch.full((m, 256), float('nan'), device='cuda')
    fn(xo, out); torch.cuda.synchronize()
    exp = vals[:, None] * (hi.float() + lo.float())[:, cols].t()
    if not torch.equal(out, exp):
        return False, 'one-hot rows not exact'
    return True, f'err {err:.1e}'


for seed in (None, 1, 2):
    W, w, hi, lo = weights(seed)
    pk = {NC: torch.stack([hi.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64) for NC in (16, 32)}
    zu = {}
    cands = []
    rhi, rlo, nres = z13_split(w)
    print(f'weights seed {seed}: {nres} zero lo', flush=True)
    for c in RRZ:
        MT, CS, WK, P, O, WR = c
        zc = bool(O & 192)
        if (CS, WK, zc) not in zu:
            zu[(CS, WK, zc)] = pack_z13(hi, lo, CS, WK, 1, True) if zc else pack_z13(rhi, rlo, CS, WK, 1, False)
        u, bh, bl = zu[(CS, WK, zc)]
        ms = {1: [1, 3, 5, 8], 2: [9, 12, 16], 4: [17, 25, 32]}[MT]
        cands.append((f'rrz{c}', ms, lambda x, out, c=c, u=u, bh=bh, bl=bl: extz.rrz_run(u, x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), bh, bl, c[5])))
    for (MT, NC, STG) in RTWS:
        KSPL = 4 if MT == 64 else 8
        sb = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
        ms = [33, 100, 128] if MT == 128 else [129, 200, 256]
        cands.append((f'rtws{(MT, NC, KSPL, STG)}', ms, lambda x, out, a=(MT, NC, KSPL, STG), sb=sb: ext.rtws_run(pk[a[1]], empty, x, out, sb[0], sb[1], *a)))
    for nm, ms, fn in cands:
        res = []
        for m in ms:
            ok, msg = check_w(fn, m, W, hi, lo)
            for dist in ('outliers', 'normal'):
                data = ref.generate_input(m, 'router', seed=21, dist=dist)
                out = torch.full((m, 256), float('nan'), device='cuda')
                fn(data['x'], out)
                torch.cuda.synchronize()
                ok2, msg2 = ref.check_implementation(data, out, W)
                ok = ok and ok2
                if not ok2:
                    msg = msg2
            # repeated calls (graph-style reuse of tick / ready, fresh inputs) must stay correct
            for rep in range(3):
                data = ref.generate_input(m, 'router', seed=100 + rep)
                out = torch.full((m, 256), float('nan'), device='cuda')
                fn(data['x'], out)
                torch.cuda.synchronize()
                ok3, msg3 = ref.check_implementation(data, out, W)
                ok = ok and ok3
            res.append(f'm={m}:{"ok" if ok else "FAIL " + msg[:100]}')
            bad += 0 if ok else 1
        print(f'weights seed {seed} {nm}: ' + ' '.join(res), flush=True)
print('ALL OK' if bad == 0 else f'{bad} FAILURES', flush=True)
