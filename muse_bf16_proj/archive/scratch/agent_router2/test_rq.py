# agent_router2: correctness + local (H100) judge-style timing of the rq kernels next to the current router picks.
# usage: python test_rq.py [m ...]      env: TRIALS=n (timing repeats), ZC="mt,s,wk,p,opt,wr,minb;..." (override zc list)
from common2 import *

F32 = [(16, 1), (32, 1), (8, 1), (16, 2)]
Z1 = [(16, 0), (8, 0), (16, 1)]
ZC = [  # (MT, S, WK, P, OPT, WR, MINB)
    (1, 16, 8, 4, 128, 1, 1), (1, 16, 8, 4, 128, 1, 3), (1, 16, 4, 4, 128, 1, 4), (1, 8, 16, 4, 128, 1, 2),
    (1, 16, 8, 16, 128, 1, 3), (1, 16, 8, 4, 136, 1, 3), (1, 16, 8, 4, 128 | 4096, 1, 3), (1, 16, 8, 4, 128 | 2048, 1, 3),
    (2, 16, 8, 4, 128, 1, 1), (2, 16, 8, 4, 128, 1, 3), (2, 16, 4, 4, 128, 1, 4), (2, 8, 16, 4, 128, 1, 2), (2, 16, 8, 8, 128, 1, 3),
    (4, 16, 8, 8, 128, 1, 2), (4, 16, 8, 8, 128, 1, 3), (4, 16, 4, 8, 128, 1, 4), (4, 16, 4, 4, 128, 1, 4), (4, 16, 8, 8, 128 | 256, 1, 3),
]
if os.environ.get('ZC'):
    ZC = [tuple(int(v) for v in c.split(',')) for c in os.environ['ZC'].split(';')]
RRT = [(1, 16, 8, 1, 0), (1, 16, 8, 4, 9), (2, 16, 8, 4, 9), (2, 16, 8, 4, 11), (4, 16, 4, 4, 0)]
RRZ = [(1, 16, 8, 4, 128, 1), (2, 16, 8, 4, 128, 1), (2, 16, 8, 4, 160, 1), (4, 16, 8, 8, 425, 1)]

ext = build('ar2_rq', cuda_source(F32, Z1, ZC, RRT, RRZ))
ms = [int(a) for a in sys.argv[1:]] or [1, 8, 16, 32]
T = int(os.environ.get('TRIALS', '1'))
with gpu_lock():
    W, w, hi, lo = weights()
    for c in F32:
        print(f'[info] f32{c}: regs/spill/ctas-per-SM {list(ext.rq_info(0, c[0], c[1], 0, 0, 0, 0, 0))}', flush=True)
    for c in Z1:
        print(f'[info] z1{c}: regs/spill/ctas-per-SM {list(ext.rq_info(1, c[0], c[1], 0, 0, 0, 0, 0))}', flush=True)
    for c in ZC:
        print(f'[info] zc{c}: regs/spill/maxclusters/ctas-per-SM {list(ext.rq_info(2, *c))} (needs {16 // c[5]} clusters)', flush=True)
    pk = {}

    def P(key, fn):
        if key not in pk:
            pk[key] = fn()
        return pk[key]
    for m in ms:
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        lst = []   # (name, fn(x, out), fp32)
        if m == 1:
            lst.append(('rt14', lambda x, out: ext.rt14_run(w, x, out), True))
            for nw, rpc in F32:
                lst.append((f'f32({nw},{rpc})', lambda x, out, nw=nw, rpc=rpc: ext.rq_f32_run(P(('f32', nw, rpc), lambda: pack_f32(w, nw, rpc)), x, out, nw, rpc), True))
            for nw, hz in Z1:
                def z1f(x, out, nw=nw, hz=hz):
                    blk, bh, bl = P(('z1', nw, hz), lambda: pack_z1(hi, lo, nw, bool(hz)))
                    ext.rq_z1_run(blk, x, out, nw, hz, bh, bl)
                lst.append((f'z1({nw},{hz})', z1f, False))
        for c in RRT:
            if c[0] == mt:
                lst.append((f'rrt{c[1:]}', lambda x, out, c=c: ext.rrt_run(P(('rrt', c[1], c[2]), lambda: rrt_units(hi, lo, c[1], c[2])), x, out, c[0], c[1], c[2], c[3] | (c[4] << 8)), False))
        for c in RRZ:
            if c[0] == mt:
                def rrzf(x, out, c=c):
                    u, bh, bl = P(('z13', c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                    ext.rrz_run(u, x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), bh, bl, c[5])
                lst.append((f'rrz{c}', rrzf, False))
        if m > 16:
            for stg in (4, 8):
                lst.append((f'rtc2(32,16,{stg},64)', lambda x, out, stg=stg: ext.rtc2_run(P('rtc2', lambda: rtc2_pack(hi, lo)), x, out, 32, 16, stg, 64), False))
        for c in ZC:
            if c[0] == mt:
                def zcf(x, out, c=c):
                    u, bh, bl = P(('z13', c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                    ext.rq_zc_run(u, x, out, *c, bh, bl)
                lst.append((f'zc{c}', zcf, False))
        named, keep = [], []
        for nm, fn, f32 in lst:
            probe = ('512' in nm.split(',')[4] if nm.startswith('zc') and len(nm.split(',')) > 4 else False)
            try:
                ok, msg = check(fn, m, fp32=f32)
            except Exception as e:
                ok, msg = False, str(e)[:300]
            print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
            if not ok:
                continue
            x = ref.generate_input(m, 'router', seed=3)['x']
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
            print(f'== m={m}: median over {T} trials, median of (t - {base})', flush=True)
            for nm, _ in sorted(named, key=lambda r: statistics.median(tr[r[0]] for tr in trials)):
                print(f'   {statistics.median(tr[nm] for tr in trials):6.2f}  {statistics.median(tr[nm] - tr[base] for tr in trials):+6.2f}  {nm}', flush=True)
