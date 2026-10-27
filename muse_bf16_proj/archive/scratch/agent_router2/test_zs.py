# zs (swapped operands, 8-row strips, cluster 4/8) correctness + H100 timing vs rrt and zck
from common2 import *
ZS = [(1, 1, 4, 16, 4, 0, 2), (1, 1, 4, 32, 4, 0, 1), (1, 1, 8, 16, 4, 0, 2), (1, 1, 8, 8, 4, 0, 3), (1, 1, 4, 16, 4, 8, 2),
      (1, 1, 4, 16, 1, 0, 2), (1, 2, 4, 16, 4, 0, 2), (1, 2, 8, 8, 4, 0, 3), (2, 4, 8, 16, 8, 0, 2), (2, 4, 4, 16, 4, 0, 2)]
ZC = [(1, 16, 8, 4, 128, 1, 3), (2, 16, 8, 4, 128, 1, 3), (4, 16, 8, 8, 128, 1, 3)]
RRT = [(1, 16, 8, 1, 0), (2, 16, 8, 4, 9), (4, 16, 4, 4, 0)]
ext = build('ar2_zs', cuda_source([(16, 1)], [(16, 0)], ZC, RRT, [(2, 16, 8, 4, 128, 1)], ZS))
ms = [int(a) for a in sys.argv[1:]] or [8, 16, 32]
with gpu_lock():
    W, w, hi, lo = weights()
    for c in ZS:
        print(f'[info] zs{c}: regs/spill/maxclusters/ctas-per-SM {list(ext.rq_info(3, *c))} (needs {32} clusters x {c[2]})', flush=True)
    pk = {}
    def P(key, fn):
        if key not in pk: pk[key] = fn()
        return pk[key]
    for m in ms:
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        mh = (m + 7) // 8
        lst = []
        for c in RRT:
            if c[0] == mt:
                lst.append((f'rrt{c[1:]}', lambda x, out, c=c: ext.rrt_run(P(('rrt', c[1], c[2]), lambda: rrt_units(hi, lo, c[1], c[2])), x, out, c[0], c[1], c[2], c[3] | (c[4] << 8))))
        for c in ZC:
            if c[0] == mt:
                def zcf(x, out, c=c):
                    u, bh, bl = P(('z13', c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                    ext.rq_zc_run(u, x, out, *c, bh, bl)
                lst.append((f'zc{c}', zcf))
        for c in ZS:
            if c[1] == mh and c[0] == (1 if m <= 16 else 2):
                def zsf(x, out, c=c):
                    u, bh, bl = P(('zs', c[2], c[3]), lambda: pack_zs(hi, lo, c[2], c[3]))
                    ext.rq_zs_run(u, x, out, *c, bh, bl)
                lst.append((f'zs{c}', zsf))
        named, keep = [], []
        for nm, fn in lst:
            try:
                ok, msg = check(fn, m)
            except Exception as e:
                ok, msg = False, str(e)[:300]
            print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
            if ok:
                x = ref.generate_input(m, 'router', seed=3)['x']; out = torch.empty((m, 256), device='cuda'); keep += [x, out]
                named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
        rows, tf = time_fns(named)
        report(m, rows, tf)
