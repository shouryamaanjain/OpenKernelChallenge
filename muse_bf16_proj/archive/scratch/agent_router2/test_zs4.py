# zs4 (4-row strips, hi / lo as the 8 mma columns, cluster 2) correctness + H100 timing vs zck / zsk
from common2 import *
ZS4 = [(1, 1, 2, 16, 2, 0, 1), (1, 1, 2, 8, 2, 0, 1), (1, 1, 2, 16, 1, 0, 1), (1, 1, 2, 16, 2, 8, 1),
       (1, 1, 2, 16, 2, 8192, 1), (1, 1, 4, 8, 4, 0, 2),
       (1, 2, 2, 16, 2, 0, 1), (1, 2, 2, 16, 1, 0, 1), (1, 2, 2, 16, 2, 8, 1), (1, 2, 4, 8, 4, 0, 2),
       (1, 2, 2, 16, 2, 8192, 1)]
ZS = [(1, 1, 4, 16, 4, 0, 2), (1, 2, 4, 16, 4, 0, 2)]
ZC = [(1, 16, 8, 4, 4096, 1, 3), (1, 16, 8, 4, 4224, 1, 3), (2, 16, 8, 4, 136, 1, 3), (2, 16, 8, 4, 2176, 1, 3)]
ext = build('ar2_zs4', cuda_source([(16, 1)], [(16, 0)], ZC, [], [(2, 16, 8, 4, 128, 1)], ZS, zs4_list=ZS4))
ms = [int(a) for a in sys.argv[1:]] or [8, 16]
with gpu_lock():
    W, w, hi, lo = weights()
    for c in ZS4:
        print(f'[info] zs4{c}: regs/spill/maxclusters/ctas-per-SM {list(ext.rq_info(4, *c))} (needs 64 clusters x {c[2]})', flush=True)
    for c in ZS:
        print(f'[info] zs{c}: regs/spill/maxclusters/ctas-per-SM {list(ext.rq_info(3, *c))} (needs 32 clusters x {c[2]})', flush=True)
    pk = {}
    def P(key, fn):
        if key not in pk: pk[key] = fn()
        return pk[key]
    for m in ms:
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        mh = (m + 7) // 8
        lst = []
        for c in ZC:
            if c[0] == mt:
                def zcf(x, out, c=c):
                    u, bh, bl = P(('z13', c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                    ext.rq_zc_run(u, x, out, *c, bh, bl)
                lst.append((f'zc{c}', zcf))
        for c in ZS:
            if c[1] == mh:
                def zsf(x, out, c=c):
                    u, bh, bl = P(('zs', c[2], c[3]), lambda: pack_zs(hi, lo, c[2], c[3]))
                    ext.rq_zs_run(u, x, out, *c, bh, bl)
                lst.append((f'zs{c}', zsf))
        for c in ZS4:
            if c[1] == mh:
                def zs4f(x, out, c=c):
                    u, bh, bl = P(('zs4', c[2], c[3], bool(c[5] & 8192)), lambda: pack_zs4(hi, lo, c[2], c[3], bool(c[5] & 8192)))
                    ext.rq_zs4_run(u, x, out, *c, bh, bl)
                lst.append((f'zs4{c}', zs4f))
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
