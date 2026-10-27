# signs-first / ordered variants vs the integrated picks (correctness + H100 timing)
from common2 import *
F32 = [(32, 1)]
Z1 = [(16, 1), (16, 3), (16, 2), (8, 2)]
ZC = [(1, 16, 8, 4, 4224, 1, 3), (1, 16, 8, 4, 128, 1, 3), (1, 16, 8, 4, 16512, 1, 3), (1, 16, 8, 4, 20608, 1, 3),
      (1, 8, 16, 4, 16512, 1, 2), (1, 16, 8, 4, 33408, 1, 3), (1, 16, 8, 4, 34432, 1, 3),
      (2, 16, 8, 4, 136, 1, 3), (2, 16, 8, 4, 16520, 1, 3), (2, 16, 8, 4, 16512, 1, 3),
      (4, 16, 8, 8, 2432, 1, 3), (4, 16, 8, 8, 16768, 1, 3)]
ext = build('ar2_v2', cuda_source(F32, Z1, ZC, [(1, 16, 8, 1, 0)], [(2, 16, 8, 4, 128, 1)]))
with gpu_lock():
    W, w, hi, lo = weights()
    pk = {}
    def P(key, fn):
        if key not in pk: pk[key] = fn()
        return pk[key]
    for m in [int(a) for a in sys.argv[1:]] or [1, 8, 16, 32]:
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        lst = []
        if m == 1:
            lst.append(('f32(32,1)', lambda x, out: ext.rq_f32_run(P('f32', lambda: pack_f32(w, 32, 1)), x, out, 32, 1), True))
            for nw, hz in Z1:
                def z1f(x, out, nw=nw, hz=hz):
                    blk, bh, bl = P(('z1', nw, hz & 1), lambda: pack_z1(hi, lo, nw, bool(hz & 1)))
                    ext.rq_z1_run(blk, x, out, nw, hz, bh, bl)
                lst.append((f'z1({nw},{hz})', z1f, False))
        for c in ZC:
            if c[0] == mt:
                def zcf(x, out, c=c):
                    u, bh, bl = P(('z13', c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                    ext.rq_zc_run(u, x, out, *c, bh, bl)
                lst.append((f'zc{c}' + (' ABL' if c[4] & 1536 else ''), zcf, False))
        named, keep = [], []
        for nm, fn, f32 in lst:
            try:
                ok, msg = (True, 'ablation') if nm.endswith('ABL') else check(fn, m, fp32=f32)
            except Exception as e:
                ok, msg = False, str(e)[:300]
            print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
            if ok:
                x = ref.generate_input(m, 'router', seed=3)['x']; out = torch.empty((m, 256), device='cuda'); keep += [x, out]
                named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
        rows, tf = time_fns(named)
        report(m, rows, tf)
