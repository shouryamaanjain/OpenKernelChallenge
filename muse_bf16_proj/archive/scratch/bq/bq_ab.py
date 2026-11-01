# BQ A/B (H100): exactness (random x vs FP64, and bitwise vs the 144-CTA SWE base) and cold / warm graph timings of
# the SWE qkv candidates: 144 CTAs OB 2 (base), 144 CTAs OB 1 (control), 132 CTAs BQ.
# usage (container): python scratch/bq/bq_ab.py <probe_bq.py>
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
w = W["qkv_gate"]
flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda"); flushsum = torch.zeros(1, dtype=torch.int64, device="cuda")
def mkg(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(g, cold, reps=400):
    ts = []
    for i in range(reps):
        if cold: flushsum.copy_(flush.view(torch.int64).sum(dim=0, keepdim=True))
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts)
empty = mkg(lambda: None)
e_c, e_w = tm(empty, True), tm(empty, False)
B = 137447342197
B1 = B & ~4; BQB = 1 << 24
chs = {'base OB2': ('rd', 1, 1, 16, 1, B), 'OB1': ('rd', 1, 1, 16, 1, B1), 'BQ': ('rd', 1, 1, 16, 1, B1 | BQB),
       'BQ cp3': ('rd', 1, 1, 16, 1, ((B1 & ~(3 << 3)) | (3 << 3)) | BQB), 'BQ lean': ('rd', 1, 1, 16, 1, B1 | BQB | (1 << 53)),
       'BQ un2lean': ('rd', 1, 1, 16, 1, B1 | BQB | (1 << 52) | (1 << 53))}
import os
U2L = (1 << 52) | (1 << 53)
if os.environ.get('VEBQ'):
    chs = {'pick1': ('rd', 1, 1, 16, 1, 8389221 | U2L), 'BQ1 u2l': ('rd', 1, 1, 16, 1, (8389221 & ~4) | BQB | U2L), 'BQ1 lean': ('rd', 1, 1, 16, 1, (8389221 & ~4) | BQB | (1 << 53)),
           'pick8': ('rd', 1, 1, 16, 1, 8389349 | U2L), 'BQ8 u2l': ('rd', 1, 1, 16, 1, (8389349 & ~4) | BQB | U2L), 'BQ8 lean': ('rd', 1, 1, 16, 1, (8389349 & ~4) | BQB | (1 << 53)),
           'swe BQ u2l': ('rd', 1, 1, 16, 1, B1 | BQB | U2L)}
if os.environ.get('PICKS'):   # the H200 qkv m=1 / m=8 picks for reference
    chs['pick1'] = ('rd', 1, 1, 16, 1, 13510798890500709); chs['pick8'] = ('rd', 1, 1, 16, 1, 13511073768407781)
for m in (1, 8):
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    if m > 1: x[0].zero_(); x[0, 4321] = 2.0 ** 3   # a probe row (exact column of W)
    refo = (x.double() @ w.double().t())
    outs, res = {}, {}
    for nm, ch in chs.items():
        mb = 8 if m > 1 else 1
        if ch not in M.CANDS[('qkv_gate', mb)]:
            M.CANDS[('qkv_gate', mb)] = list(M.CANDS[('qkv_gate', mb)])
            if ('qkv_gate', ch) not in st["plans"]:
                print('missing', nm); continue
        out = torch.empty(m, 2304, device='cuda', dtype=torch.bfloat16)
        fn = lambda ch=ch, out=out: M._run(st, 'qkv_gate', ch, x, out)
        for _ in range(3): fn()
        torch.cuda.synchronize()
        err = float(((out.double() - refo).norm() / refo.norm()))
        outs[nm] = out.clone()
        g = mkg(fn)
        for _ in range(5): g.replay()
        torch.cuda.synchronize()
        same = torch.equal(out, outs[nm])   # after many graph replays (scratch / counter protocol stable)
        res[nm] = (tm(g, True) - e_c, tm(g, False) - e_w, err, same)
        del g
    ref_nm = 'base OB2' if 'base OB2' in outs else ('OB1' if 'OB1' in outs else list(outs)[0])
    eq = {nm: torch.equal(outs[nm], outs[ref_nm]) for nm in outs}
    print(f"m={m}: " + " | ".join(f"{nm} c {r[0]:.2f} w {r[1]:.2f}{"" if eq[nm] else " NE"}" for nm, r in res.items()), flush=True)
