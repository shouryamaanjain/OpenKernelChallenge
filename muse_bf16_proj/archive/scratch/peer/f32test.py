# FP32-output rd / mq check at N = 4608 (pooler 4096 rows + 512 extra rows, K = 8192): for every pooler m=16 / m=32
# candidate, FP32 out rounded to BF16 must equal the BF16-out kernel bit for bit, and BF16 out must equal the float64
# reference rounded to BF16; then cold graph-replay times (BF16 out vs FP32 out, minus a trivial graph).
#   (container, under the GPU lock) python scratch/peer/f32test.py scratch/peer/sub_v142_f32o.py
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
F32 = 1 << 20
W = ref.generate_weights(ref.WEIGHTS_SEED)
pw = W['pooler']
extra = (pw[:512].flip(0).float() * 2).to(torch.bfloat16)   # 512 more rows, one binade up
w = torch.cat([pw, extra]).contiguous()
N, K = w.shape
M.LAYER_NAMES = ['pooler']
M.CANDS = {k: v for k, v in M.CANDS.items() if k[0] == 'pooler' and k[1] in (16, 32)}
W2 = dict(W); W2['pooler'] = w
st = M.prepare(W2)
ext = M._get_ext()
dev = 'cuda'
bad = 0


def run(ch, x, out):
    if ch[0] == 'rd' or out.dtype == torch.bfloat16:
        M._run(st, 'pooler', ch, x, out)
    else:
        wst_, el_, en_ = st['plans'][('pooler', ch)]
        ext.mq_run(wst_, x, out, st['pooler_KB'], st['pooler_base'], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7] | F32,
                   ch[8] if len(ch) > 8 else 1, st['nodbg'], el_, en_)


z = torch.zeros(1, device=dev); gfix = M._graph(lambda: z.add_(1))
for m in (16, 32):
    g = torch.Generator(device=dev).manual_seed(11 + m)
    a = w.float().abs()
    cols = (torch.argsort(a.flatten())[:4 * m] % K).tolist()
    xs = [(torch.randn((m, K), generator=g, device=dev) * 0.5).to(torch.bfloat16)]
    xp = torch.zeros((m, K), device=dev)
    for i in range(m):   # escape-probing x (as candcheck)
        xp[i, cols[i]] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    xs.append(xp.to(torch.bfloat16))
    for ch in M.CANDS[('pooler', m)]:
        res = []
        for x in xs:
            r = x.double() @ w.double().t()
            ob = torch.empty((m, N), dtype=torch.bfloat16, device=dev); of = torch.full((m, N), float('nan'), device=dev)
            run(ch, x, ob); run(ch, x, of); torch.cuda.synchronize()
            same = bool((of.to(torch.bfloat16) == ob).all())
            exact = float((ob.double() - r.to(torch.bfloat16).double()).abs().max()) == 0.0
            rel = float((of.double() - r).abs().max() / r.abs().max())
            res.append((same, exact, rel))
            bad += (not same) + (not exact)
        x = xs[0]
        ob = torch.empty((m, N), dtype=torch.bfloat16, device=dev); of = torch.empty((m, N), device=dev)
        gb = M._graph(lambda: run(ch, x, ob)); gf = M._graph(lambda: run(ch, x, of))
        tb, tf, t0 = M._time([gb, gf, gfix], reps=201)
        print(f"m={m} {ch}: " + ' | '.join(f"f32==bf16 {s} bf16 exact {e} f32 rel {rl:.1e}" for s, e, rl in res)
              + f" || cold us: bf16 out {(tb - t0) * 1e3:.2f} f32 out {(tf - t0) * 1e3:.2f}", flush=True)
print("f32test: bad", bad)
