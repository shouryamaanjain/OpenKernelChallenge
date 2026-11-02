# Is the small-m rd loop-end spread (max - median over CTAs ~0.7-0.85 us on H200 and H100) systematic per CTA / SM, or
# random per run? Runs each pick REPS times after an L2 flush (RD_TL build: probe_v143mxstl.py) and reports, per pick,
# the mean within-run spread, the rank correlation of per-CTA loop ends between runs, the spread of per-CTA and per-SM
# means vs the within-CTA std, whether blockIdx -> SM is stable, and the slowest CTAs / SMs.
#   python scratch/runs31/spread_sm.py scratch/runs31/probe_v143mxstl.py
import importlib.util, sys, torch, collections
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
REPS = 24
PICKS = [("pooler", 8, ('rd', 1, 1, 16, 1, 4503883103602917)), ("pooler", 1, ('rd', 1, 1, 16, 1, 4503883103601381)),
         ("unpooler", 16, ('rd', 2, 2, 4, 1, 4503874513668145)), ("qkv_gate", 1, ('rd', 1, 1, 16, 1, 13510936346230897)),
         ("o", 16, ('rd', 2, 4, 4, 1, 9007199263133793))]
M.CANDS = {(l, m): [c] for l, m, c in PICKS}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
ext = M._get_ext()
fl = torch.ones(64 << 20, device='cuda')
def rank(v):
    r = torch.empty_like(v); r[v.argsort()] = torch.arange(len(v), dtype=v.dtype); return r
for layer, m, ch in PICKS:
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    ends, ends2, sms = [], [], []
    for rep in range(REPS + 2):
        before = ext.rd_tl_get(16384).view(16384, 8).clone()
        fl.sum(); torch.cuda.synchronize()
        M._run(st, layer, ch, x, out); torch.cuda.synchronize()
        g = ext.rd_tl_get(16384).view(16384, 8).double()
        if rep < 2: continue
        sel = (g[:, 0] != before[:, 0].double()) & (g[:, 0] > 0)
        idx = sel.nonzero().flatten()
        gg = g[idx]
        t0 = gg[:, 0].min()
        ends.append((gg[:, 2] - t0) / 1e3)          # loop end, us from the first CTA start
        ends2.append((gg[:, 4] - t0) / 1e3)         # CTA end
        sms.append(gg[:, 5].long())
    E = torch.stack(ends); E4 = torch.stack(ends2); S = torch.stack(sms)
    G = E.shape[1]
    within = (E.max(1).values - E.median(1).values).mean().item()
    cors = []
    for a in range(REPS):
        for b in range(a + 1, REPS):
            ra, rb = rank(E[a]), rank(E[b]); ra = ra - ra.mean(); rb = rb - rb.mean()
            cors.append(float((ra * rb).sum() / (ra.norm() * rb.norm())))
    cmean = sum(cors) / len(cors)
    cta_mean = E.mean(0); cta_std = E.std(0)
    stable = bool((S == S[0]).all())
    persm = collections.defaultdict(list)
    for r in range(REPS):
        for c in range(G): persm[int(S[r, c])].append(float(E[r, c]))
    smm = {k: sum(v) / len(v) for k, v in persm.items()}
    smv = torch.tensor(list(smm.values()))
    print(f"== {layer} m={m} {ch}: CTAs {G}, SMs {len(smm)}, blockIdx->SM stable {stable}")
    print(f"   loop end: run median {E.median(1).values.mean():.2f}, within-run max-med {within:.2f} us; CTA end max-med {(E4.max(1).values - E4.median(1).values).mean():.2f}")
    print(f"   rank corr between runs {cmean:+.2f}; per-CTA mean spread (max-med) {cta_mean.max() - cta_mean.median():.2f}, p90-med {cta_mean.quantile(0.9) - cta_mean.median():.2f}; "
          f"median within-CTA std {cta_std.median():.2f}; per-SM mean max-med {smv.max() - smv.median():.2f}")
    slow = cta_mean.argsort(descending=True)[:8]
    print("   slowest CTAs (slot: mean +- std, SM):", ", ".join(f"{int(i)}: {cta_mean[i]:.2f}+-{cta_std[i]:.2f} sm{int(S[0, i])}" for i in slow))
    # does the last CTA of a run tend to be one of a few?
    last = collections.Counter(int(E[r].argmax()) for r in range(REPS))
    print("   argmax CTA per run (slot: count):", dict(last.most_common(6)))
