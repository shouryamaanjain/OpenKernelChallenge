# agent_router4: LDG.128-into-registers ingress vs threads per CTA (in-flight limits per warp / per SM), cold L2.
from common4 import *
CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
ext = build('ar4_mb', open(HERE + '/mb.cu').read(), CPP, ['ing_run', 'cpa_run', 'ldg_run', 'red_run'])
src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')
G = 128
for cold in (True, False):
    named = []
    for kb in (64, 128):
        for sh in (1, 2, 8):
            for nth in (128, 256, 512):
                nl = kb * 1024 // (nth * 16)
                if nl not in (4, 8, 16, 32, 64):
                    continue
                named.append((f'ldg {kb}KB SH{sh} {nth} thr x {nl}', lambda nl=nl, sh=sh, kb=kb, nth=nth: ext.ldg_run(src, G, kb * 1024, nl, sh, tl, sink, nth)))
            named.append((f'cp.async {kb}KB SH{sh} 256 thr', lambda sh=sh, kb=kb: ext.cpa_run(src, G, kb * 1024, kb * 1024, sh, tl, sink, 256)))
    rows, tf = time_fns(named, reps=15, rounds=3, cold=cold)
    print(f'== {"cold" if cold else "warm"} (trivial {tf:.2f})', flush=True)
    for (nm, t, a, b), (_, fn) in zip(rows, named):
        v = timeline(fn, tl, G, 4, reps=5, cold=cold)
        print(f'   {t:6.2f} [{a:5.2f}..{b:5.2f}]  {nm:34s} done med {float(v[:, 2].median()):.2f} max {float(v[:, 2].max()):.2f}', flush=True)
