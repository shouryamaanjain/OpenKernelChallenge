# agent_router4: per-warp / per-SM in-flight limits of cp.async and LDG (threads per CTA x bytes per CTA), cold + warm.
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
for cold in (False, True):
    for sh in (8,):
        named = []
        for kb in (32, 64, 128, 192):
            for nth in (32, 64, 96, 128, 256, 512):
                named.append((f'cp.async {kb}KB SH{sh} {nth:3d} thr', lambda kb=kb, nth=nth: ext.cpa_run(src, G, kb * 1024, kb * 1024, sh, tl, sink, nth)))
        print(f'== {"cold" if cold else "warm"} SH{sh}: cp.async, all at t=0 (done med/max us)', flush=True)
        for nm, fn in named:
            v = timeline(fn, tl, G, 4, reps=5, cold=cold)
            print(f'   {nm:30s} done {float(v[:, 2].median()):.2f} / {float(v[:, 2].max()):.2f}', flush=True)
