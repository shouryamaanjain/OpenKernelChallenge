# agent_router4: why are rtz's copies slow? cp.async variants (zfill form, swizzled dst, mbarrier completion, row stride)
from common4 import *
CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void cpv_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
ext = build('ar4_mb', open(HERE + '/mb.cu').read(), CPP, ['ing_run', 'cpa_run', 'cpv_run', 'ldg_run', 'red_run'])
src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')
G = 128
for cold in (False, True):
    named = []
    kb = 128
    for sh in (8, 1):
        named.append((f'cpa linear {kb}KB SH{sh} 256thr', lambda sh=sh: ext.cpa_run(src, G, kb * 1024, kb * 1024, sh, tl, sink, 256)))
        for rs in (128, 1024, 16384):
            for mode in (0, 1, 2, 4, 7):
                region = kb * 1024 * (rs // 128)
                if (G // sh) * region > (90 << 20):
                    continue
                named.append((f'cpv RS{rs:5d} SH{sh} mode{mode} 256thr', lambda sh=sh, rs=rs, mode=mode, region=region: ext.cpv_run(src, G, region, kb * 1024, rs, sh, mode, tl, sink, 256)))
    print(f'== {"cold" if cold else "warm"} 128 KB per CTA (done med / max us)', flush=True)
    for nm, fn in named:
        v = timeline(fn, tl, G, 4, reps=5, cold=cold)
        print(f'   {nm:36s} done {float(v[:, 2].median()):.2f} / {float(v[:, 2].max()):.2f}', flush=True)
