# agent_router4: the rtz x pattern (128 rows x 128 B per stage at a 16 KB row stride) vs contiguous, warm / cold
from common4 import *
CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void cpv_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void xpat_run(torch::Tensor src, int64_t G, int64_t region, int64_t NST, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
ext = build('ar4_mb', open(HERE + '/mb.cu').read(), CPP, ['ing_run', 'cpa_run', 'cpv_run', 'xpat_run', 'ldg_run', 'red_run'])
src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')
G = 128
for cold in (False, True):
    named = []
    for sh in (8, 4):
        nst = 8
        # x-like: 16 KB row stride, CTA groups own 1 KB column ranges (16 K ranges x 8 stages x 128 B)
        named.append((f'x-pattern RS16K SH{sh} 256thr', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 0, tl, sink, 256)))
        named.append((f'x-pattern RS16K SH{sh} 256thr rowmajor', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 1, tl, sink, 256)))
        named.append((f'x-pattern RS16K SH{sh} 512thr', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 0, tl, sink, 512)))
        named.append((f'x-pattern RS16K SH{sh} 256thr mbar/stage', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 2, tl, sink, 256)))
        named.append((f'x-pattern RS16K SH{sh} 128thr mbar/stage', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 2, tl, sink, 128)))
        named.append((f'x-pattern RS16K SH{sh} 256thr waitgrp+arrive', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 3, tl, sink, 256)))
        named.append((f'x-pattern RS16K SH{sh} 128thr waitgrp+arrive', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 3, tl, sink, 128)))
        named.append((f'x-pattern RS16K SH{sh} 128thr', lambda sh=sh: ext.xpat_run(src, G, 1024, nst, 16384, sh, 0, tl, sink, 128)))
        # same bytes, rows contiguous (row stride 1 KB, region 128 KB per group)
        named.append((f'contig RS1K SH{sh} 256thr', lambda sh=sh: ext.xpat_run(src, G, 131072, nst, 1024, sh, 0, tl, sink, 256)))
        named.append((f'cpa linear SH{sh} 256thr', lambda sh=sh: ext.cpa_run(src, G, 131072, 131072, sh, tl, sink, 256)))
    print(f'== {"cold" if cold else "warm"} 128 KB per CTA, 128 CTAs (done med / max us)', flush=True)
    for nm, fn in named:
        v = timeline(fn, tl, G, 4, reps=5, cold=cold)
        print(f'   {nm:40s} done {float(v[:, 2].median()):.2f} / {float(v[:, 2].max()):.2f}', flush=True)
