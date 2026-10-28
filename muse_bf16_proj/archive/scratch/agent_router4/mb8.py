# agent_router4: does a cluster-attribute launch (even of size 1) slow the ingress? TMA bulk vs cp.async, plain vs cluster launch
from common4 import *
CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void mix_run(torch::Tensor srcA, torch::Tensor srcB, int64_t G, int64_t TA, int64_t SHA, int64_t MC, int64_t CB, int64_t SHB, torch::Tensor tl, torch::Tensor sink);
"""
ext = build('ar4_mb', open(HERE + '/mb.cu').read(), CPP, ['ing_run', 'cpa_run', 'mix_run'])
src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')
G = 128
K = 128 * 1024
cases = []
for sh in (8, 4, 1):
    cases += [(f'cp.async SH{sh} plain', lambda sh=sh: ext.cpa_run(src, G, K, K, sh, tl, sink, 256)),
              (f'cp.async SH{sh} cluster-attr 1', lambda sh=sh: ext.cpa_run(src, G, K, K, sh, tl, sink, 256 + 1024)),
              (f'cp.async SH{sh} cluster 2', lambda sh=sh: ext.cpa_run(src, G, K, K, sh, tl, sink, 256 + 2048)),
              (f'TMA bulk SH{sh} plain', lambda sh=sh: ext.ing_run(src, G, K, 8, 16384, sh, -1, tl, sink, 1)),
              (f'TMA bulk SH{sh} cluster-attr 1', lambda sh=sh: ext.ing_run(src, G, K, 8, 16384, sh, 0, tl, sink, 1))]
for cold in (False, True):
    print(f'== {"cold" if cold else "warm"} 128 KB per CTA (done med / max us)', flush=True)
    for nm, fn in cases:
        v = timeline(fn, tl, G, 4, reps=7, cold=cold)
        print(f'   {nm:34s} done {float(v[:, 2].median()):.2f} / {float(v[:, 2].max()):.2f}', flush=True)
