# agent_router4: are the TMA and the cp.async ingress paths additive? (x-like region A by TMA [multicast], W-like B by cp.async)
from common4 import *
CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void mix_run(torch::Tensor srcA, torch::Tensor srcB, int64_t G, int64_t TA, int64_t SHA, int64_t MC, int64_t CB, int64_t SHB, torch::Tensor tl, torch::Tensor sink);
"""
src = open(HERE + '/mb.cu').read()
ext = build('ar4_mb', src, CPP, ['ing_run', 'cpa_run', 'mix_run'])
A = torch.randint(0, 255, (48 << 20,), dtype=torch.uint8, device='cuda')
B = torch.randint(0, 255, (48 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')
G = 128
KA, KB = 128 * 1024, 64 * 1024
cases = [
    ('A only TMA SH8', KA, 8, 0, 0, 1), ('A only TMA SH8 MC', KA, 8, 1, 0, 1),
    ('B only cp.async SH1 64K', 0, 8, 0, KB, 1), ('B only cp.async SH1 128K', 0, 8, 0, 2 * KB, 1),
    ('A cp.async SH8 (as B)', 0, 8, 0, KA, 8),
    ('A TMA SH8 + B cp.async SH1 64K', KA, 8, 0, KB, 1), ('A TMA SH8 MC + B cp.async SH1 64K', KA, 8, 1, KB, 1),
    ('A TMA SH4 MC + B cp.async SH2 64K', KA, 4, 1, KB, 2), ('A TMA SH4 + B cp.async SH2 64K', KA, 4, 0, KB, 2),
    ('B only cp.async SH8 192K', 0, 8, 0, 3 * KB, 8),
]
for cold in (False, True, False, True):
    print(f'== {"cold" if cold else "warm"} (done med / max us)', flush=True)
    for nm, ta, sha, mc, cb, shb in cases:
        fn = lambda ta=ta, sha=sha, mc=mc, cb=cb, shb=shb: ext.mix_run(A, B, G, ta, sha, mc, cb, shb, tl, sink)
        v = timeline(fn, tl, G, 4, reps=5, cold=cold)
        print(f'   {nm:46s} done {float(v[:, 2].median()):.2f} / {float(v[:, 2].max()):.2f}', flush=True)
