# agent_router4: ingress methods (TMA bulk chunk size / issuers / multicast, cp.async, LDG) warm and cold.
from common4 import *
import common4

CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
ext = build('ar4_mb', open(HERE + '/mb.cu').read(), CPP, ['ing_run', 'cpa_run', 'ldg_run', 'red_run'])
src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')
G = 128
KB = int(os.environ.get('KB', '128'))
SHS = [int(v) for v in os.environ.get('SHS', '1,4,8').split(',')]


def tlsum(fn, cold):
    v = timeline(fn, tl, G, 4, reps=7, cold=cold)
    done = v[:, 2]
    return f'done med {float(done.median()):.2f} max {float(done.max()):.2f}'


for cold in (False, True):
    named = []
    for sh in SHS:
        for ch in (4096, 16384, 65536):
            if KB * 1024 % ch:
                continue
            for ni in ((1, 4) if ch < 65536 else (1,)):
                nch = KB * 1024 // ch
                named.append((f'tma {KB}KB ch{ch // 1024}K NI{ni} SH{sh}', lambda ch=ch, sh=sh, nch=nch, ni=ni: ext.ing_run(src, G, KB * 1024, nch, ch, sh, 0, tl, sink, ni)))
        if sh % 2 == 0:
            named.append((f'tma {KB}KB ch16K NI1 SH{sh} MC', lambda sh=sh: ext.ing_run(src, G, KB * 1024, KB // 16, 16384, sh, 1, tl, sink, 1)))
        named.append((f'cp.async {KB}KB SH{sh}', lambda sh=sh: ext.cpa_run(src, G, KB * 1024, KB * 1024, sh, tl, sink, 256)))
        if KB in (64, 128, 256):
            nl = KB * 1024 // (256 * 16)
            named.append((f'ldg {KB}KB SH{sh}', lambda sh=sh, nl=nl: ext.ldg_run(src, G, KB * 1024, nl, sh, tl, sink)))
    rows, tf = time_fns(named, reps=15, rounds=3, cold=cold)
    rows = [(nm, t, a, b) for (nm, t, a, b) in rows]
    print(f'== {"cold" if cold else "warm"} L2, 128 CTAs, {KB} KB per CTA (trivial {tf:.2f})', flush=True)
    for (nm, t, a, b), (_, fn) in zip(rows, named):
        print(f'   {t:6.2f} [{a:5.2f}..{b:5.2f}]  {nm:32s} TL {tlsum(fn, cold)}', flush=True)
