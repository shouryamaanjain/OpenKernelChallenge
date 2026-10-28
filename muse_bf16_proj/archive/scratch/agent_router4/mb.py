# agent_router4 micro-benchmarks (see mb.cu). usage (container): python scratch/agent_router4/mb.py [ing|ldg|red ...]
from common4 import *
import common4

CPP = """
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
ext = build('ar4_mb', open(HERE + '/mb.cu').read(), CPP, ['ing_run', 'ldg_run', 'red_run'])
what = sys.argv[1:] or ['ing', 'ldg', 'red']
src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
tl = torch.zeros(4 * 1024, dtype=torch.int64, device='cuda')


def tlsum(fn, G, cold):
    v = timeline(fn, tl, G, 4, reps=7, cold=cold)
    st, iss, done = v[:, 0], v[:, 1], v[:, 2]
    return f'start med {float(st.median()):.2f} max {float(st.max()):.2f} | done min {float(done.min()):.2f} med {float(done.median()):.2f} max {float(done.max()):.2f}'


if 'ing' in what:
    for cold in (False, True):
        named = []
        G = 128
        for kb in (128, 192, 224):
            for ch in (16384,):
                for sh, mc in ((1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (8, 0)):
                    nch = kb * 1024 // ch
                    if (G // sh) * kb * 1024 > (90 << 20):
                        continue
                    nm = f'ing {kb}KB ch{ch // 1024}K SH{sh} MC{mc}'
                    named.append((nm, lambda kb=kb, ch=ch, sh=sh, mc=mc, nch=nch: ext.ing_run(src, G, kb * 1024, nch, ch, sh, mc, tl, sink)))
        rows, tf = time_fns(named, reps=21, rounds=3, cold=cold)
        report(f'ingress, 128 CTAs, all copies at t=0, {"cold" if cold else "warm"} L2', rows, tf)
        for nm, fn in named:
            if 'ch16K' in nm and ('192KB' in nm):
                print(f'   TL {nm}: {tlsum(fn, G, cold)}', flush=True)

if 'ldg' in what:
    for cold in (False, True):
        named = []
        G = 128
        for nl in (16, 32, 64):
            for sh in (1, 2, 4):
                kb = 256 * nl * 16 // 1024
                named.append((f'ldg NL{nl} ({kb} KB/CTA) SH{sh}', lambda nl=nl, sh=sh, kb=kb: ext.ldg_run(src, G, kb * 1024, nl, sh, tl, sink)))
        rows, tf = time_fns(named, reps=21, rounds=3, cold=cold)
        report(f'LDG.128 into registers, 128 CTAs x 256 threads, {"cold" if cold else "warm"} L2', rows, tf)
        for nm, fn in named:
            if 'NL32' in nm:
                print(f'   TL {nm}: {tlsum(fn, G, cold)}', flush=True)

if 'red' in what:
    out = torch.zeros(4 << 20, dtype=torch.float32, device='cuda')
    named = []
    G = 128
    for P in (2048, 4096, 8192):
        for S in (8, 16, 32):
            for mode in (0, 1, 3):
                if mode == 3 and S != 16:
                    continue
                named.append((f'red P{P} ({P * 4 // 1024} KB/CTA, total {G * P * 4 // 1024} KB) S{S} {["v4", "v2", "v1", "st.v4"][mode]}',
                              lambda P=P, S=S, mode=mode: ext.red_run(out, G, P, S, mode, 0, tl)))
    rows, tf = time_fns(named, reps=21, rounds=3, cold=True)
    report('red.add tails, 128 CTAs x 256 threads', rows, tf)
    for nm, fn in named[:0]:
        pass
