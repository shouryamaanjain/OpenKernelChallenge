# coverage of the top-2^b n-tuples of a symbol distribution (product measure), for fixed-length LUT codes
import sys, math, itertools, heapq
import numpy as np
sys.path.insert(0, '/work/muse_bf16_proj')
import torch, reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED, device='cpu') if False else None
def dist(name, kind):
    w = ref.generate_weights(ref.WEIGHTS_SEED)[name]
    u = w.view(torch.int16).to(torch.int32) & 0xFFFF
    s = ((u >> 7) & 0xFF) if kind == 'exp' else ((u >> 8) & 0x7F) if kind == 'pair' else (u >> 8)
    c = torch.bincount(s.flatten(), minlength=256).double().cpu().numpy()
    p = c[c > 0] / c.sum(); p = np.sort(p)[::-1]
    return p
def topk_tuples(p, n, K):
    # best-first enumeration of the K most probable n-tuples (with multiplicity), sum of their probs
    lp = np.log(p)
    start = (0,) * n
    seen = {start}; h = [(-lp[0] * n, start)]; tot = 0.0; cnt = 0
    while h and cnt < K:
        nl, t = heapq.heappop(h); tot += math.exp(-nl); cnt += 1
        for i in range(n):
            if t[i] + 1 < len(p):
                u = t[:i] + (t[i] + 1,) + t[i+1:]
                if u not in seen:
                    seen.add(u); heapq.heappush(h, (nl - lp[t[i] + 1] + lp[t[i]], u))
    return tot
for name in ("qkv_gate", "o"):
    for kind, extra in (("exp", 8.0), ("pair", 9.0), ("hb", 8.0)):
        p = dist(name, kind); Hs = float(-(p * np.log2(p)).sum())
        print(f"{name} {kind}: H {Hs:.3f}  (+{extra} raw bits -> ideal {Hs+extra:.3f})")
        for n in (1, 2, 3, 4, 5, 6, 8):
            row = []
            for b in range(max(1, int(n * Hs) - 1), int(n * (Hs + 1.2)) + 1):
                if b > 18: break
                cov = topk_tuples(p, n, 2 ** b)
                row.append(f"b{b}:{b/n:.2f}b {100*(1-cov):.2f}%")
            print(f"   n={n}: " + "  ".join(row))
