# Length-limited prefix code (package-merge) for 4-tuples of half-exponent offsets; rare set -> escape codeword.
import torch, math
def package_merge(freqs, L):
    n = len(freqs)
    idx = sorted(range(n), key=lambda i: freqs[i])
    leaves = [(freqs[i], (i,)) for i in idx]
    cur = list(leaves)
    for _ in range(L - 1):
        pk = [(cur[j][0] + cur[j + 1][0], cur[j][1] + cur[j + 1][1]) for j in range(0, len(cur) - 1, 2)]
        cur = sorted(leaves + pk, key=lambda x: x[0])
    lens = [0] * n
    for f, syms in cur[:2 * n - 2]:
        for s in syms: lens[s] += 1
    return lens
def design(w, L=12, maxrare=0.003):
    u = w.view(torch.int16).int() & 0xFFFF
    h = ((u >> 8) & 0x7F).flatten()
    hc = torch.bincount(h, minlength=128)
    best = max(range(0, 122), key=lambda b: int(hc[b:b + 7].sum()))
    o = h - best
    o = torch.where((o < 0) | (o > 6), torch.full_like(o, 7), o)
    t = o.view(-1, 4).long()
    tid = ((t[:, 0] * 8 + t[:, 1]) * 8 + t[:, 2]) * 8 + t[:, 3]
    tc = torch.bincount(tid, minlength=4096).double().cpu()
    esc = torch.tensor([any(((i >> s) & 7) == 7 for s in (0, 3, 6, 9)) for i in range(4096)])
    cand = [i for i in torch.argsort(tc, descending=True).tolist() if tc[i] > 0 and not esc[i]]
    ntup = float(tc.sum()); esc_w = float((o == 7).sum())
    res = []
    for n in (300, 500, 800, 1200, 1600, 2000):
        n = min(n, len(cand)); common = cand[:n]
        rare_f = float(tc.sum() - tc[common].sum())
        freqs = [float(tc[i]) for i in common] + [max(rare_f, 0.5)]
        lens = package_merge(freqs, L)
        bits = sum(f * l for f, l in zip(freqs[:-1], lens[:-1])) + rare_f * (lens[-1] + 12) + esc_w * 7
        res.append((n, rare_f / ntup, bits / (4 * ntup), max(lens), lens[-1]))
        if n == len(cand): break
    return best, res
torch.manual_seed(1)
for name, (nn, k) in {"pooler": (4096, 8192), "o": (8192, 1024), "unpooler": (8192, 4096)}.items():
    w = (torch.randn(nn, k, device='cuda') / math.sqrt(k)).to(torch.bfloat16)
    for L in (12,):
        hb, res = design(w, L)
        for n, pr, bpw, ml, le in res:
            print(f"{name} L={L} common {n}: P(rare) {pr:.4%} (esc len {le}), E bits/weight {bpw:.4f} -> {9 + bpw:.3f}")
