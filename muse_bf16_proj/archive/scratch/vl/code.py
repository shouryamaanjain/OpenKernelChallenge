# Prototype VL code: half-exponent offsets o = h - hbase in [0,6] (7 = ESC), 4-tuples Huffman-coded, max length L,
# rare tuples (and any tuple with an ESC) -> escape codeword + 12 raw bits (+ 7 raw bits per ESC weight).
import torch, math, heapq, sys
def huff_lengths(freqs):
    # standard Huffman code lengths for a list of positive freqs
    h = [(f, i, None) for i, f in enumerate(freqs)]
    heapq.heapify(h); cnt = len(freqs)
    parent = {}
    nodes = []
    while len(h) > 1:
        f1, i1, _ = heapq.heappop(h); f2, i2, _ = heapq.heappop(h)
        parent[i1] = cnt; parent[i2] = cnt
        heapq.heappush(h, (f1 + f2, cnt, None)); cnt += 1
    L = []
    for i in range(len(freqs)):
        d, j = 0, i
        while j in parent: j = parent[j]; d += 1
        L.append(max(d, 1))
    return L
def design(w, L=12):
    u = w.view(torch.int16).int() & 0xFFFF
    h = ((u >> 8) & 0x7F).flatten()
    hc = torch.bincount(h, minlength=128)
    best = max(range(0, 122), key=lambda b: int(hc[b:b + 7].sum()))
    o = (h - best).clamp(min=-1)
    o = torch.where((o < 0) | (o > 6), torch.full_like(o, 7), o)
    t = o.view(-1, 4).long()
    tid = ((t[:, 0] * 8 + t[:, 1]) * 8 + t[:, 2]) * 8 + t[:, 3]
    tc = torch.bincount(tid, minlength=4096).double().cpu()
    has_esc = torch.tensor([((i >> 9) & 7) == 7 or ((i >> 6) & 7) == 7 or ((i >> 3) & 7) == 7 or (i & 7) == 7 for i in range(4096)])
    order = [i for i in torch.argsort(tc, descending=True).tolist() if tc[i] > 0 and not has_esc[i]]
    n = len(order)
    while True:
        common = order[:n]
        rare_f = float(tc.sum() - tc[common].sum())
        freqs = [float(tc[i]) for i in common] + [max(rare_f, 1.0)]
        Ls = huff_lengths(freqs)
        if max(Ls) <= L: break
        n -= max(1, n // 50)
    ntup = float(tc.sum())
    bits = sum(f * l for f, l in zip(freqs[:-1], Ls[:-1]))
    esc_w = float((o == 7).sum())
    bits += rare_f * (Ls[-1] + 12) + esc_w * 7
    return best, n, rare_f / ntup, bits / (4 * ntup), Ls
torch.manual_seed(1)
for name, (nn, k) in {"pooler": (4096, 8192), "qkv": (2304, 8192), "o": (8192, 1024), "unpooler": (8192, 4096)}.items():
    w = (torch.randn(nn, k, device='cuda') / math.sqrt(k)).to(torch.bfloat16)
    for L in (11, 12):
        hb, n, pr, bpw, Ls = design(w, L)
        print(f"{name} L={L}: hbase {hb}, {n} common tuples, P(rare tuple) {pr:.4%}, exponent bits/weight {bpw:.4f} "
              f"-> total {9 + bpw:.3f} bits (+ lane padding/offsets)")
