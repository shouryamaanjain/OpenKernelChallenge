"""Per scored shape (judge-like routings, many seeds): experts, A/W split by bytes, W token-count classes.
Units in A-unit equivalents (16 rows x 4096 K = 36 KB); an expert = 768 of them per pass."""
import sys, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
WMIN, WMAXN = 9, 64
for name, bs in [('d1', 1), ('d16', 16), ('d32', 32), ('v1', 8), ('v16', 128), ('v32', 256)]:
    tot = {'ex': 0, 'A': 0, 'W': 0, 'Wpass': 0}
    ncls = {}
    S = 300
    for seed in range(S):
        d = ref.generate_input(bs, 'ep8', 777000 + seed, device='cpu')
        ids = d['topk_ids']; ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        for c in cnt.tolist():
            if c == 0: continue
            tot['ex'] += 1
            if c >= WMIN:
                P = (c + WMAXN - 1) // WMAXN
                nv = ((c + P - 1) // P + 15) // 16 * 16
                tot['W'] += P; tot['Wpass'] += P
                ncls[nv] = ncls.get(nv, 0) + P
            else:
                tot['A'] += 1
    ex = tot['ex'] / S
    passes = (tot['A'] + tot['W']) / S
    print(f"{name:4s} experts {ex:5.1f}  A-experts {tot['A']/S:5.1f}  W-passes {tot['W']/S:5.1f}  "
          f"W byte frac {tot['W']/(tot['A']+tot['W'])*100:5.1f}%  N classes " +
          " ".join(f"N{k}:{v/S:.2f}" for k, v in sorted(ncls.items())))
