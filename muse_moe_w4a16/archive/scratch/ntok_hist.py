import sys, torch, collections
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
for bs in (32, 128, 256):
    hist = collections.Counter()   # weight bytes by n-tile count (ceil(tokens/8))
    tot = 0
    for seed in range(200):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=5000 + seed, device='cuda')
        ids = d['topk_ids'].long().flatten()
        cnt = torch.bincount(ids[ids < 32], minlength=32)
        for c in cnt.tolist():
            if c > 0:
                hist[(c + 7) // 8] += 1
                tot += 1
    print(f"bs {bs}: experts/routing {tot/200:.1f}; share of experts by n-tiles:",
          " ".join(f"N{8*k}:{hist[k]/tot*100:.0f}%" for k in sorted(hist)))
