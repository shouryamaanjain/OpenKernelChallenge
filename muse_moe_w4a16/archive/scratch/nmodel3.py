import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
A = {1:1.03, 2:1.12, 3:1.19, 4:1.26, 5:1.34, 8:1.63}
B = {1:0.97, 2:1.09, 3:1.15, 4:1.21, 5:1.26, 8:1.53}
def interp(tab, nt):
    ks = sorted(tab)
    if nt <= ks[0]: return tab[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if nt <= b: return tab[a] + (tab[b]-tab[a])*(nt-a)/(b-a)
    # beyond N64: tensor-bound slope ~ (N64 - N32)/32 per token
    return tab[8] + (nt-8)*(tab[8]-tab[4])/4
D = 36864/(4.67e12/132)*1e6
SPE = 28.31e6/36864
for ftt in (64, 96, 128, 256):
  for bs in (128, 256):
    mids=[]; fl=[]
    for seed in range(200):
        d = ref.generate_input(bs, 'ep8', seed=7919*bs+seed, device='cpu')
        ids = d['topk_ids'].flatten(); loc = ids[ids < 32]
        cnt = [c for c in torch.bincount(loc, minlength=32).tolist() if c > 0]
        tot = 0.0
        for n in cnt:
            rem = n
            while rem > 0:
                c = min(rem, ftt); rem -= c
                nt = (c + 7)//8
                tot += (2/3)*interp(A, nt) + (1/3)*interp(B, nt)
        mids.append(tot*SPE/132); fl.append(len(cnt)*SPE*D/132)
    print(f"FT_T {ftt:3d} bs {bs}: middle ~{statistics.mean(mids):.1f} us (median {statistics.median(mids):.1f}) vs DRAM {statistics.mean(fl):.1f} us")
