import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
# H200 in-kernel per-stage times (us) by n-tiles (8 tokens each): xlab53 bs256 s31004
A = {1:1.03, 2:1.12, 3:1.19, 4:1.26, 5:1.34, 8:1.63}
B = {1:0.97, 2:1.09, 3:1.15, 4:1.21, 5:1.26, 8:1.53}
def interp(tab, nt):
    ks = sorted(tab)
    if nt <= ks[0]: return tab[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if nt <= b: return tab[a] + (tab[b]-tab[a])*(nt-a)/(b-a)
    return tab[8] + (nt-8)*(tab[8]-tab[5])/3
D = 36864/(4.67e12/132)*1e6
print(f"DRAM stage {D:.3f} us")
for bs in (32, 128, 256):
    rs=[]; mids=[]; fl=[]
    for seed in range(100):
        d = ref.generate_input(bs, 'ep8', seed=7919*bs+seed, device='cpu')
        ids = d['topk_ids'].flatten(); loc = ids[ids < 32]
        cnt = [c for c in torch.bincount(loc, minlength=32).tolist() if c > 0]
        tot = 0.0
        for n in cnt:
            # jobs capped at 64 tokens: split into chunks
            rem = n
            while rem > 0:
                c = min(rem, 64); rem -= c
                nt = (c + 7)//8
                tot += (2/3)*interp(A, nt) + (1/3)*interp(B, nt)
        dram = len(cnt)*1.0*D  # one pass per expert at DRAM
        rs.append(tot/(len(cnt)*D)); mids.append(tot*783/132); fl.append(len(cnt)*783*D/132)
    print(f"bs {bs}: stage-sum / DRAM = {statistics.mean(rs):.3f}  (middle ~{statistics.mean(mids):.1f} us vs DRAM {statistics.mean(fl):.1f} us)")
