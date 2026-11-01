import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
PE = 3*4096*4096*(0.5+1/16)
ours = {1:24.06, 16:90.69, 32:122.24, 8:63.09, 128:172.13, 256:204.04}
for bs in (1, 16, 32, 8, 128, 256):
    ne=[]; pr=[]; mx=[]
    for seed in range(200):
        d = ref.generate_input(bs, 'ep8', seed=7919*bs+seed, device='cpu')
        ids = d['topk_ids'].flatten()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc, minlength=32)
        ne.append(int((cnt>0).sum())); pr.append(int(loc.numel())); mx.append(int(cnt.max()))
    m = statistics.mean(ne)
    fl = m*PE/4.67e12*1e6
    print(f"bs {bs:3d}: distinct mean {m:5.2f} (min {min(ne)} max {max(ne)}) pairs mean {statistics.mean(pr):6.1f} max/exp med {statistics.median(mx)} | floor@4.67 {fl:6.1f} us | ours {ours[bs]:6.1f} gap {ours[bs]-fl:5.1f} us ({ours[bs]/fl:.3f}x)")
