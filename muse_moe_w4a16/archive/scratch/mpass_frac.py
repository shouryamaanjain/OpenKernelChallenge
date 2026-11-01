import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
for bs in (16, 32):
    fr=[]; xp=[]
    for seed in range(300):
        d = ref.generate_input(bs, 'ep8', seed=7919*bs+seed, device='cpu')
        ids = d['topk_ids'].flatten(); loc = ids[ids < 32]
        cnt = [c for c in torch.bincount(loc, minlength=32).tolist() if c > 0]
        extra = sum((c + 7)//8 - 1 for c in cnt)
        fr.append(sum(1 for c in cnt if c > 8)/len(cnt)); xp.append(extra/len(cnt))
    print(f"bs {bs}: experts with >8 tokens: {statistics.mean(fr)*100:.1f}% of experts; extra passes / experts = {statistics.mean(xp)*100:.1f}% (median {statistics.median(xp)*100:.1f}%)")
