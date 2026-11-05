import sys, torch, collections, statistics as S
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as R
for bs in (128, 256):
    mx=[]; over=[]; passes=[]; ne=[]
    for seed in range(300):
        d = R.generate_input(bs, "ep8", 7000 + seed, device="cpu")
        ids = d["topk_ids"]; lo = d["config"]["local_start"]; cnt = d["config"]["local_count"]
        loc = ids[(ids >= lo) & (ids < lo + cnt)] - lo
        c = torch.bincount(loc, minlength=cnt)
        mx.append(int(c.max())); ne.append(int((c > 0).sum()))
        over.append(int((c > 64).sum())); passes.append(int(((c + 63) // 64 - (c > 0).int()).clamp(min=0).sum()))
    print(f"bs{bs}: experts {S.mean(ne):.1f}  max tokens/expert mean {S.mean(mx):.1f} p50 {S.median(mx)} max {max(mx)} | P(any >64) {sum(1 for o in over if o)/len(over):.2f} | extra 64-passes mean {S.mean(passes):.2f}", flush=True)
