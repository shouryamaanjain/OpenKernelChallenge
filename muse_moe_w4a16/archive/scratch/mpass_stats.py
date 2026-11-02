import sys; sys.path.insert(0,'/work/muse_moe_w4a16')
import torch, statistics as st
import reference as R
for bs in (8,16,32):
    X=[]; P=[]
    for s in range(300):
        d=R.generate_input(bs,'ep8',70000+s, device='cpu')
        ids=d['topk_ids'].long().flatten(); loc=ids[ids<32]
        cnt=torch.bincount(loc,minlength=32); nz=cnt[cnt>0]
        extra=sum((int(n)+7)//8-1 for n in nz)
        X.append(extra); P.append(len(nz))
    print(f"bs{bs}: distinct {st.mean(P):.2f}  extra 8-col passes mean {st.mean(X):.2f}  P(extra>0) {sum(1 for x in X if x>0)/len(X):.2f}  -> extra bytes {100*st.mean(X)/st.mean(P):.1f}% of the expert passes")
