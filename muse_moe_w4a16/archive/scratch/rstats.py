import sys; sys.path.insert(0,'/work/muse_moe_w4a16')
import torch, statistics as st
import reference as R
for bs in (1,8,16,32,128,256):
    D=[];R_=[];MX=[];CB=[];N8=[]
    for s in range(100):
        d=R.generate_input(bs,'ep8',90000+s)
        ids=d['topk_ids'].long().flatten()
        loc=ids[ids<32]
        cnt=torch.bincount(loc,minlength=32)
        nz=cnt[cnt>0]
        D.append(len(nz)); R_.append(int(loc.numel())); MX.append(int(nz.max()))
        tt=sum(max(8,((int(n)+7)//8)*8)/2*49152 for n in nz)/132/1.81e3
        CB.append(tt)
        N8.append(int((nz>64).sum()))
    print(f"bs{bs:4d}: distinct {st.mean(D):5.2f} routes {st.mean(R_):6.1f} max/expert med {st.median(MX)} p90 {sorted(MX)[90]}  tensor-us med {st.median(CB):6.1f}  DRAM-us {st.mean(D)*6.06:6.1f}  experts>64tok {st.mean(N8):.2f}", flush=True)
