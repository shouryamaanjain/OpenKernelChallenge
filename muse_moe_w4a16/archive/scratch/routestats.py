import sys; sys.path.insert(0, "/work/muse_moe_w4a16")
import torch, importlib.util, statistics as st
spec = importlib.util.spec_from_file_location("ref", "/work/muse_moe_w4a16/reference.py"); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
PER = 28311552
for bs in (1,8,16,32,128,256):
    ne=[]; rts=[]; mx=[]
    for seed in range(40):
        d = ref.generate_input(bs, "ep8", seed, device="cpu")
        ids = d["topk_ids"].flatten()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc.long(), minlength=32)
        ne.append(int((cnt>0).sum())); rts.append(int(loc.numel())); mx.append(int(cnt.max()))
    me = st.mean(ne)
    print(f"bs{bs:4d}: experts {me:5.2f} (min {min(ne)} max {max(ne)}), local routes {st.mean(rts):6.1f}, max/expert {st.mean(mx):5.1f}, bytes {me*PER/1e6:6.1f} MB -> {me*PER/4.67e12*1e6:6.1f} us @4.67, {me*PER/4.8e12*1e6:6.1f} @4.8")
