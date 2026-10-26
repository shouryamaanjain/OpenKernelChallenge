import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_bf16_proj")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_v117.py"); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
spec2 = importlib.util.spec_from_file_location("pj47", "/work/muse_bf16_proj/sub_v47.py"); pj = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(pj)
dev = "cuda"
torch.manual_seed(0)
sys.path.insert(0, "/work/muse_decode_layer")
import reference as R
W = R.generate_weights(0, device=dev)
w = W["qkv_gate"].contiguous()
print(w.shape, w.dtype)
st = {}
lay._pj_prepare(st, w)
m_mine = lay._proj_mod()
m_theirs = pj._get_ext()
for b in (1, 8):
    x = torch.randn(b, 8192, device=dev).to(torch.bfloat16)
    ref = x.double() @ w.double().t()
    for ch in (("sk16", 8, 2, 4, 16), ("sk18", 4)):
        out = torch.empty(b, 2304, device=dev, dtype=torch.bfloat16)
        lay._pj_run(st, ch, x, out); torch.cuda.synchronize()
        e1 = float((out.double() - ref).norm() / ref.norm())
        # theirs with the same units/plans
        out2 = torch.empty_like(out)
        units, base, KB, S, esc = st["pj_units"], st["pj_base"], st["pj_KB"], st["pj_S"], st["pj_plans"][ch]
        if ch[0] == "sk16":
            m_theirs.sk16_run(units, x, out2, esc, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4])
        else:
            m_theirs.sk18_run(units, x, out2, esc, st["pj_ws64"], KB, S, base, base, st["pj_nsm"], ch[1], 3 + S // st["pj_nsm"], 0)
        torch.cuda.synchronize()
        e2 = float((out2.double() - ref).norm() / ref.norm())
        print(b, ch, "mine", e1, "theirs", e2, flush=True)
