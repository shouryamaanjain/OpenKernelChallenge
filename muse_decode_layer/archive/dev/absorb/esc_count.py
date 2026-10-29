import sys, torch, importlib.util
sys.path.insert(0, "/work/muse_decode_layer")
import reference as R
spec = importlib.util.spec_from_file_location("v261", "/work/muse_decode_layer/sub_v261.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = R.generate_weights(5353, device="cuda")
a1, b1 = M._residual_coefficients(W["attn_residual_gate"])
g = 1.0 + W["pre_ffn_norm"].float()
gB = g * b1
mabs = ((W["pooler"].float() * gB[None, :]) @ W["o"].float()).to(torch.bfloat16)
rabs = (W["router"].double() * gB.double()[None, :]) @ W["o"].float().double()
rhi = rabs.float().to(torch.bfloat16); rlo = (rabs - rhi.double()).float().to(torch.bfloat16)
for name, w in [("W_o", W["o"]), ("M", mabs), ("R_hi", rhi), ("R_lo", rlo), ("pooler", W["pooler"])]:
    rows = w.shape[0] - w.shape[0] % 128
    t, eo, es = M._ct_compress(w[:rows].contiguous())
    print(f"{name:8s} {tuple(w.shape)} escapes {int(eo[-1])} ({int(eo[-1]) / w[:rows].numel() * 100:.3f}%)")
router = W["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
t, eo, es = M._ct_compress(torch.cat([W["pooler"], hi, lo], 0).contiguous()); print("pr_c escapes", int(eo[-1]))
t, eo, es = M._ct_compress(torch.cat([mabs, rhi, rlo, W["o"]], 0).contiguous()); print("oa_c escapes", int(eo[-1]))
