import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = dict(batch=int(sys.argv[2]), ctx=int(sys.argv[3]), heads=sys.argv[4], layer="full", q_len=8, seed=5, page=int(sys.argv[5]) if len(sys.argv) > 5 else 64)
data = ref.generate_input(**case, device="cuda")
out = impl.kernel_fn(data).float()
torch.cuda.synchronize()
r = ref.ref_kernel(data)[0].float()
B, L = case["batch"], 8
hq = data["config"]["num_q_heads"]
o = out.view(B, L, hq, 64); rr = r.view(B, L, hq, 64)
err = ((o - rr).norm(dim=-1) / rr.norm(dim=-1).clamp_min(1e-6))
print("seq_lens", data["seq_lens"].tolist())
for b in range(B):
    print(f"b{b}: per-token max err", [f"{err[b, j].max().item():.3f}" for j in range(L)], " per-head(tok0)", [f"{x:.2f}" for x in err[b, 0, :16].tolist()])
