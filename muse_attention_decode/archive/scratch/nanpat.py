# Where are the NaNs? usage: python nanpat.py <impl.py> '<json case>'
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.loads(sys.argv[2])
data = ref.generate_input(**case, device="cuda")
out = impl.kernel_fn(data).float()
B, L, D = out.shape
o = out.view(B, L, D // 64, 64)
bad = ~torch.isfinite(o)
print("shape", tuple(o.shape), "nonfinite elems", int(bad.sum()))
rows = bad.any(-1)   # B, L, H
for b in range(B):
    print("b", b, "seq", int(data["seq_lens"][b]), "bad (token x head):")
    print(rows[b].int().cpu().numpy())
