import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.loads(sys.argv[2])
data = ref.generate_input(**case, device="cuda")
impl.DBG.fill_(-1)
out = impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG.view(-1, 8).cpu()
nz = (d[:, 0] >= 0) | (d[:, 4] >= 0)
print("nonfinite out:", int((~torch.isfinite(out.float())).sum()), " CTAs with bad o:", int(nz.sum()))
idx = torch.nonzero(nz).flatten()[:20]
for i in idx.tolist():
    print("cta", i, "h0 first_bad_tile/ntiles/sacc_nan/ones", d[i, :4].tolist(), "h1", d[i, 4:].tolist())
