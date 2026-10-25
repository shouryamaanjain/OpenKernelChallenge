import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.loads(sys.argv[2])
data = ref.generate_input(**case, device="cuda")
impl.DBGF.zero_()
out = impl.kernel_fn(data); torch.cuda.synchronize()
print("nonfinite out:", int((~torch.isfinite(out.float())).sum()))
d = impl.DBGF.view(1024, 128, 8).cpu()
used = d[:, :, 5] > 0
bad = used & ~torch.isfinite(d[:, :, :5]).all(-1)
print("rows with nonfinite partial:", int(bad.sum()), "CTAs:", int(bad.any(-1).sum()))
for c in torch.nonzero(bad.any(-1)).flatten()[:6].tolist():
    r = torch.nonzero(bad[c]).flatten()[:4].tolist()
    print("cta", c, "rows", r, [d[c, x].tolist() for x in r[:2]])
# also print a good CTA's sample row
ok = torch.nonzero(used.any(-1) & ~bad.any(-1)).flatten()[:2].tolist()
for c in ok: print("good cta", c, d[c, 0].tolist())
