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
w = impl.DBGF.view(1024, 512).view(torch.int32).cpu()
n = 128
good = 0x3C003C00
for c in range(n):
    badidx = torch.nonzero(w[c] != good).flatten()
    if len(badidx):
        print("cta", c, "bad words", len(badidx), "first idx", badidx[:8].tolist(), "vals", [hex(int(w[c, i]) & 0xffffffff) for i in badidx[:4]])
