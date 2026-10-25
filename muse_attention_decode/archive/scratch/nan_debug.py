import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["tests"][int(sys.argv[2])]
data = ref.generate_input(**case, seed=9000 + int(sys.argv[2]), device="cuda")
out = impl.kernel_fn(data).float(); torch.cuda.synchronize()
B, L = case["batch"], case.get("q_len", 1)
o = out.view(B, L, -1, 64)
nan = ~torch.isfinite(o)
print(case, "nan frac", nan.float().mean().item())
print("nan by batch:", nan.any(-1).any(-1).any(-1).tolist())
print("nan by token (b=0):", nan[0].any(-1).any(-1).tolist())
print("nan by head (b=0, j=0):", nan[0, 0].any(-1).tolist())
print("nan dims (b=0,j=0,h=0):", nan[0, 0, 0].nonzero().flatten().tolist()[:20])
for spl in [(1, 1), (2, 1), (1, 2), (1, 4)]:
    impl.SPLIT = spl
    data = ref.generate_input(**case, seed=9000 + int(sys.argv[2]), device="cuda")
    out = impl.kernel_fn(data).float(); torch.cuda.synchronize()
    print(spl, "nan frac", (~torch.isfinite(out)).float().mean().item())
