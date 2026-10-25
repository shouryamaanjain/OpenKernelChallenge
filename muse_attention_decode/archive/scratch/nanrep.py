import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.loads(sys.argv[2])
res = []
for seed in range(int(sys.argv[3]) if len(sys.argv) > 3 else 6):
    case["seed"] = seed
    data = ref.generate_input(**case, device="cuda")
    for r in range(3):
        out = impl.kernel_fn(data); torch.cuda.synchronize()
        res.append(int((~torch.isfinite(out.float())).sum()))
print(res)
