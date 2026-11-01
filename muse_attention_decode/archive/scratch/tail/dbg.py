import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][9].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize(); impl.PH.zero_(); impl.kernel_fn(data); torch.cuda.synchronize()
P = impl.PH.view(-1, 64).cpu()
for r in range(3):
    print([int(P[r, k] - P[r, 0]) if P[r, k] else 0 for k in range(18)])
