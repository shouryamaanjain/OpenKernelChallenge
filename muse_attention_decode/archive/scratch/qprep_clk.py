import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(3):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG[8192 * 16:].view(-1, 8).double().cpu()
d = d[d[:, 0] > 0]
rel = d - d[:, :1]
print("cycles from Q-prep start (median over CTAs): pass starts", [round(float(rel[:, k].median())) for k in range(1, 7)], "end", round(float(rel[:, 7].median())))
