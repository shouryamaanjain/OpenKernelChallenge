# Per-CTA phase timeline of an instrumented impl (DBG buffer of 8 timestamps per CTA), cold L2 each run.
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
names = sys.argv[3].split(",") if len(sys.argv) > 3 else [str(i) for i in range(8)]
for rep in range(4):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize()
    impl.kernel_fn(data); torch.cuda.synchronize()
W = impl.DBG.numel() // 8192
d = impl.DBG.view(-1, W).cpu()
d = d[d[:, 0] > 0]
t0 = d[:, 0].min()
rel = (d - t0).float() / 1000.0
rel[d == 0] = float("nan")
print(case["load"], case["layer"], "CTAs", d.shape[0])
for i, n in enumerate(names):
    if i >= d.shape[1]: break
    col = rel[:, i]
    col = col[~torch.isnan(col)]
    if len(col): print(f"  {n:12s} min {col.min():6.2f} med {col.median():6.2f} max {col.max():6.2f} us")
