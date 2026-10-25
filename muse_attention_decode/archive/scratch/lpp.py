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
d = impl.DBG.view(-1, 16).double().cpu()
d = d[d[:, 5] > 0]
n = d[:, 5].sum()
print(f"tiles/CTA {d[:,5].mean():.0f}: land-wait {d[:,0].sum()/n:6.0f}  named-bar {d[:,1].sum()/n:6.0f}  empty-wait {d[:,2].sum()/n:6.0f}  transpose+arrive {d[:,3].sum()/n:6.0f}  issue {d[:,4].sum()/n:6.0f}  cyc/tile")
