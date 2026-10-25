import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
if len(sys.argv) > 3:
    pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % 32768, pt)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(3):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG.view(-1, 12).double().cpu()
d = d[d[:, 11] > 0]
n = d[:, 11].sum()
names = ["wait full", "QK issue", "QK wait", "mask", "max", "pingpong wait", "alpha+exp+pack", "rescale+PV issue", "PV wait"]
print(f"steps/WG {d[:,11].mean():.0f}  total {d[:, :9].sum() / n:.0f} cyc/step")
for i, nm in enumerate(names): print(f"   {nm:20s} {d[:, i].sum() / n:7.0f}")
