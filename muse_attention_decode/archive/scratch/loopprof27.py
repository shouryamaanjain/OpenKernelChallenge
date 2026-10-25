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
nt = d[:, 5].mean()
print(case["load"], case["layer"], "CTAs", d.shape[0], "tiles/CTA", nt.item(), "max", d[:, 5].max().item())
pn = ["prod land-wait", "prod f16slot-wait", "prod convert", "prod empty-wait", "prod issue"]
for i, n in enumerate(pn): print(f"  {n:18s} {d[:, i].mean() / nt:8.0f} clk/tile")
cn = ["full-wait", "QK", "mask/max/rescale", "exp/pack", "PV+release"]
for h in range(2):
    for i, n in enumerate(cn): print(f"  head{h} {n:18s} {d[:, 6 + 5*h + i].mean() / nt:8.0f} clk/tile")
