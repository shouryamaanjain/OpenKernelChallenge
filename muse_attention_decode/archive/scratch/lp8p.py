import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
if len(sys.argv) > 3:
    nrows = int(sys.argv[3]); pt = data["page_table"]
    data["page_table"] = torch.where(pt >= 0, pt % nrows, pt)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for _ in range(3):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG.view(-1, 4, 12).double().cpu()
roles = [(0, "gatherer", ["cp_wait", "fence+bar", "kempty/vlfree wait", "issue"]),
         (1, "transposer", ["kfull wait", "vtempty wait", "transpose+arrive"]),
         (2, "consumer", ["kfull wait", "QK issue", "mask+max", "exp+pack", "wait0", "rescale", "vtfull wait", "PV issue"])]
for r, name, names in roles:
    x = d[:, r, :] if r < 2 else torch.cat([d[:, 2, :], d[:, 3, :]])
    x = x[x[:, 11] > 0]
    n = x[:, 11].sum()
    print(f"{name}: iters/thread {x[:,11].mean():.1f}  total {x[:, :8].sum() / n:.0f} cyc/iter")
    for i, nm in enumerate(names): print(f"   {nm:22s} {x[:, i].sum() / n:7.0f}")
