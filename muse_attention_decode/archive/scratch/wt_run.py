import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
impl.DBGF = int(sys.argv[3])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for r in range(3):
    flush.sum(); impl.WT.zero_(); impl.kernel_fn(data); torch.cuda.synchronize()
W = impl.WT.view(-1, 8).cpu()
sel = W[:, 3] > 32
w = W[sel].double()
print(f"CTAs {int(sel.sum())}: mean ntiles {w[:,3].mean():.0f}; gatherer: total {w[:,2].mean():.0f} clk, idx(or landing) wait {w[:,0].mean():.0f}, empty wait {w[:,1].mean():.0f}; consumer WG0: loop {w[:,5].mean():.0f}, full wait {w[:,4].mean():.0f}")
