import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rep in range(3):
    impl.DBG.zero_(); flush.sum(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
d = impl.DBG.view(-1, 16).cpu()
d = d[d[:, 0] > 0]
t0 = d[:, 0].min()
names = sys.argv[3].split(",")
rel = lambda c, i: (d[c, i] - t0).item() / 1000.0 if d[c, i] > 0 else float("nan")
for c in list(range(0, d.shape[0], max(1, d.shape[0] // 12))):
    print(f"{c:3d} " + " ".join(f"{rel(c, i):8.2f}" for i in range(len(names))) + f"  nseg {d[c,15].item()} last {d[c,14].item()}")
import statistics
for i, n in enumerate(names):
    v = [rel(c, i) for c in range(d.shape[0]) if d[c, i] > 0]
    if v: print(f"{n:10s} min {min(v):8.2f} med {statistics.median(v):8.2f} max {max(v):8.2f}")
