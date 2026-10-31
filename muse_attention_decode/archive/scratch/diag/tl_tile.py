import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in cases[int(sys.argv[2])].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
res = {i: [] for i in range(1, 5)}
for rep in range(12):
    flush.sum(); torch.cuda.synchronize()
    impl.kernel_fn(data); torch.cuda.synchronize()
    key = [k for k in impl._bufs if isinstance(k, tuple)][0]
    gp = impl._bufs[key][0]
    d = gp.view(torch.int64)[:4096].view(-1, 8).cpu()
    d = d[d[:, 0] > 0]
    if rep < 2: continue
    for i in range(1, 5):
        m = d[:, i] > 0
        res[i] += (d[m, i] - d[m, 0]).tolist()
names = {1: "QK done", 2: "max done", 3: "rescale done", 4: "PV done (end)"}
for i in range(1, 5):
    v = sorted(res[i]); n = len(v)
    print(f"{names[i]:15s} cycles since tile start: p10 {v[n//10]:6.0f} p50 {v[n//2]:6.0f} p90 {v[9*n//10]:6.0f} (n={n})")
