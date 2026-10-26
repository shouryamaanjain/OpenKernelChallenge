import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
names = ["transpose", "mask+softmax", "rescale", "WG barrier", "PV issue", "QK issue(+full wait)", "wgmma wait"]
for path in sys.argv[2:]:
    spec = importlib.util.spec_from_file_location("impl" + str(abs(hash(path))), path)
    impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
    for ci in [int(x) for x in sys.argv[1].split(",")]:
        case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
        seed = case.pop("seed")
        data = ref.generate_input(**case, seed=seed, device="cuda")
        flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
        impl.kernel_fn(data); torch.cuda.synchronize()
        tot = torch.zeros(8, dtype=torch.float64)
        for r in range(5):
            flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
            P = impl.PH.view(-1, 8).cpu().double()
            P = P[P[:, 7] > 4]
            tot += P.sum(0)
        per = tot[:7] / tot[7]
        print(f"{path.split('/')[-1]} case {ci}: per WG iteration (clk): " + ", ".join(f"{n} {v:.0f}" for n, v in zip(names, per)) + f" | total {per.sum():.0f}", flush=True)
