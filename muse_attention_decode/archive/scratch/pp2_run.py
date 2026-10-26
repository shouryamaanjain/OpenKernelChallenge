import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
for path in sys.argv[2:]:
    spec = importlib.util.spec_from_file_location("impl" + str(abs(hash(path))), path)
    impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
    for ci in [int(x) for x in sys.argv[1].split(",")]:
        case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
        seed = case.pop("seed")
        data = ref.generate_input(**case, seed=seed, device="cuda")
        flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
        impl.kernel_fn(data); torch.cuda.synchronize()
        acc = torch.zeros(4, dtype=torch.float64); n = 0
        for r in range(5):
            flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
            P = impl.PH.view(-1, 4).cpu()
            nit = (P[:, 3] >> 32).double(); tot = (P[:, 3] & 0xffffffff).double()
            ok = nit > 4
            acc[0] += P[ok, 0].double().sum(); acc[1] += P[ok, 1].double().sum(); acc[2] += P[ok, 2].double().sum(); acc[3] += tot[ok].sum(); n += nit[ok].sum()
        per = acc / n
        print(f"{path.split('/')[-1]} case {ci}: per WG iteration (clk): full-wait {per[0]:.0f}, wgmma wait0 {per[1]:.0f}, softmax {per[2]:.0f}, total {per[3]:.0f}", flush=True)
