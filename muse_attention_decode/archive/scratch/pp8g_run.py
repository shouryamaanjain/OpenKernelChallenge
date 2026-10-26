import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[2])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for ci in [int(x) for x in sys.argv[1].split(",")]:
    case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    impl.kernel_fn(data); torch.cuda.synchronize()
    tot = torch.zeros(5, dtype=torch.float64); tt = torch.zeros(4, dtype=torch.float64)
    for r in range(7):
        flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
        P = impl.PH.view(-1, 64).cpu().double()
        C = P[:, :16].reshape(-1, 8)[:, :5]; C = C[C[:, 4] > 0]; tot += C.sum(0)
        T = P[:, 32:36]; T = T[T[:, 3] > 0]; tt += T.sum(0)
    per = tot[:4] / tot[4]; tper = tt[:3] / tt[3]
    print(f"case {ci}: consumer per WG iteration (clk): softmax+mask+rescale {per[0]:.0f}, PV issue(+vtfull wait) {per[1]:.0f}, QK issue(+kfull wait) {per[2]:.0f}, wgmma wait {per[3]:.0f} | total {per.sum():.0f} ({tot[4] / max(1, len(C)) / 7:.1f} it/WG)")
    print(f"case {ci}: transposer per tile (clk): wait kfull {tper[0]:.0f}, wait empty {tper[1]:.0f}, transpose {tper[2]:.0f}")
