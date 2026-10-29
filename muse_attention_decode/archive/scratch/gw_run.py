import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
    seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    impl.kernel_fn(data); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st): impl.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(st)
    with torch.cuda.graph(g): impl.kernel_fn(data)
    for r in range(3): flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    gp = [v for k, v in impl._bufs.items()][-1][0]
    o = gp.view(torch.int64)[600000: 600000 + 4 * 512].view(-1, 4).cpu()
    o = o[o[:, 2] > 0].double()
    print(f"case {ci}: CTAs {o.shape[0]}  gatherer loop cycles p50 {o[:,2].median():.0f}  waits: empty {100*(o[:,0]/o[:,2]).median():.1f}%  idx {100*(o[:,1]/o[:,2]).median():.1f}%  tiles {o[:,3].median():.0f}")
