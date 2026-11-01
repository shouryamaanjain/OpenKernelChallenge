import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
impl.G3_SPIN = True
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][7].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rep in range(4):
    flush.sum(); torch.cuda.synchronize()
    impl.kernel_fn(data); torch.cuda.synchronize()
    sk = [k for k in impl._bufs if k[0] == "spin"][0]
    w = impl._bufs[sk].view(torch.int32)[14 * 2 * 64 * 68:].cpu().numpy().astype("int64") & 0xffffffff
    st = w[:14 * 2 * 4].reshape(14, 2, 4)
    fin = w[1000:1000 + 32].reshape(8, 4)
    t0 = st.min()
    print(f"rep {rep}: writer store times (us rel. to first): min 0 / max {(st.max() - t0) / 1e3:.2f}")
    for hk in range(2):
        for r in range(4):
            a, b, it = fin[hk * 4 + r, 0], fin[hk * 4 + r, 1], fin[hk * 4 + r, 2]
            print(f"   head {hk} rank {r}: poll start {(a - t0) / 1e3:6.2f}  end {(b - t0) / 1e3:6.2f}  iters {it}   last writer for this rank {(st[:, hk, r].max() - t0) / 1e3:6.2f}")
