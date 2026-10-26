# Cold-code penalty: time kernel_fn(B) right after an L2 flush (code + data cold) vs after flush + kernel_fn(A)
# (code warm, B's data still cold: A uses separate buffers). python codewarm.py <impl.py> <cases>
import sys, json, importlib.util, torch, statistics as st
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
for ci in [int(x) for x in sys.argv[2].split(",")]:
    c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
    seed = c.pop("seed")
    A = ref.generate_input(**c, seed=seed, device="cuda")
    B = ref.generate_input(**c, seed=seed + 1000, device="cuda")
    def graph(data):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            impl.kernel_fn(data); impl.kernel_fn(data)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): impl.kernel_fn(data)
        return g
    gA, gB = graph(A), graph(B)
    x = torch.zeros(1, device="cuda")
    gT = None
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): x.add_(1)
    torch.cuda.current_stream().wait_stream(s)
    gT = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gT): x.add_(1)
    cold, warm, triv = [], [], []
    for r in range(40):
        for mode in (0, 1, 2):
            flush.sum()
            if mode == 1: gA.replay()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); (gT if mode == 2 else gB).replay(); e1.record(); torch.cuda.synchronize()
            (cold, warm, triv)[mode].append(e0.elapsed_time(e1) * 1e3)
    t = st.median(triv)
    print(f"{cases[ci]['load']:>10s} {cases[ci]['layer']:8s} cold {st.median(cold) - t:7.2f}  code-warm {st.median(warm) - t:7.2f}  diff {st.median(cold) - st.median(warm):6.2f} us", flush=True)
