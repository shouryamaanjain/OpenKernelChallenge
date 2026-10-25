# Upper bound of page-sorted gathers: sort each CTA's chunk of cached positions by page index (attention is
# order-independent over a request's keys; chunks holding the new tokens are left as they are), time v99 on
# the original vs the sorted page table (cold L2, graph replays), check both outputs.
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci]
    data = ref.generate_input(**case, device="cuda")
    cfg = data["config"]; B = cfg["batch"]; L = cfg["q_len"]
    K, C = impl._split(B, L, cfg, data["page_table"].shape[1], cfg["num_kv_heads"] // 2)
    maxp = data["page_table"].shape[1]
    chunk = -(-maxp // (K * C))
    pt = data["page_table"].clone()
    sl = data["seq_lens"].tolist()
    for b in range(B):
        for q in range(K * C):
            a, e = q * chunk, min((q + 1) * chunk, sl[b])
            if e - a > 1 and (q + 1) * chunk <= sl[b]:
                pt[b, a:e] = torch.sort(pt[b, a:e])[0]
    sorted_data = dict(data); sorted_data["page_table"] = pt
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    def graph(fn):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        return g
    for name, d in (("orig", data), ("sorted", sorted_data)):
        out = impl.kernel_fn(d); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(d, ref.collect(d, out)); print(name, "PASS" if ok else "FAIL", msg[:40])
    x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
    g1 = graph(lambda: impl.kernel_fn(data)); g2 = graph(lambda: impl.kernel_fn(sorted_data))
    ts = [[], [], []]
    for rep in range(40):
        for k, g in enumerate((g1, g2, gb)):
            flush.sum()
            a_ = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
            a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
            ts[k].append(a_.elapsed_time(b_) * 1e3)
    base = statistics.median(ts[2])
    print(f"{case['load']} {case['layer']}: orig {statistics.median(ts[0]) - base:.2f}  sorted {statistics.median(ts[1]) - base:.2f} us")
