import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); GHZ = 1.83
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
res = {}
for r in range(15):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    idx = (P[:, 63] > 0).nonzero().flatten(); P = P[idx]
    gt0 = P[:, 63] - P[:, 63].min()
    T = lambda k: torch.where(P[:, k] > 0, (P[:, k] - P[:, 0]) / (GHZ * 1000) + gt0 / 1000, torch.full_like(gt0, float("nan")))
    le = torch.stack([T(1 + w) for w in range(4)], 1).nan_to_num(-1).max(1).values
    end = torch.stack([T(k) for k in (5, 6, 7, 8)], 1).nan_to_num(-1).max(1).values
    def add(k, v): res.setdefault(k, []).append(v)
    add("CTAs", len(idx)); add("loop end p50", le.median().item()); add("loop end max", le.max().item())
    add("le->merge start", (T(5) - le).nanmedian().item()); add("merge->arrive", (T(6) - T(5)).nanmedian().item())
    add("arrive", (T(7) - T(6)).nanmedian().item()); add("n last", int((P[:, 8] > 0).sum()))
    add("last stamp max", end.max().item()); add("tail (last stamp - loop end max)", end.max().item() - le.max().item())
print("case", ci, "; ".join(f"{k} {statistics.median(v):.3f}" for k, v in res.items()))
