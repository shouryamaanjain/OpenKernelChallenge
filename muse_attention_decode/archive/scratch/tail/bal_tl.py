import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); GHZ = 1.83; POOL = int(sys.argv[3]) if len(sys.argv) > 3 else 0
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
if POOL: pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % POOL, pt)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
for r in range(3):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
P = impl.PH.view(-1, 64).cpu().double()
idx = (P[:, 63] > 0).nonzero().flatten(); P = P[idx]
gt0 = P[:, 63] - P[:, 63].min()
T = lambda k: torch.where(P[:, k] > 0, (P[:, k] - P[:, 0]) / (GHZ * 1000) + gt0 / 1000, torch.full_like(gt0, float("nan")))
le = torch.stack([T(5 + w) for w in range(4)], 1)
fq = torch.stack([T(1 + w) for w in range(4)], 1)
ntA = P[:, 61] - 1; ntB = P[:, 60] - 1
print("CTAs", len(idx), "tiles per CTA min/max", int((ntA + ntB).min()), int((ntA + ntB).max()), "spanning", int((ntB > 0).sum()))
lem = le.nan_to_num(-1).max(1).values
print("first QK p50 %.2f max %.2f; loop end p10 %.2f p50 %.2f max %.2f" % (fq.nanmedian(), fq.nan_to_num(-1).max(), lem.quantile(0.1), lem.median(), lem.max()))
sp = ntB > 0
print("loop end spanning CTAs p50 %.2f max %.2f | non-spanning p50 %.2f max %.2f" % (lem[sp].median(), lem[sp].max(), lem[~sp].median(), lem[~sp].max()))
rate = (lem - fq.nanmean(1)) / (ntA + ntB)
print("us per tile (CTA) p10 %.4f p50 %.4f p90 %.4f" % (rate.quantile(0.1), rate.median(), rate.quantile(0.9)))
