import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); stamps = [int(x) for x in sys.argv[3].split(",")]
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): impl.kernel_fn(data)
for r in range(3):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
P = impl.PH.view(-1, 64).cpu()
rows = [row for row in range(P.shape[0]) if P[row, 0] > 0]
print("rows with start:", len(rows), "first rows", rows[:5], "last", rows[-5:])
t0 = min(P[row, 0].item() for row in rows)
for row in rows[:4] + rows[-4:]:
    print(row, [round((P[row, c].item() - t0) / 1000, 2) if P[row, c] > 0 else None for c in stamps])
