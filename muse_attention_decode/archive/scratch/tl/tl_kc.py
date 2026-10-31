import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); st = int(sys.argv[3]); K = int(sys.argv[4]); C = int(sys.argv[5])
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed"); data = ref.generate_input(**case, seed=seed, device="cuda")
print("seq_lens", data["seq_lens"].tolist(), "max_pages", data["page_table"].shape[1])
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g): impl.kernel_fn(data)
acc = {}
for r in range(7):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu()
    rows = [row for row in range(P.shape[0]) if P[row, 0] > 0]
    t0 = min(P[row, 0].item() for row in rows)
    for row in rows:
        acc.setdefault(row, []).append((P[row, st].item() - t0) / 1000 if P[row, st] > 0 else float("nan"))
B = len(data["seq_lens"])
for b in range(B):
    line = []
    for kc in range(K):
        for rk in range(C):
            row = (kc + K * b) * C + rk
            line.append(f"{statistics.median(acc[row]):6.1f}" if row in acc else "  -  ")
    print(f"b{b:2d} len {data['seq_lens'][b].item():6d}: " + " ".join(line))
