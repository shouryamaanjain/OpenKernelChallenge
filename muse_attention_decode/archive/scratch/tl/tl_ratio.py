import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][6]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    m.kernel_fn(data); m.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): m.kernel_fn(data)
ph = m.PH.view(torch.int64).view(-1, 32)
for rep in range(5):
    ph.zero_(); flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    st = ph[:64].cpu()
    rows = [c for c in range(64) if st[c, 12] > 0 and st[c, 21] > 0]
    clk = [(st[c, 12] - st[c, 0]).item() for c in rows]; gt = [(st[c, 21] - st[c, 20]).item() for c in rows]
    print("cycles", statistics.median(clk), "global ns", statistics.median(gt), "ratio GHz", statistics.median([a / b for a, b in zip(clk, gt)]))
