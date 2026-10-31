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
names = {4: "w0 pre-convert", 3: "w7 pre-convert", 5: "w0 converted", 1: "w7 converted", 6: "sync2"}
byrank = {k: [[] for _ in range(16)] for k in names}
for rep in range(30):
    ph.zero_(); flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    st = ph[:64].clone().cpu()
    for c in range(64):
        for k in names:
            if st[c, k] > 0: byrank[k][c % 16].append((st[c, k] - st[c, 0]).item() / 1000)
for k in names:
    print(f"{names[k]:16s}", " ".join(f"{statistics.median(v):.2f}" for v in byrank[k]))
