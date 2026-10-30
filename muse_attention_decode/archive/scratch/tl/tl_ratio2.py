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
acc = {k: [] for k in range(1, 13)}
for rep in range(20):
    ph.zero_(); flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    st = ph[:64].cpu()
    for k in range(1, 13):
        for c in range(64):
            if st[c, k] > 0 and st[c, 16 + k] > 0 and st[c, 16 + k] != st[c, 16]:
                acc[k].append(((st[c, k] - st[c, 0]).item(), (st[c, 16 + k] - st[c, 16]).item()))
for k in range(1, 13):
    if acc[k]:
        cy = statistics.median([a for a, b in acc[k]]); ns = statistics.median([b for a, b in acc[k]])
        print(f"stamp {k:2d}: cycles {cy:7.0f}  ns {ns:7.0f}  GHz {cy / ns:.3f}")
