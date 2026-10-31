# per-CTA globaltimer stamps of the lean8s kernel (cold-L2 graph replays): stamp -> min / p50 / max us after the earliest CTA start
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
case = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])]
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    m.kernel_fn(data); m.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): m.kernel_fn(data)
names = {0: "start", 1: "P landed", 2: "entry landed", 3: "sync1", 4: "q/newkv prep done", 5: "K/V landed+f16 stored", 6: "sync2",
         7: "w0 S max", 8: "w0 PV done", 9: "w0 merged", 10: "w0 pushed", 11: "w2 rx landed", 12: "w2 stored", 13: "w6 S max", 14: "w6 PV done"}
acc = {k: [] for k in names}
ph = m.PH.view(torch.int64).view(-1, 32)
for rep in range(40):
    ph.zero_(); flush.sum(); torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    st = ph[:64].clone().cpu()
    t0 = st[:, 0][st[:, 0] > 0].min().item()
    for k in names:
        col = st[:, k]; col = col[col > 0]
        if len(col): acc[k].append([(x - t0) / 1000 for x in col.tolist()])
byrank = {k: [[] for _ in range(16)] for k in (5, 6, 8, 10)}
for rep in range(20):
    ph.zero_(); flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    st = ph[:64].clone().cpu()
    for c in range(64):
        for k in byrank:
            if st[c, k] > 0: byrank[k][c % 16].append((st[c, k] - st[c, 0]).item() / 1000)
for k in byrank:
    print("stamp", k, names[k], "per rank p50 (own start):", " ".join(f"{statistics.median(v):.2f}" for v in byrank[k]))
for k, n in names.items():
    if not acc[k]: continue
    mins = statistics.median([min(v) for v in acc[k]]); meds = statistics.median([statistics.median(v) for v in acc[k]]); maxs = statistics.median([max(v) for v in acc[k]])
    print(f"{k:2d} {n:24s} min {mins:6.2f}  p50 {meds:6.2f}  max {maxs:6.2f}")
