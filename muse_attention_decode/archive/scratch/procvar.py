# Per-process median of one scored case (fresh allocations each process): python procvar.py SUB CASE [PAD_MB]
# PAD_MB: allocate (and keep) this much before the inputs, to shift their placement.
import sys, json, importlib.util, statistics, torch
sys.path.insert(0, "/work/muse_attention_decode")
pad = torch.empty(int(sys.argv[3]) << 20, dtype=torch.uint8, device="cuda") if len(sys.argv) > 3 and int(sys.argv[3]) > 0 else None
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
spec = importlib.util.spec_from_file_location("sub", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ci = int(sys.argv[2])
case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
g = graph(lambda: m.kernel_fn(data))
ts, tb = [], []
for r in range(300):
    for k in (0, 1) if r % 2 == 0 else (1, 0):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); (g if k == 0 else gb).replay(); b.record(); torch.cuda.synchronize()
        (ts if k == 0 else tb).append(a.elapsed_time(b) * 1e3)
print(f"case {ci} pad {sys.argv[3] if len(sys.argv) > 3 else 0}: {statistics.median(ts) - statistics.median(tb):.3f} us  "
      f"(p10 {sorted(ts)[30] - statistics.median(tb):.3f} p90 {sorted(ts)[270] - statistics.median(tb):.3f})  "
      f"seq_lens {data['seq_lens'].data_ptr() % (1 << 21):#x} pt {data['page_table'].data_ptr() % (1 << 21):#x} qkv {data['qkv'].data_ptr() % (1 << 21):#x}", flush=True)
