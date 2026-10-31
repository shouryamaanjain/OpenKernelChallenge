# Balanced vs agentic decode16/32 full: does work balance across CTAs limit the streaming rate?
import sys, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda")
gb = graph(lambda: x.add_(1))
cases = [("d16f agentic", dict(batch=16, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", dist="coherent", seed=604)),
         ("d16f fixed 86015", dict(batch=16, ctx=86015, heads="tp8", layer="full", page=1, spread="fixed", dist="coherent", seed=604)),
         ("d16f fixed 80000", dict(batch=16, ctx=80000, heads="tp8", layer="full", page=1, spread="fixed", dist="coherent", seed=604)),
         ("d32f agentic", dict(batch=32, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", dist="coherent", seed=606)),
         ("d32f fixed 86015", dict(batch=32, ctx=86015, heads="tp8", layer="full", page=1, spread="fixed", dist="coherent", seed=606))]
for name, c in cases:
    data = ref.generate_input(**c, device="cuda")
    keys = (data["seq_lens"].long() + 1).sum().item()
    g = graph(lambda: m.kernel_fn(data))
    ts, tb = [], []
    for rep in range(25):
        for k in (0, 1):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); (g if k == 0 else gb).replay(); b.record(); torch.cuda.synchronize()
            (ts if k == 0 else tb).append(a.elapsed_time(b) * 1e3)
    t = statistics.median(ts) - statistics.median(tb)
    print(f"{name:18s} {t:8.2f} us  keys {keys}  {keys * 256 / t / 1e6:.3f} TB/s  max_pages {data['page_table'].shape[1]}", flush=True)
    del data, g
    torch.cuda.empty_cache()
