# d-full ns/token at several batch sizes (fixed lengths = ctx, so per-request work is equal): python fixq.py SUB b1,b2,...
import sys, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
qlen = int(sys.argv[3]) if len(sys.argv) > 3 else 1
LAYER = sys.argv[4] if len(sys.argv) > 4 else "sliding"
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 1
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device="cuda"); gb = graph(lambda: x.add_(1))
gs, names = [], []
for b in [int(v) for v in sys.argv[2].split(",")]:
    data = ref.generate_input(batch=b, ctx=80000, heads="tp8", layer=LAYER, seed=SEED, q_len=qlen, spread="fixed", dist="soft", page=1, device="cuda")
    gs.append((graph(lambda d=data: m.kernel_fn(d)), data)); names.append((b, int(data["seq_lens"].sum())))
ts = [[] for _ in gs]; tb = []
for rep in range(150):
    order = list(range(len(gs))) if rep % 2 == 0 else list(range(len(gs)))[::-1]
    for k in order + [-1]:
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
        g = gb if k < 0 else gs[k][0]
        a.record(); g.replay(); bb.record(); torch.cuda.synchronize()
        (tb if k < 0 else ts[k]).append(a.elapsed_time(bb) * 1e3)
base = statistics.median(tb)
for (b, tok), t in zip(names, ts):
    us = statistics.median(t) - base
    print(f"q{qlen} batch {b:3d}: {us:8.2f} us  tokens {tok}  ns/token {1e3 * us / tok:.4f}  per-request {us / b:.3f} us", flush=True)
