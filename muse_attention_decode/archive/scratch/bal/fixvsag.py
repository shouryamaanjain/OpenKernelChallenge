# Balance headroom probe: python fixvsag.py IMPL BATCH QLEN [SEEDS]
# Times IMPL's kernel_fn on full-attention shapes with agentic (+-7.5%) vs fixed (all = ctx) lengths, same mean ctx.
# The fixed case is perfectly balanced for the fixed-chunk splits (max_pages = ctx + q_len), so the gap bounds what a
# cross-request balanced split could buy at the same total bytes.
import sys, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
path, batch, qlen = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seeds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1, 2, 3, 4]
spec = importlib.util.spec_from_file_location("impl", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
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
gs, names = [], []
for spread in ("agentic", "fixed"):
    for sd in seeds:
        data = ref.generate_input(batch=batch, ctx=80000, heads="tp8", layer="full", seed=sd, q_len=qlen,
                                  spread=spread, dist="coherent", page=1, device="cuda")
        tok = int(data["seq_lens"].sum())
        gs.append((graph(lambda d=data: m.kernel_fn(d)), data))
        names.append((spread, sd, tok))
ts = [[] for _ in gs]; tb = []
for rep in range(30):
    order = list(range(len(gs))) if rep % 2 == 0 else list(range(len(gs)))[::-1]
    for k in order + [-1]:
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        g = gb if k < 0 else gs[k][0]
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        (tb if k < 0 else ts[k]).append(a.elapsed_time(b) * 1e3)
base = statistics.median(tb)
for (spread, sd, tok), t in zip(names, ts):
    us = statistics.median(t) - base
    print(f"b{batch} q{qlen} {spread:8s} seed {sd}: {us:8.2f} us  tokens {tok}  ns/token {1e3 * us / tok:.4f}", flush=True)
