import sys, os, statistics, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
spec = importlib.util.spec_from_file_location('s81', os.environ.get('SUB', '/work/muse_bf16_proj/sub_v81.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
st = mod.prepare(W)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
items = []
for layer, m in ((a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]):
    data = ref.generate_input(m, layer, seed=11)
    x = data["x"]; ch = st["choice"][(layer, mod._bucket(m))]; n = data["config"]["n"]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device="cuda")
    items.append((f"{layer} m={m} kernel_fn", graph(lambda data=data: mod.kernel_fn(data, st))))
    items.append((f"{layer} m={m} _run only {ch}", graph(lambda x=x, out=out, ch=ch, layer=layer: mod._run(st, layer, ch, x, out))))
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    tt = [[] for _ in items]
    for r in range(31):
        for i, (_, g) in enumerate(items):
            FL.sum(); a, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b_.record(); tt[i].append((a, b_))
    torch.cuda.synchronize()
for (nm, _), t in zip(items, tt):
    print(f"{nm}: {statistics.median(a.elapsed_time(b_) * 1e3 for a, b_ in t):.2f}")
