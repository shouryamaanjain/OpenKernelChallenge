# nearby-shape check: correctness + cold-L2 graph timing of kernel_fn for m values between the buckets (final review
# reruns "nearby shapes"); usage: nearby.py sub_vA.py [sub_vB.py ...]
import sys, os, statistics, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
CASES = [("pooler", 20), ("pooler", 31), ("unpooler", 24), ("qkv_gate", 20), ("pooler", 33), ("pooler", 100), ("unpooler", 64),
         ("qkv_gate", 100), ("o", 100), ("pooler", 32), ("pooler", 128)]
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
res = {}
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], '/work/muse_bf16_proj/' + path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    st = mod.prepare(W)
    gs = []
    for layer, m in CASES:
        data = ref.generate_input(m, layer, seed=11)
        out = mod.kernel_fn(data, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, W)
        b = mod._bucket(m)
        print(f"{path} {layer} m={m} bucket {b} -> {st['choice'].get((layer, b))}: {'PASS' if ok else 'FAIL ' + msg}", flush=True)
        gs.append(graph(lambda data=data: mod.kernel_fn(data, st)))
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        tt = [[] for _ in gs]
        for r in range(25):
            for i, g in enumerate(gs):
                FL.sum(); a, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b_.record(); tt[i].append((a, b_))
        torch.cuda.synchronize()
    res[path] = [statistics.median(a.elapsed_time(b_) * 1e3 for a, b_ in t) for t in tt]
print("case            " + " ".join(f"{p[4:-3]:>8s}" for p in res))
for i, (layer, m) in enumerate(CASES):
    print(f"{layer:9s} m={m:<4d} " + " ".join(f"{res[p][i]:8.2f}" for p in res))
