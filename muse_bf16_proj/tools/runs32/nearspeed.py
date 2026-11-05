# Nearby-shape speed survey (H100, judge-style: 256 MB flush + graph replay - x.add_ graph, interleaved with the SGLang
# baseline): ours / baseline time per (layer, m) for off-bucket m. Flags any shape where we are slower than SGLang.
#   python scratch/runs32/nearspeed.py <submission.py> [layer:m ...]
import importlib.util, sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('s', sys.argv[1]); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
bspec = importlib.util.spec_from_file_location('b', '/work/muse_bf16_proj/baseline.py'); B = importlib.util.module_from_spec(bspec); bspec.loader.exec_module(B)
shapes = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[2:]] or [
    (l, m) for l in ("qkv_gate", "o", "pooler", "unpooler", "router") for m in (2, 4, 12, 24, 48, 64, 96, 160, 200, 240)]
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = S.prepare({k: v.clone() for k, v in W.items()})
bst = B.prepare({k: v.clone() for k, v in W.items()})
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
z = torch.zeros(1, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
gz = graph(lambda: z.add_(1))
def times(gs, reps=61):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fl.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
for layer, m in shapes:
    try:
        d = ref.generate_input(m, layer, seed=77 + m)
        o1 = S.kernel_fn(d, st); o2 = B.kernel_fn(d, bst)
        ok1, msg1 = ref.check_implementation(d, o1, W)
        g1 = graph(lambda: S.kernel_fn(d, st)); g2 = graph(lambda: B.kernel_fn(d, bst))
        t0, t1, t2 = times([gz, g1, g2])
        print(f"{layer:9s} m={m:4d}: ours {t1 - t0:7.2f} sglang {t2 - t0:7.2f} ratio {(t2 - t0) / max(t1 - t0, 0.05):5.2f} "
              f"{'' if ok1 else 'CHECK-FAIL ' + msg1[:60]} {'<-- SLOWER' if t1 > t2 else ''}", flush=True)
    except Exception as e:
        print(f"{layer} m={m}: failed {str(e)[:150]}", flush=True)
