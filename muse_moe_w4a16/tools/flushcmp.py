"""Graph-replay time of one case with and without an L2 flush before each replay (instruction-fetch effects)."""
import sys, json, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
idx = int(sys.argv[2])
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
for path in sys.argv[1].split(','):
    spec = importlib.util.spec_from_file_location('sub' + str(abs(hash(path))), path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
    st = sub.prepare(w)
    d = ref.generate_input(**cases['benchmarks'][idx], device='cuda')
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    res = {}
    for mode in ('flush', 'warm'):
        ts = []
        for _ in range(30):
            if mode == 'flush': flush.sum()
            else: g.replay()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        res[mode] = statistics.median(ts)
    fcntl.flock(lk, fcntl.LOCK_UN)
    print(f"{path}: flushed {res['flush']:.1f} us, warm (weights+code in L2 where they fit) {res['warm']:.1f} us")
    del st; torch.cuda.empty_cache()
