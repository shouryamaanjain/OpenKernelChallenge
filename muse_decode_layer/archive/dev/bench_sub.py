# replay-median timing of a submission's kernel_fn on the benchmark cases (same method as mk*_test.bench_case)
import sys, json, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module, gen, capture, flush_l2
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
path = sys.argv[1]
sub = load_module(path, "subm")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
which = [int(x) for x in sys.argv[2].split(",")]
for i in which:
    c = cases[i]
    data = gen(ref, c, w, seed=c["seed"])
    g, _ = capture(lambda dd: sub.kernel_fn(dd, st), data)
    ts = []
    for _ in range(30):
        flush_l2(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    print(f"{c['load']} {c['layer']}: replay median {ts[15]:.1f} us")
