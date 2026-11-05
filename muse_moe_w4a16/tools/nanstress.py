"""Graph-replay NaN/correctness stress: for several seeds of a benchmark case, capture kernel_fn, replay with a
cold L2 (and optionally a randomized short spin before each replay), check every output for NaN/Inf and
periodically against the reference.  usage: nanstress.py sub.py case_idx [reps] [seeds]"""
import sys, json, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
idx = int(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
nseeds = int(sys.argv[4]) if len(sys.argv) > 4 else 4
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = dict(cases['benchmarks'][idx])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
bad_total = 0
for sd in range(nseeds):
    case['seed'] = 1000 + sd
    d = ref.generate_input(**case, device='cuda')
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    good = out.clone()
    ok = ref.check_implementation(d, out, w)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): o2 = sub.kernel_fn(d, st)
    bad = 0; maxdiff = 0.0
    for i in range(reps):
        flush.sum(); g.replay()
        if i % 10 == 9 or i == reps - 1:
            torch.cuda.synchronize()
        if True:
            nf = (~torch.isfinite(o2)).sum().item()
            df = (o2.float() - good.float()).abs().max().item()
            maxdiff = max(maxdiff, df if df == df else float('inf'))
            if nf or df > 0.05:
                bad += 1
                if bad <= 3: print(f'  seed {sd} rep {i}: nonfinite {nf} maxdiff {df}', flush=True)
    bad_total += bad
    print(f'seed {sd}: eager {ok} | bad replays {bad}/{reps} | max |o - eager| {maxdiff:.4g}', flush=True)
print('TOTAL BAD', bad_total)
