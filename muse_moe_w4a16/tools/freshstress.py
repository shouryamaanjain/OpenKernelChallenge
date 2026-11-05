"""Judge-like correctness stress: capture kernel_fn once, then before every replay copy FRESH inputs (new routing,
new x, new weights-of-routing) into the captured input tensors, flush L2, replay, and check the output (NaN/Inf +
reference).  usage: freshstress.py sub.py case_idx [reps] [check_every]"""
import sys, json, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
idx = int(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
every = int(sys.argv[4]) if len(sys.argv) > 4 else 1
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = dict(cases['benchmarks'][idx]) if idx >= 0 else dict(cases['tests'][-idx - 1])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
case['seed'] = 777
data = ref.generate_input(**case, device='cuda')
out = sub.kernel_fn(data, st); torch.cuda.synchronize()
print('eager', ref.check_implementation(data, out, w), flush=True)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(2): sub.kernel_fn(data, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): o2 = sub.kernel_fn(data, st)
torch.cuda.synchronize()
nbad = 0; nnan = 0
for r in range(reps):
    fresh = ref.generate_input(**{**case, 'seed': 100000 + r}, device='cuda')
    for k in ('hidden_states', 'topk_ids', 'topk_weights'):
        data[k].copy_(fresh[k])
    flush.sum(); g.replay(); torch.cuda.synchronize()
    nf = (~torch.isfinite(o2)).sum().item()
    if nf:
        nnan += 1
        rows = (~torch.isfinite(o2)).any(-1).nonzero().flatten().tolist()
        print(f'rep {r}: NONFINITE {nf} in rows {rows[:10]}', flush=True)
    if r % every == 0 or nf:
        ok, msg = ref.check_implementation(data, o2, w)
        if not ok:
            nbad += 1
            if nbad <= 10: print(f'rep {r}: FAIL {msg}', flush=True)
    if r % 50 == 49: print(f'.. {r + 1} reps, nonfinite {nnan}, bad {nbad}', flush=True)
print(f'DONE reps {reps}: nonfinite {nnan}, check-fail {nbad}', flush=True)
