"""Graph-replay stress (as the judge times it): capture kernel_fn, replay with cold L2, print progress."""
import sys, json, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
idx = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = cases['benchmarks'][idx]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**case, device='cuda')
print('eager', flush=True)
out = sub.kernel_fn(d, st); torch.cuda.synchronize()
print('eager ok', ref.check_implementation(d, out, w), flush=True)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
print('side stream ok', flush=True)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): o2 = sub.kernel_fn(d, st)
print('captured', flush=True)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for i in range(n):
    flush.sum(); g.replay()
    torch.cuda.synchronize(); print('replay', i, flush=True)
print('done', ref.check_implementation(d, o2, w), flush=True)
