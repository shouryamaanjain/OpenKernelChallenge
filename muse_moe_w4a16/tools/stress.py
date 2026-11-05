"""Call kernel_fn many times on one case (eager and graph replays) to shake out races; prints progress."""
import sys, json, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
idx = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = cases['benchmarks'][idx]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**case, device='cuda')
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for i in range(n):
    if i % 2: flush.sum()
    out = sub.kernel_fn(d, st)
    if i % 50 == 0:
        torch.cuda.synchronize(); print('iter', i, flush=True)
torch.cuda.synchronize()
ok, msg = ref.check_implementation(d, out, w)
print('done', ok, msg, flush=True)
