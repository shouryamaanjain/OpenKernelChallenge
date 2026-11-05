"""Run one benchmark case of a submission a few times (for ncu).
usage: python tools/ncu_run.py sub.py bench_index [--test]"""
import sys, json, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
path, idx = sys.argv[1], int(sys.argv[2])
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = cases['benchmarks'][idx]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**case, device='cuda')
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
for _ in range(3):
    sub.kernel_fn(d, st)
torch.cuda.synchronize()
flush.fill_(1.0); torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
sub.kernel_fn(d, st)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
