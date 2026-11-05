"""One kernel_fn call of a submission on a judge-like routing (bs, seed) for ncu byte counting.
usage: ncu --metrics dram__bytes_read.sum,... python tools/ncu_bytes.py sub.py bs seed"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
bs, seed = int(sys.argv[2]), int(sys.argv[3])
d = ref.generate_input(bs, 'ep8', seed=seed, device='cuda')
ids = d['topk_ids'].long().flatten(); cnt = torch.bincount(ids[ids < 32], minlength=32)
print('experts', int((cnt > 0).sum()), 'counts', sorted(cnt[cnt > 0].tolist(), reverse=True), flush=True)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for _ in range(2):
    sub.kernel_fn(d, st)
torch.cuda.synchronize(); flush.sum(); torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
sub.kernel_fn(d, st)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
