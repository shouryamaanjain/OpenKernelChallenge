"""DRAM bytes of the W-path kernel for chosen routings (run under ncu): python scratch/ncu_dram.py sub.py bs seed [bs seed ...]"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w); torch.cuda.synchronize()
args = sys.argv[2:]
cases = [(int(args[i]), int(args[i + 1])) for i in range(0, len(args), 2)]
for bs, seed in cases:
    d = ref.generate_input(bs, 'ep8', seed=seed, device='cuda')
    ids = d['topk_ids'].flatten()
    loc = ids[(ids >= 0) & (ids < 32)]
    cnt = torch.bincount(loc, minlength=32)
    ne = int((cnt > 0).sum())
    jobs = int(((cnt[cnt > 8] + 63) // 64).sum()) + int(((cnt > 0) & (cnt <= 8)).sum())
    print(f"case bs {bs} seed {seed}: experts {ne} max {int(cnt.max())} jobs {jobs} unique MB {ne * 28.31:.1f} streamed MB {jobs * 28.31:.1f}", flush=True)
    for _ in range(3):
        out = sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(f"bs{bs}s{seed}")
    out = sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
