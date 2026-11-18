"""Time the prompt-lookup kernel (run in okc-serve with PYTHONPATH=/work/serving/wt-lookup/python)."""
import statistics

import torch

from sglang.kernels.ops.speculative.prompt_lookup import prompt_lookup_extend

torch.manual_seed(0)
W, ROWS = 1 << 16, 48
for bs, n, vocab in ((1, 80000, 200000), (4, 80000, 200000), (16, 80000, 200000), (32, 80000, 200000),
                     (32, 80000, 300), (32, 3000, 200000)):
    history = torch.randint(0, vocab, (ROWS, W), dtype=torch.int64, device="cuda")
    req = torch.arange(bs, dtype=torch.int64, device="cuda")
    lens = torch.full((bs,), n, dtype=torch.int64, device="cuda")
    block = torch.randint(0, vocab, (bs, 16), dtype=torch.int64, device="cuda")
    matches = torch.empty(bs, dtype=torch.int64, device="cuda")
    ts = []
    for _ in range(300):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        prompt_lookup_extend(history=history, req_pool_indices=req, prefix_lens=lens, block_tokens=block,
                             matches=matches, num_given=8, min_match=3)
        b.record()
        ts.append((a, b))
    torch.cuda.synchronize()
    us = statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts[20:])
    print(f"bs={bs:2d} history={n} vocab={vocab}: {us:6.1f} us per call ({int((matches >= 0).sum())} rows matched)")
