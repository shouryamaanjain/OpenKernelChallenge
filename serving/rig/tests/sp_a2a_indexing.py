"""CPU check of the replicated-o_proj path's indexing (rig-only, no GPU): block-cyclic owners, the all-to-all
grouping and the rank-major feature order must reproduce a reduce-scatter of the ranks' partial products.

    docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 python3 /work/serving/rig/tests/sp_a2a_indexing.py
"""
import torch

torch.manual_seed(0)
tp, K, N = 4, 6, 10
for parts, n in ((1, 5), (2, 3), (4, 2)):
    rows = parts * n  # shard rows
    M = tp * rows  # padded tokens
    xs = [torch.randn(M, K, dtype=torch.float64) for _ in range(tp)]  # rank r's inputs, token order
    ws = [torch.randn(N, K, dtype=torch.float64) for _ in range(tp)]  # rank r's weight shard
    full = torch.stack(ws).permute(1, 0, 2).reshape(N, tp * K)  # as _replicate_o_proj builds it
    ref = sum(x @ w.t() for x, w in zip(xs, ws))  # [M, N], token order
    outgoing = [x.view(parts, tp, n, K).transpose(0, 1).reshape(tp * rows, K) for x in xs]
    ok = True
    for j in range(tp):
        # all_to_all_single: chunk r of rank j's output is chunk j of rank r's input
        incoming = torch.cat([outgoing[r][j * rows : (j + 1) * rows] for r in range(tp)])
        features = incoming.view(tp, rows, K).transpose(0, 1).reshape(rows, tp * K)
        out = features @ full.t()
        shard = ref.view(parts, tp, n, N)[:, j].reshape(rows, N)  # rank j's block-cyclic shard
        ok &= bool(torch.allclose(out, shard, atol=1e-12))
    print(f"parts {parts}: every rank's shard equals the reduce-scatter reference: {ok}")
