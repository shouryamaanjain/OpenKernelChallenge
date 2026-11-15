"""What the early routes gather costs in GPU time (rig H100, single GPU, ~1 min; NOT run by the research agent).

    docker exec -w /tmp okc-serve python /work/serving/research/b53/router_order_bench.py

Batch 53 job 2. In the S2 order the router (bf16 hi/lo split GEMMs into fp32 + add, then top-8) runs on a side
stream WHILE the pre-expert projection (8192 -> 4096 GEMM) runs on the main stream. In the V1 order (wt-g / snap-V1)
the main stream waits for the router before the projection, so that the routes gather and the count can go first.
This times, per shard size M (judge TP8 shards of 6K / 8K / 16K-row passes = 768 / 1,024 / 2,048 rows; the rig's
TP4 16K shard = 4,096): the router alone, the projection alone, both overlapped (S2 order) and serialized (V1 order).
The V1 order's cost per lending layer = serialized - overlapped. The routing op is stood in for by sigmoid + topk;
the projection uses F.linear (cuBLAS), which may not be the kernel bf16_gemm_dispatch picks in the server.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

H, E, N = 8192, 256, 4096


def timed(fn, iters=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1e3  # us


def main():
    B.hold_gpu_lock()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    w_router = torch.randn((E, H), device=dev, dtype=torch.float32) / 90
    hi = w_router.to(torch.bfloat16)
    lo = (w_router - hi.float()).to(torch.bfloat16)
    hi_t, lo_t = hi.t().contiguous(), lo.t().contiguous()
    w_proj = torch.randn((N, H), device=dev, dtype=torch.bfloat16) / 90
    side = torch.cuda.Stream()
    main_stream = torch.cuda.current_stream()

    for m in (768, 1024, 2048, 4096):
        x = torch.randn((m, H), device=dev, dtype=torch.bfloat16)

        def router():
            acc = torch.mm(x, hi_t, out_dtype=torch.float32)
            acc += torch.mm(x, lo_t, out_dtype=torch.float32)
            return torch.topk(torch.sigmoid(acc), 8, dim=1)

        def proj():
            return F.linear(x, w_proj)

        def overlapped():  # S2 order
            side.wait_stream(main_stream)
            with torch.cuda.stream(side):
                router()
            proj()
            main_stream.wait_stream(side)

        def serialized():  # V1 order
            side.wait_stream(main_stream)
            with torch.cuda.stream(side):
                router()
            main_stream.wait_stream(side)
            proj()

        t_r, t_p, t_o, t_s = timed(router), timed(proj), timed(overlapped), timed(serialized)
        print(f"M={m:5d}: router {t_r:6.1f} us | projection {t_p:6.1f} us | overlapped (S2) {t_o:6.1f} us | "
              f"serialized (V1) {t_s:6.1f} us | V1 costs {t_s - t_o:+6.1f} us per layer", flush=True)


if __name__ == "__main__":
    main()
