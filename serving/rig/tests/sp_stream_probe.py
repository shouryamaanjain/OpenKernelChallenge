"""Does work on the current stream run while an async NCCL collective is in flight (rig-only, ranks on ONE GPU)?

    cd /tmp && NCCL_MULTI_RANK_GPU_ENABLE=1 python /work/serving/rig/tests/sp_stream_probe.py [--ranks 2]
Polls the current stream and the collective's Work from the host. Rank 1 delays its call by --lag ms, so on rank 0
the collective cannot finish before then: a GEMM on rank 0's current stream that completes before the lag proves
the two streams are independent.
"""
import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def worker(rank, ranks, lag_ms, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", rank=rank, world_size=ranks, device_id=torch.device("cuda", 0))
    group = dist.group.WORLD
    dev = torch.device("cuda", 0)
    shard = torch.randn(2048, 8192, device=dev, dtype=torch.bfloat16)
    w = torch.randn(2304, 8192, device=dev, dtype=torch.bfloat16)
    big = torch.empty(2048 * ranks, 8192, device=dev, dtype=torch.bfloat16)
    side = torch.cuda.Stream()
    with torch.inference_mode():
        for async_op in (True, False):
            dist.all_gather_into_tensor(big, shard, group=group)
            F.linear(shard, w)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            if rank != 0:
                time.sleep(lag_ms / 1e3)
            t0 = time.perf_counter()
            work = dist.all_gather_into_tensor(big, shard, group=group, async_op=async_op)
            t_call = time.perf_counter() - t0
            F.linear(shard[:512], w)
            t_ret = time.perf_counter() - t0
            with torch.cuda.stream(side):
                F.linear(shard[:512], w)
            stream = torch.cuda.current_stream()
            t_mm = t_coll = t_side = None
            while t_mm is None or t_coll is None or t_side is None:
                now = time.perf_counter() - t0
                if t_mm is None and stream.query():
                    t_mm = now
                if t_side is None and side.query():
                    t_side = now
                if t_coll is None and (work is None or work.is_completed()):
                    t_coll = now
                if now > 20:
                    break
            if work is not None:
                work.wait()
            torch.cuda.synchronize()
            print(f"rank {rank} async_op={async_op}: call returned {t_call * 1e3:.2f} ms, GEMM call returned {t_ret * 1e3:.2f} ms | "
                  f"current-stream GEMM done at {t_mm * 1e3:.2f} ms | side-stream GEMM done at {t_side * 1e3:.2f} ms | collective done at {t_coll * 1e3:.2f} ms (lag of the other ranks {lag_ms} ms)", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--lag", type=float, default=300.0)
    ap.add_argument("--port", type=int, default=29615)
    a = ap.parse_args()
    sys.path.insert(0, "/work/serving/rig/bench")
    import moe_bench as B

    B.hold_gpu_lock()
    mp.set_start_method("spawn")
    procs = [mp.Process(target=worker, args=(r, a.ranks, a.lag, a.port)) for r in range(a.ranks)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
    print("exit codes:", [p.exitcode for p in procs])
