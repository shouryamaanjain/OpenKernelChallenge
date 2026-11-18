"""Pipelined SP attention collectives with plain NCCL + cuBLAS (rig-only probe, several ranks on ONE GPU).

    cd /tmp && NCCL_MULTI_RANK_GPU_ENABLE=1 python /work/serving/rig/tests/sp_pipeline_probe.py [--ranks 4] [--parts 4]
torch 2.14 runs a (non-async) NCCL collective on the calling stream without blocking the host, so the collectives
go on a side stream and the GEMMs stay on the main one:
qkv:    the all-gather of the [rows, 8192] shards is issued as `parts` all-gathers of row sub-blocks; the GEMM of
        sub-block b waits only for all-gather b, so it overlaps all-gathers b+1...
o_proj: the GEMM of sub-block b is followed by its reduce-scatter, which overlaps GEMM b+1...
Checks bit-identity against all_gather + one GEMM and one GEMM + reduce_scatter. With --lag MS every rank but 0
sleeps before issuing its third sub-collective: on rank 0 the first two GEMMs must finish long before that.
Timings here mean nothing beyond that (time-sliced ranks).
"""
import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

_comm = None
_marks = []


def comm_stream():
    global _comm
    if _comm is None:
        _comm = torch.cuda.Stream()
    return _comm


def bounds(rows, parts):
    return [rows * b // parts for b in range(parts + 1)]


def gather_matmul(output, shard, weight, group, parts, lag=0.0):
    tp, rows = group.size(), shard.shape[0]
    cuts = bounds(rows, parts)
    main, comm = torch.cuda.current_stream(), comm_stream()
    comm.wait_stream(main)
    blocks, arrived = [], []
    for b, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        if lag and b == 2:
            time.sleep(lag)
        block = shard.new_empty(((hi - lo) * tp, shard.shape[1]))
        with torch.cuda.stream(comm):
            dist.all_gather_into_tensor(block, shard[lo:hi], group=group)
        arrived.append(comm.record_event())
        blocks.append(block)
    out = output.view(tp, rows, -1)
    for lo, hi, block, event in zip(cuts, cuts[1:], blocks, arrived):
        main.wait_event(event)
        out[:, lo:hi] = F.linear(block, weight).view(tp, hi - lo, -1)
        _marks.append(main.record_event())


def matmul_reduce_scatter(output, x, weight, group, parts):
    tp, rows = group.size(), output.shape[0]
    cuts = bounds(rows, parts)
    main, comm = torch.cuda.current_stream(), comm_stream()
    xs = x.view(tp, rows, -1)
    partials = []
    for lo, hi in zip(cuts, cuts[1:]):
        partial = F.linear(xs[:, lo:hi].reshape((hi - lo) * tp, -1), weight)
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            dist.reduce_scatter_tensor(output[lo:hi], partial, group=group)
        partials.append(partial)
    main.wait_stream(comm)


def worker(rank, ranks, rows, parts, port, lag_ms):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", rank=rank, world_size=ranks, device_id=torch.device("cuda", 0))
    group = dist.group.WORLD
    dev = torch.device("cuda", 0)
    g = torch.Generator(device="cpu").manual_seed(1234)
    wq = torch.randn(2304, 8192, generator=g).to(dev, torch.bfloat16)
    wo = (torch.randn(8192, 1024, generator=g) * (rank + 1) / 8).to(dev, torch.bfloat16)
    g.manual_seed(100 + rank)
    shard = torch.randn(rows, 8192, generator=g).to(dev, torch.bfloat16)
    full_o = torch.randn(rows * ranks, 1024, generator=g).to(dev, torch.bfloat16)
    with torch.inference_mode():
        gathered = torch.empty(rows * ranks, 8192, device=dev, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(gathered, shard, group=group)
        ref_q = F.linear(gathered, wq)
        ref_o = torch.empty(rows, 8192, device=dev, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(ref_o, F.linear(full_o, wo), group=group)
        torch.cuda.synchronize()
        res = []
        for p in sorted({1, 2, 3, parts, 8}):
            out_q = torch.empty_like(ref_q)
            gather_matmul(out_q, shard, wq, group, p)
            out_o = torch.empty_like(ref_o)
            matmul_reduce_scatter(out_o, full_o, wo, group, p)
            torch.cuda.synchronize()
            res.append(f"{p}: {bool(torch.equal(out_q, ref_q))}/{bool(torch.equal(out_o, ref_o))}")
        line = f"rank {rank}: bit-identical to the unsplit path (parts: qkv/o_proj) {'  '.join(res)}"
        if lag_ms:
            dist.barrier(group=group)
            torch.cuda.synchronize()
            _marks.clear()
            out_q = torch.empty_like(ref_q)
            t0 = time.perf_counter()
            gather_matmul(out_q, shard, wq, group, 4, lag=lag_ms / 1e3 if rank else 0.0)
            t_host = time.perf_counter() - t0
            done = [None] * 4
            while any(d is None for d in done) and time.perf_counter() - t0 < 30:
                for i, e in enumerate(_marks):
                    if done[i] is None and e.query():
                        done[i] = (time.perf_counter() - t0) * 1e3
            torch.cuda.synchronize()
            line += (f" | lag test: host returned after {t_host * 1e3:.2f} ms; GEMM of sub-block 1..4 done at "
                     f"{' / '.join(f'{d:.1f}' for d in done)} ms (others issue sub-collective 3 after {lag_ms:.0f} ms); "
                     f"result identical: {bool(torch.equal(out_q, ref_q))}")
    print(line, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--lag", type=float, default=300.0)
    ap.add_argument("--port", type=int, default=29613)
    a = ap.parse_args()
    sys.path.insert(0, "/work/serving/rig/bench")
    import moe_bench as B

    B.hold_gpu_lock()
    mp.set_start_method("spawn")
    procs = [mp.Process(target=worker, args=(r, a.ranks, a.rows, a.parts, a.port, a.lag)) for r in range(a.ranks)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(600)
    print("exit codes:", [p.exitcode for p in procs])
