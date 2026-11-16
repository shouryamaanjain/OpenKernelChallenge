"""Latency of the per-iteration HiCache ack all-reduce: a 4-int64 MIN all-reduce on a gloo group of N local processes."""
import os, sys, time, statistics
import torch, torch.distributed as dist, torch.multiprocessing as mp

def worker(rank, world, iters, out):
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = "29571"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    t = torch.zeros(4, dtype=torch.int64)
    for _ in range(200):
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
    lat = []
    for _ in range(iters):
        dist.barrier()
        s = time.perf_counter(); dist.all_reduce(t, op=dist.ReduceOp.MIN); lat.append(time.perf_counter() - s)
    if rank == 0:
        lat.sort(); out.put((statistics.median(lat) * 1e6, lat[int(0.9 * len(lat))] * 1e6, lat[int(0.99 * len(lat))] * 1e6))
    dist.destroy_process_group()

if __name__ == "__main__":
    world = int(sys.argv[1]); iters = int(sys.argv[2])
    q = mp.get_context("spawn").Queue()
    mp.start_processes(worker, args=(world, iters, q), nprocs=world, start_method="spawn", join=True)
    p50, p90, p99 = q.get()
    print(f"gloo all_reduce 4 x int64 MIN, {world} procs: p50 {p50:.0f} us, p90 {p90:.0f} us, p99 {p99:.0f} us")
