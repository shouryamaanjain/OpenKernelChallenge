"""Do torch's symmetric-memory fused SP ops run with several ranks on ONE GPU (rig-only probe)?

    cd /tmp && python /work/serving/rig/tests/symm_mem_probe.py [--ranks 4] [--rows 2048]
Each rank is a process on cuda:0 in one NCCL group. Runs fused_all_gather_matmul and fused_matmul_reduce_scatter
at the SP attention shapes (qkv [rows, 8192] x [8192, 2304]; o_proj [rows * ranks, 1024] x [1024, 8192]) and
compares with the plain collective + GEMM.
"""
import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, ranks, rows, port, reps):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", rank=rank, world_size=ranks, device_id=torch.device("cuda", 0))
    import torch.distributed._symmetric_memory as sm

    name = dist.group.WORLD.group_name
    dev = torch.device("cuda", 0)
    g = torch.Generator(device="cpu").manual_seed(1234)
    wq = torch.randn(2304, 8192, generator=g).to(dev, torch.bfloat16)
    wo = torch.randn(8192, 1024, generator=g).to(dev, torch.bfloat16)
    g.manual_seed(100 + rank)
    shard = torch.randn(rows, 8192, generator=g).to(dev, torch.bfloat16)
    g.manual_seed(7)
    full_o = (torch.randn(rows * ranks, 1024, generator=g) * (rank + 1)).to(dev, torch.bfloat16)
    with torch.inference_mode():
        t0 = time.perf_counter()
        sm.get_symm_mem_workspace(name, min_size=2 * rows * 8192 * 2)
        torch.cuda.synchronize()
        t_ws = time.perf_counter() - t0
        gathered = torch.empty(rows * ranks, 8192, device=dev, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(gathered, shard)
        ref_q = torch.mm(gathered, wq.t())
        part = torch.mm(full_o, wo.t())
        ref_o = torch.empty(rows, 8192, device=dev, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(ref_o, part)
        for i in range(reps):
            t0 = time.perf_counter()
            _, outs = torch.ops.symm_mem.fused_all_gather_matmul(shard, [wq.t()], gather_dim=0, group_name=name, return_A=False)
            torch.cuda.synchronize()
            t_ag = time.perf_counter() - t0
            t0 = time.perf_counter()
            out_o = torch.ops.symm_mem.fused_matmul_reduce_scatter(full_o, wo.t(), "sum", scatter_dim=0, group_name=name)
            torch.cuda.synchronize()
            t_rs = time.perf_counter() - t0
        same_q = bool(torch.equal(outs[0], ref_q))
        d = (out_o.float() - ref_o.float())
        rel = float(d.norm() / ref_o.float().norm())
        exact = torch.empty(rows, 8192, device=dev, dtype=torch.float32)
        dist.reduce_scatter_tensor(exact, part.float())
        e_fused = float((out_o.float() - exact).norm() / exact.norm())
        e_nccl = float((ref_o.float() - exact).norm() / exact.norm())
    print(f"rank {rank}: workspace {t_ws * 1e3:.1f} ms | AG+mm {t_ag * 1e3:.2f} ms, bit-equal to all_gather + mm: {same_q} | "
          f"mm+RS {t_rs * 1e3:.2f} ms, rel diff to mm + reduce_scatter {rel:.2e} (err vs fp32 sum: fused {e_fused:.2e}, "
          f"nccl {e_nccl:.2e}) | triton {sm.has_triton()} | mem {torch.cuda.memory_allocated() >> 20} MiB", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port", type=int, default=29611)
    a = ap.parse_args()
    sys.path.insert(0, "/work/serving/rig/bench")
    import moe_bench as B

    B.hold_gpu_lock()
    mp.set_start_method("spawn")
    procs = [mp.Process(target=worker, args=(r, a.ranks, a.rows, a.port, a.reps)) for r in range(a.ranks)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(600)
    print("exit codes:", [p.exitcode for p in procs])
