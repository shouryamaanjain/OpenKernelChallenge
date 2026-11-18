"""torch.distributed.all_to_all_single with per-rank split sizes, as expert lending uses it (rig-only, ranks on ONE GPU).

    cd /tmp && NCCL_MULTI_RANK_GPU_ENABLE=1 python /work/serving/rig/tests/a2a_split_probe.py [--ranks 4]
A plan of loans (donor -> borrower, one 28 MB blob each) is turned into each rank's send / receive sizes: ranks that
neither lend nor borrow pass empty tensors and all-zero sizes, a donor may send to two borrowers, a borrower receives
from one donor. Checks the received bytes and that an all-idle exchange (no loans) is harmless.
"""
import argparse
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

BLOB = 28_311_552


def blob(donor, tag, dev):
    g = torch.Generator(device="cpu").manual_seed(1000 * donor + tag)
    return torch.randint(0, 256, (BLOB,), generator=g, dtype=torch.uint8).to(dev)


def exchange(rank, ranks, loans, dev, group):
    send = [0] * ranks
    recv = [0] * ranks
    pieces = []
    for tag, (donor, borrower) in sorted(enumerate(loans), key=lambda item: item[1][1]):
        if donor == rank:
            pieces.append(blob(donor, tag, dev))
            send[borrower] = BLOB
    mine = [(tag, donor) for tag, (donor, borrower) in enumerate(loans) if borrower == rank]
    for _, donor in mine:
        recv[donor] = BLOB
    outgoing = torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.uint8, device=dev)
    incoming = torch.empty(sum(recv), dtype=torch.uint8, device=dev)
    dist.all_to_all_single(incoming, outgoing, output_split_sizes=recv, input_split_sizes=send, group=group)
    torch.cuda.synchronize()
    if not mine:
        return "idle or donor only"
    tag, donor = mine[0]
    return f"received {bool(torch.equal(incoming, blob(donor, tag, dev)))}"


def worker(rank, ranks, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", rank=rank, world_size=ranks, device_id=torch.device("cuda", 0))
    dev = torch.device("cuda", 0)
    group = dist.group.WORLD
    plans = {
        "one loan 0 -> 3": [(0, 3)],
        "donor 1 lends to 0 and 2": [(1, 0), (1, 2)],
        "0 -> 1 and 2 -> 3": [(0, 1), (2, 3)],
        "chain 0 -> 1 -> 2": [(0, 1), (1, 2)],
        "no loans": [],
    }
    res = []
    for name, loans in plans.items():
        res.append(f"{name}: {exchange(rank, ranks, loans, dev, group)}")
    print(f"rank {rank}: " + " | ".join(res), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--port", type=int, default=29617)
    a = ap.parse_args()
    sys.path.insert(0, "/work/serving/rig/bench")
    import moe_bench as B

    B.hold_gpu_lock()
    mp.set_start_method("spawn")
    procs = [mp.Process(target=worker, args=(r, a.ranks, a.port)) for r in range(a.ranks)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
    print("exit codes:", [p.exitcode for p in procs])
