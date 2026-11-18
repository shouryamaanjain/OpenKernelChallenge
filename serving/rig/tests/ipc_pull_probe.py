"""The pull transport's exact pattern between processes on one GPU: where do stale bytes come from?

    docker exec okc-serve python3 /work/serving/rig/tests/ipc_pull_probe.py [--mib 32] [--trials 60] [--readers 3]
                                                                          [--mode memcpy|kernel] [--busy 4]
P (writer): [busy GEMMs]; source.fill_(trial); outbox.copy_(source) (cudaMemcpyAsync on P's stream); record the
            interprocess event; tell the readers.
Each reader Q: side.wait_event(event); local.copy_(outbox) on the side stream (a cudaMemcpyAsync out of the CUDA IPC
            mapping); arrived = side.record_event(); main.wait_event(arrived); count the elements of `local` that are
            not the trial number, on the main stream; report count and the first / last stale index.
--mode kernel: Q copies out with a kernel (torch.add(outbox, 0, out=local)) instead of a memcpy.
"""
import argparse

import torch
import torch.multiprocessing as mp


def spin(shared, slot, value):
    while int(shared[slot]) < value:
        pass


def reader(idx, q, shared, mode, busy):
    torch.cuda.set_device(0)
    outbox, event = q.get()
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    local = torch.zeros_like(outbox)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    shared[8 + idx] = -1
    trial = 0
    while True:
        trial += 1
        spin(shared, 0, trial)
        if int(shared[1]) == 9:
            return
        for _ in range(busy):  # the other part's stage on the calling stream
            torch.mm(x, x)
        with torch.cuda.stream(side):
            side.wait_event(event)
            if mode == "kernel":
                torch.add(outbox, 0, out=local)
            else:
                local.copy_(outbox)
            arrived = side.record_event()
        main.wait_event(arrived)
        bad = (local != trial).nonzero().flatten()
        n = int(bad.numel())
        shared[16 + 4 * idx] = n
        if n:
            shared[17 + 4 * idx] = int(bad[0])
            shared[18 + 4 * idx] = int(bad[-1])
            shared[19 + 4 * idx] = int(local[bad[0]])
        shared[8 + idx] = trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=32)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--readers", type=int, default=3)
    ap.add_argument("--mode", default="memcpy")
    ap.add_argument("--busy", type=int, default=4)
    ap.add_argument("--double", action="store_true", help="two records of the event outstanding at the readers' wait")
    a = ap.parse_args()
    mp.set_start_method("spawn")
    torch.cuda.set_device(0)
    shared = torch.zeros(64, dtype=torch.int64).share_memory_()
    n = a.mib * (1 << 20) // 8
    outbox = torch.zeros(n, device="cuda", dtype=torch.int64)
    source = torch.zeros(n, device="cuda", dtype=torch.int64)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    event = torch.cuda.Event(enable_timing=False, interprocess=True)
    event.record()
    qs, procs = [], []
    for i in range(a.readers):
        q = mp.Queue()
        p = mp.Process(target=reader, args=(i, q, shared, a.mode, a.busy))
        p.start()
        q.put((outbox, event))
        qs.append(q)
        procs.append(p)
    for i in range(a.readers):
        while int(shared[8 + i]) != -1:
            pass
    stale_trials, examples = 0, []
    for trial in range(1, a.trials + 1):
        if a.double:
            # an EARLIER record of the same event, still outstanding when the readers call their wait
            for _ in range(a.busy):
                torch.mm(x, x)
            source.fill_(-trial)
            outbox.copy_(source)
            event.record()
        for _ in range(a.busy):
            torch.mm(x, x)
        source.fill_(trial)
        outbox.copy_(source)
        event.record()
        shared[0] = trial
        for i in range(a.readers):
            spin(shared, 8 + i, trial)
        counts = [int(shared[16 + 4 * i]) for i in range(a.readers)]
        if any(counts):
            stale_trials += 1
            if len(examples) < 4:
                i = max(range(a.readers), key=lambda r: counts[r])
                examples.append(f"trial {trial} reader {i}: {counts[i]} stale int64 (index {int(shared[17 + 4 * i])}..{int(shared[18 + 4 * i])} of {n}, "
                                f"= bytes {8 * int(shared[17 + 4 * i]) / 2**20:.2f}..{8 * (int(shared[18 + 4 * i]) + 1) / 2**20:.2f} MiB, held {int(shared[19 + 4 * i])})")
        torch.cuda.synchronize()
    print(f"{a.mib} MiB, {a.readers} readers, copy-out by {a.mode}, {a.busy} GEMMs around{', TWO outstanding records' if a.double else ''}: trials with stale data {stale_trials} of {a.trials}")
    for e in examples:
        print("  " + e)
    shared[1] = 9
    shared[0] = a.trials + 1
    for p in procs:
        p.join(timeout=30)


if __name__ == "__main__":
    main()
