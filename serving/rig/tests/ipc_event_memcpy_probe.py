"""Is a stream's wait on another process's interprocess event ordered behind a device-to-device MEMCPY the owner
enqueued just before the record?  (Suspected cause of stale outbox tails in the pipelined SP pull transport.)

    docker exec okc-serve python3 /work/serving/rig/tests/ipc_event_memcpy_probe.py [--mib 128] [--trials 40] [--kernel]

P: source.fill_(trial) (kernel); outbox.copy_(source) (cudaMemcpyAsync, --mib MiB); [--kernel: one tiny kernel];
   record the interprocess event; tell Q.
Q: stream.wait_event(event); copy the outbox's last 4 KiB and its first 4 KiB; report whether both hold the trial
   number. A stale tail with a fresh head = the wait ended while the memcpy was still in flight.
"""
import argparse

import torch
import torch.multiprocessing as mp


def spin(shared, slot, value):
    while int(shared[slot]) < value:
        pass


def consumer(q, shared):
    torch.cuda.set_device(0)
    outbox, event = q.get()
    main = torch.cuda.current_stream()
    shared[1] = -1
    trial = 0
    while True:
        trial += 1
        spin(shared, 0, trial)
        if int(shared[2]) == 9:
            return
        main.wait_event(event)
        head, tail = outbox[:512].clone(), outbox[-512:].clone()
        shared[3] = int((head == trial).all().item())
        shared[4] = int((tail == trial).all().item())
        shared[5] = int(tail[-1].item())
        shared[1] = trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=128)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--kernel", action="store_true")
    ap.add_argument("--busy", type=int, default=0, help="GEMMs enqueued before the copy")
    a = ap.parse_args()
    mp.set_start_method("spawn")
    torch.cuda.set_device(0)
    shared = torch.zeros(8, dtype=torch.int64).share_memory_()
    n = a.mib * (1 << 20) // 8
    outbox = torch.zeros(n, device="cuda", dtype=torch.int64)
    source = torch.zeros(n, device="cuda", dtype=torch.int64)
    tick = torch.zeros(1, device="cuda")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    event = torch.cuda.Event(enable_timing=False, interprocess=True)
    event.record()
    q = mp.Queue()
    child = mp.Process(target=consumer, args=(q, shared))
    child.start()
    q.put((outbox, event))
    while int(shared[1]) != -1:
        pass
    heads = tails = 0
    stale = []
    for trial in range(1, a.trials + 1):
        for _ in range(a.busy):
            torch.mm(x, x)
        source.fill_(trial)
        outbox.copy_(source)
        if a.kernel:
            tick.fill_(0.0)
        event.record()
        shared[0] = trial
        spin(shared, 1, trial)
        heads += int(shared[3])
        tails += int(shared[4])
        if not int(shared[4]):
            stale.append(int(shared[5]) - trial)
        torch.cuda.synchronize()
    print(f"{a.mib} MiB memcpy before the record{', then a tiny kernel' if a.kernel else ''}{f', {a.busy} GEMMs before it' if a.busy else ''}: "
          f"head fresh {heads} of {a.trials}, tail fresh {tails} of {a.trials}"
          + (f"; stale tails held trial {sorted(set(stale))} relative to the current one" if stale else ""))
    shared[2] = 9
    shared[0] = a.trials + 1
    child.join(timeout=30)


if __name__ == "__main__":
    main()
