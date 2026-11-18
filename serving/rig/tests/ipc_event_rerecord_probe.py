"""Does a stream's wait on another process's CUDA interprocess event keep the record it was called for, when the
owner records the SAME event again before that wait is through?

    docker exec okc-serve python3 /work/serving/rig/tests/ipc_event_rerecord_probe.py [--trials 12] [--gemms 60]

Producer P, consumer Q, one GPU. Per trial:
  P: enqueue work W1 (gemms GEMMs), fill outbox with the trial number, record event E   (record 1), tell Q
  Q: main.wait_event(E); read the outbox                                                 (host call returns at once)
  P: enqueue work W2 (3x W1), fill outbox with -trial, record E again                    (record 2)
Q's read is through at about W1 if its wait kept record 1 (value = +trial), at about W1 + W2 if the pending wait
follows the event's latest record (value = -trial). With --second-event the second record goes to another event
(what a ring of events does): Q must then be through at W1.
"""
import argparse
import time

import torch
import torch.multiprocessing as mp

N = 4096


def spin(shared, slot, value):
    while int(shared[slot]) < value:
        pass


def consumer(q, shared, times):
    torch.cuda.set_device(0)
    outbox, event = q.get()
    main = torch.cuda.current_stream()
    x = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    torch.mm(x, x)
    torch.cuda.synchronize()
    shared[1] = -1
    trial = 0
    while True:
        trial += 1
        spin(shared, 0, trial)
        if int(shared[2]) == 9:
            return
        main.wait_event(event)
        got = outbox[:1].clone()
        shared[4] = trial  # the wait and the read are enqueued
        value = int(got.item())
        times[1] = time.perf_counter()
        shared[3] = value
        shared[1] = trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--gemms", type=int, default=60)
    ap.add_argument("--second-event", action="store_true")
    a = ap.parse_args()
    mp.set_start_method("spawn")
    torch.cuda.set_device(0)
    shared = torch.zeros(8, dtype=torch.int64).share_memory_()
    times = torch.zeros(8, dtype=torch.float64).share_memory_()
    outbox = torch.zeros(1 << 20, device="cuda", dtype=torch.int64)
    event = torch.cuda.Event(enable_timing=False, interprocess=True)
    other = torch.cuda.Event(enable_timing=False, interprocess=True)
    event.record()
    other.record()
    q = mp.Queue()
    child = mp.Process(target=consumer, args=(q, shared, times))
    child.start()
    q.put((outbox, event))
    x = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    while int(shared[1]) != -1:
        pass
    t0 = time.perf_counter()
    for _ in range(a.gemms):
        torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    w1 = 1e3 * (time.perf_counter() - t0)
    kept, at = 0, []
    for trial in range(1, a.trials + 1):
        t0 = time.perf_counter()
        for _ in range(a.gemms):
            torch.mm(x, x, out=y)
        outbox.fill_(trial)
        event.record()
        shared[0] = trial
        spin(shared, 4, trial)  # Q's wait is enqueued (pending: W1 is still running)
        for _ in range(3 * a.gemms):
            torch.mm(x, x, out=y)
        outbox.fill_(-trial)
        (other if a.second_event else event).record()
        spin(shared, 1, trial)
        kept += int(shared[3]) == trial
        at.append(1e3 * (float(times[1]) - t0))
        torch.cuda.synchronize()
    at.sort()
    print(f"W1 alone {w1:.1f} ms, W2 = 3 x W1. second record on {'ANOTHER event' if a.second_event else 'the SAME event'}: "
          f"Q read record 1's value in {kept} of {a.trials} trials; Q through at median {at[len(at) // 2]:.1f} ms "
          f"(min {at[0]:.1f}, max {at[-1]:.1f}) after the trial's start")
    shared[2] = 9
    shared[0] = a.trials + 1
    child.join(timeout=30)


if __name__ == "__main__":
    main()
