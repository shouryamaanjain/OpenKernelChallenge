"""Can one process's stream wait, without SMs, for work another process enqueued?  (CUDA interprocess events.)

    docker exec okc-serve python3 /work/serving/rig/tests/ipc_event_probe.py [--trials 40] [--gemms 40]

Producer P and consumer Q share one GPU here (on the judge they would be two ranks on two GPUs). P owns an "outbox"
tensor that Q maps through CUDA IPC, and an interprocess event. Per trial P enqueues `gemms` GEMMs, then fills the
outbox with the trial number, then records the event, then tells Q through shared host memory that the record call
was made. Q then makes its stream wait for the event and reads the outbox.
  A  with the wait: every read must give the trial number; latency = Q's read done - P's stream idle
  B  negative control, no wait: reads should be stale (proves A can fail)
  C  P keeps enqueuing 3x more work after the record: Q must be through long before P is
  D  while Q's main stream is blocked in such a wait (P busy with host-to-device copies, no SMs), GEMMs on a second
     stream of Q must take what they take with nothing pending
"""
import argparse
import time

import torch
import torch.multiprocessing as mp

N = 4096


def spin(shared, slot, value):
    while int(shared[slot]) < value:
        pass


def consumer(q, shared, times, a):
    torch.cuda.set_device(0)
    outbox, event = q.get()
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    x = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    shared[1] = -1  # ready
    trial = 0
    while True:
        trial += 1
        spin(shared, 0, trial)
        mode = int(shared[2])
        if mode == 9:
            return
        if mode in (0, 2, 3):
            main.wait_event(event)
        if mode == 3:
            got = outbox[:1].clone()  # ordered behind the wait on the main stream
            start = time.perf_counter()
            with torch.cuda.stream(side):
                for _ in range(a.side_gemms):
                    torch.mm(x, x, out=y)
            side.synchronize()
            times[3] = time.perf_counter() - start
            times[4] = float(main.query())  # was the main stream still blocked when the side GEMMs ended?
            value = int(got.item())
        elif mode == 4:
            start = time.perf_counter()
            with torch.cuda.stream(side):
                for _ in range(a.side_gemms):
                    torch.mm(x, x, out=y)
            side.synchronize()
            times[3] = time.perf_counter() - start
            value = trial
        else:
            value = int(outbox[0].item())
        times[1] = time.perf_counter()
        shared[3] = value
        shared[1] = trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--gemms", type=int, default=40)
    ap.add_argument("--side-gemms", type=int, default=20)
    a = ap.parse_args()
    mp.set_start_method("spawn")
    torch.cuda.set_device(0)
    shared = torch.zeros(8, dtype=torch.int64).share_memory_()  # 0 trial recorded, 1 trial read, 2 mode, 3 value read
    times = torch.zeros(8, dtype=torch.float64).share_memory_()
    outbox = torch.zeros(1 << 20, device="cuda", dtype=torch.int64)
    event = torch.cuda.Event(enable_timing=False, interprocess=True)
    event.record()
    q = mp.Queue()
    child = mp.Process(target=consumer, args=(q, shared, times, a))
    child.start()
    q.put((outbox, event))
    x = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    pinned = torch.zeros(1 << 27, dtype=torch.uint8).pin_memory()  # 128 MiB
    landing = torch.empty(1 << 27, dtype=torch.uint8, device="cuda")
    torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    spin_ready = time.time()
    while int(shared[1]) != -1:
        if time.time() - spin_ready > 120:
            raise SystemExit("consumer did not start")
    start = time.perf_counter()
    for _ in range(a.gemms):
        torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    work_ms = 1e3 * (time.perf_counter() - start)
    print(f"P's work per trial: {a.gemms} GEMMs = {work_ms:.1f} ms alone")
    trial = 0

    def run(mode, gemms, after=0, copies=0):
        nonlocal trial
        trial += 1
        shared[2] = mode
        t0 = time.perf_counter()
        for _ in range(gemms):
            torch.mm(x, x, out=y)
        for _ in range(copies):
            landing.copy_(pinned, non_blocking=True)
        outbox.fill_(trial)
        event.record()
        shared[0] = trial
        for _ in range(after):
            torch.mm(x, x, out=y)
        if after:
            torch.cuda.synchronize()
            t_all = time.perf_counter()
            event.synchronize()
            t_idle = t_all
        else:
            event.synchronize()
            t_idle = time.perf_counter()
            t_all = t_idle
        spin(shared, 1, trial)
        return int(shared[3]) == trial, float(times[1]) - t_idle, t_idle - t0, float(times[1]) - t0, t_all - t0

    for name, mode in (("A  with the wait", 0), ("B  no wait (control)", 1)):
        res = [run(mode, a.gemms) for _ in range(a.trials)]
        lat = sorted(1e3 * r[1] for r in res)
        print(f"{name}: fresh reads {sum(r[0] for r in res)} of {len(res)}; Q's read done - P's stream idle: "
              f"median {lat[len(lat) // 2]:+.3f} ms, min {lat[0]:+.3f}, max {lat[-1]:+.3f}")
    res = [run(0, 2) for _ in range(a.trials)]
    lat = sorted(1e3 * r[1] for r in res)
    print(f"A' with the wait, 2 GEMMs of work: fresh {sum(r[0] for r in res)} of {len(res)}; latency median "
          f"{lat[len(lat) // 2]:+.3f} ms, min {lat[0]:+.3f}, max {lat[-1]:+.3f}")
    res = [run(2, a.gemms, after=3 * a.gemms) for _ in range(max(4, a.trials // 4))]
    print(f"C  work after the record: fresh {sum(r[0] for r in res)} of {len(res)}; Q through at "
          f"{1e3 * sorted(r[3] for r in res)[len(res) // 2]:.1f} ms, P's stream idle at "
          f"{1e3 * sorted(r[4] for r in res)[len(res) // 2]:.1f} ms (P alone to the record: {work_ms:.1f} ms)")
    free, held = [], []
    blocked = 0
    for _ in range(max(4, a.trials // 4)):
        run(4, 0)
        free.append(1e3 * float(times[3]))
        ok, _, _, _, t_all = run(3, 0, copies=24)
        held.append(1e3 * float(times[3]))
        blocked += int(float(times[4]) == 0.0)
    free.sort()
    held.sort()
    print(f"D  {a.side_gemms} GEMMs on Q's second stream: nothing pending {free[len(free) // 2]:.2f} ms "
          f"(min {free[0]:.2f}); main stream waiting on P's event {held[len(held) // 2]:.2f} ms (min {held[0]:.2f}); "
          f"main still blocked at their end in {blocked} of {len(held)} trials")
    trial += 1
    shared[2] = 9
    shared[0] = trial
    child.join(timeout=30)


if __name__ == "__main__":
    main()
