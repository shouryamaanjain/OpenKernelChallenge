"""How does the H100's power cap respond to the duty cycle of tensor-core work? (Nov 17)
A BF16 GEMM of about 4 ms is issued in a loop with an idle gap after each (gap = busy * (1 - duty) / duty, the
host sleeps after a synchronize), 3 s per duty level; nvidia-smi samples the SM clock and the power every 50 ms.
Prints per duty level: GEMM time (median, p10, p90), work per wall second against 100% duty, clock and power."""
import statistics, subprocess, sys, threading, time
import torch

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
a = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
w = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
out = torch.empty(rows, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(20):
    torch.matmul(a, w, out=out)
torch.cuda.synchronize()

samples = []
stop = False
def sampler():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "50"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        try:
            c, w_ = (float(x) for x in line.split(","))
        except ValueError:
            continue
        samples.append((time.perf_counter(), c, w_))
        if stop:
            break
    p.kill()
threading.Thread(target=sampler, daemon=True).start()
time.sleep(1.0)

def level(duty, seconds=3.0, burst=1):
    """burst GEMMs back to back, then a gap that gives the duty cycle."""
    ts = []
    t_end = time.perf_counter() + seconds
    t_start = time.perf_counter()
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        for _ in range(burst):
            torch.matmul(a, w, out=out)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ts.append(dt / burst)
        gap = dt * (1 - duty) / duty
        if gap > 0:
            t1 = time.perf_counter() + gap
            while time.perf_counter() < t1:
                pass
    t_stop = time.perf_counter()
    ss = [(c, w_) for (t, c, w_) in samples if t_start + 0.7 < t < t_stop]
    return ts, (t_stop - t_start), ss

base = None
print(f"GEMM [{rows}, 8192] x [8192, 8192] BF16 ({2 * rows * 8192 * 8192 / 1e12:.2f} TFLOP)")
for duty, burst in ((1.0, 1), (0.9, 1), (0.8, 1), (0.65, 1), (0.5, 1), (0.8, 25), (0.5, 25), (0.8, 250), (0.5, 250), (1.0, 1)):
    time.sleep(1.5)  # let the clock recover between levels
    ts, wall, ss = level(duty, burst=burst)
    ts = ts[len(ts) // 5:]
    med = statistics.median(ts)
    rate = len(ts) * burst / (wall * 0.8)
    base = base or med
    q = statistics.quantiles(ts, n=10)
    ck = statistics.mean(c for c, _ in ss) if ss else float("nan")
    pw = statistics.mean(w_ for _, w_ in ss) if ss else float("nan")
    print(f"duty {duty:4.2f} burst {burst:3d} ({burst * med * 1e3:7.1f} ms busy per cycle): GEMM {med * 1e3:6.3f} ms (p10 {q[0] * 1e3:6.3f} p90 {q[-1] * 1e3:6.3f}) "
          f"x{med / base:5.3f} of back-to-back | {2 * rows * 8192 * 8192 / med / 1e12:5.0f} TFLOPS busy | clock {ck:5.0f} MHz power {pw:4.0f} W ({len(ss)} samples)", flush=True)
stop = True
