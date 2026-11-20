"""Does a device-to-device copy of one packed expert (28.3 MB) need SMs? (rig-only, single GPU)

    cd /tmp && PYTHONPATH=/work/serving/wt-g/python python /work/serving/rig/bench/pull_copy_probe.py
The lending pull is `dst.copy_(src)` between two uint8 tensors (cudaMemcpyAsync, device to device) on a side
stream. Here it runs alone, then while bench/csrc/sm_hold.cuh fills every SM with 640-thread blocks for several
milliseconds on the main stream. If the copy finishes at its own speed under the hold, it does not use SMs (it can
run beside the persistent expert kernel); if it finishes only when the hold does, it is a kernel.
Also times a 4-byte copy (the scale writes) the same way.
"""
import sys
import time

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

if "--no-lock" not in sys.argv:
    B.hold_gpu_lock()
from sglang.kernels.jit.utils import load_jit  # noqa: E402

mod = load_jit("rig_sm_hold", cuda_files=["/work/serving/rig/bench/csrc/sm_hold.cuh"], cuda_wrappers=[("sm_hold", "sm_hold")])
dev = torch.device("cuda", 0)
buf = torch.zeros(64 * 4096 * 16, dtype=torch.int32, device=dev)
sms = torch.cuda.get_device_properties(dev).multi_processor_count
W13 = 512 * 32 * 1152
W2 = 256 * 32 * 1152


def wall(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def hold(blocks, iters):
    mod.sm_hold(buf, blocks, iters)


with torch.inference_mode():
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream(device=dev)
    table = torch.randint(0, 255, (32, W13 + W2), dtype=torch.uint8, device=dev)
    scratch = torch.empty(W13 + W2, dtype=torch.uint8, device=dev)
    small_src = torch.ones(32, dtype=torch.float32, device=dev)
    small_dst = torch.zeros(32, dtype=torch.float32, device=dev)

    def copy_big():
        with torch.cuda.stream(side):
            scratch[:W13].copy_(table[3, :W13])
            scratch[W13:].copy_(table[3, W13:])

    def copy_small():
        with torch.cuda.stream(side):
            small_dst[0] = small_src[5]

    blocks = 3 * sms  # 3 x 640 threads fill an SM's 2048 thread slots
    base = wall(lambda: hold(blocks, 50), reps=5)
    iters = max(1, int(50 * 8.0 / base))
    hold_ms = wall(lambda: hold(blocks, iters), reps=5)
    print(f"{sms} SMs; hold: {blocks} blocks x {iters} rounds = {hold_ms:.2f} ms")
    for name, fn in (("28.3 MB copy", copy_big), ("4-byte copy", copy_small)):
        alone = wall(fn)
        # Under the hold: when does the copy's event fire, measured from the launch of the hold?
        best_done, best_all = 1e9, 1e9
        for _ in range(8):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            hold(blocks, iters)
            # let the hold blocks become resident before the copy is issued
            time.sleep(0.001)
            t1 = time.perf_counter()
            fn()
            side.synchronize()
            t2 = time.perf_counter()
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            best_done = min(best_done, (t2 - t1) * 1e3)
            best_all = min(best_all, (t3 - t0) * 1e3)
        print(f"{name}: alone {alone * 1e3:.0f} us | issued 1 ms into the hold: done after {best_done * 1e3:.0f} us "
              f"(hold ends at {best_all:.2f} ms)")
    gbs = (W13 + W2) / 1e9 / (wall(copy_big) / 1e3)
    print(f"28.3 MB copy alone: {gbs:.0f} GB/s")
