"""SM clock / power / throttle reasons (NVML) while one replica config runs back to back for ~3 s. Caller holds the lock."""
import os, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(HERE, "build"))
sys.path.insert(0, HERE)
import pynvml as nv
import torch
import stagerep3 as R

nv.nvmlInit()
h = nv.nvmlDeviceGetHandleByIndex(0)
for s in sys.argv[1:]:
    c = R.full_cfg(R.parse_cfg(s))
    m = R.mod(c)
    out = torch.zeros(264, dtype=torch.int64, device="cuda")
    sink = torch.zeros(1024, device="cuda")
    gw, gx = R.buffers(512, c)
    m.run(512, out, sink, 132, gw, gx)
    torch.cuda.synchronize()
    samples, stop = [], [False]

    def poll():
        while not stop[0]:
            samples.append((nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM), nv.nvmlDeviceGetPowerUsage(h) / 1000,
                            nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
            time.sleep(0.05)

    t = threading.Thread(target=poll)
    t.start()
    t0 = time.time()
    n = 0
    while time.time() - t0 < 3.0:
        for _ in range(20):
            m.run(512, out, sink, 132, gw, gx)
        torch.cuda.synchronize()
        n += 20
    stop[0] = True
    t.join()
    o = out.view(132, 2).double()
    cyc, ns = o[:, 0].median().item() / 512, o[:, 1].median().item() / 512
    sm = sorted(x[0] for x in samples[5:])
    pw = sorted(x[1] for x in samples[5:])
    rs = sorted(set(x[2] for x in samples[5:]))
    print(f"{s:45s} {n} launches: cyc/stage {cyc:.1f} ns/stage {ns:.1f} -> {cyc / ns:.3f} GHz; NVML SM clock "
          f"median {sm[len(sm) // 2]} [{sm[0]}-{sm[-1]}] MHz, power median {pw[len(pw) // 2]:.0f} W [{pw[0]:.0f}-{pw[-1]:.0f}], "
          f"throttle reasons {[hex(r) for r in rs]}", flush=True)
