# standalone v8 gemv (qkv, T=1) under the same graph+flush timing, for comparison with the megakernel phase A
import sys, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module, flush_l2
v8 = load_module("/work/muse_decode_layer/sub_v8.py", "v8")
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
ext = v8._load()
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
qkv_p = v8._pack(w["qkv_gate"].contiguous())
for T in (1, 8, 32):
    x = torch.randn(T, 8192, device="cuda").to(torch.bfloat16)
    out = torch.zeros(T, 2304, device="cuda")
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        for _ in range(2):
            out.zero_(); ext.gemv(qkv_p, x, out, out, 2304, 2304, 1)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            out.zero_(); ext.gemv(qkv_p, x, out, out, 2304, 2304, 1)
    ts = []
    for _ in range(30):
        flush_l2(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    print(f"T={T} standalone gemv (memset+gemv) replay median {ts[15]:.1f} us")
