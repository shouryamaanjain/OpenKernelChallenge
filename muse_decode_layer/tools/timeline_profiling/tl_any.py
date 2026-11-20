"""Per-kernel timeline of one arbitrary shape (judge-style inputs as dev/nearby.py): python dev/tl_any.py layer.py bs:layer:q_len[,...]
Prints each kernel's median start / end (us after the first kernel) over 12 cold-L2 graph replays, plus routes."""
import os, sys, statistics, importlib.util, fcntl, collections
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
from torch.profiler import profile, ProfilerActivity
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
for bs, layer, ql in [tuple(x.split(":")) for x in sys.argv[2].split(",")]:
    case = {"batch": int(bs), "ctx": 80000, "layer": layer, "page": 1, "dist": "soft", "q_len": int(ql)}
    if int(bs) > 1:
        case["spread"] = "agentic"
    data = H.gen(ref, case, w, 12345)
    g, out = H.capture(lambda d: L.kernel_fn(d, st), data)
    ids = out[2] if isinstance(out, (tuple, list)) and len(out) > 2 else None
    for _ in range(3):
        flush.sum(); g.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(12):
            flush.sum(); g.replay()
        torch.cuda.synchronize()
    evs = sorted([e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA], key=lambda e: e.time_range.start)
    reps, cur, seen = [], [], False
    for e in evs:
        if "reduce_kernel" in e.name and (e.time_range.end - e.time_range.start) > 20:
            if cur and seen: reps.append(cur)
            cur = []; seen = True; continue
        cur.append(e)
    if cur and seen: reps.append(cur)
    n = collections.Counter(len(r) for r in reps).most_common(1)[0][0]
    rr = [r for r in reps if len(r) == n]
    parts, prev = [], 0.0
    for i in range(n):
        s0 = statistics.median(r[i].time_range.start - r[0].time_range.start for r in rr)
        en = statistics.median(r[i].time_range.end - r[0].time_range.start for r in rr)
        nm = rr[0][i].name.replace("void ", "").split("(")[0].split("<")[0][:14]
        parts.append(f"{nm} {s0:.1f}/{en:.1f} (+{en - prev:.1f})"); prev = max(prev, en)
    print(f"TLA bs{bs} {layer} q{ql}: " + " | ".join(parts), flush=True)
