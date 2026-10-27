# Replay time (minus a trivial graph) and in-kernel timeline span, for the skeleton and the stamped real kernel.
import sys, json, importlib.util, statistics, torch
sys.path.insert(0, "/work/muse_attention_decode")
sys.argv = [sys.argv[0]]
exec(open("/work/muse_attention_decode/scratch/skel/skel1tl.py").read().split("ph = torch.zeros(256 * 16")[0])
ph = torch.zeros(256 * 16, dtype=torch.int64, device="cuda")
spec = importlib.util.spec_from_file_location("impl", "/work/muse_attention_decode/scratch/tl/sub_v221tl1.py")
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
impl.kernel_fn(data); torch.cuda.synchronize()
c = (16, 16, 512, 2048, 2, 512)
g_sk = graph(lambda: mod.run(data["seq_lens"], data["page_table"], kc, vc, data["qkv"], out, *c, ph))
g_rk = graph(lambda: impl.kernel_fn(data))
res = {"skel": ([], []), "real": ([], [])}
for rep in range(60):
    for name, g, P, w in (("skel", g_sk, ph, 16), ("real", g_rk, impl.PH, 64)):
        flush.sum(); P.zero_(); torch.cuda.synchronize()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        Q = P.view(-1, w).cpu().double(); Q = Q[Q[:, 0] > 0]
        span = (Q.max() - Q[:, 0].min()).item() / 1e3
        res[name][0].append(a.elapsed_time(b) * 1e3); res[name][1].append(span)
    flush.sum(); torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
    a.record(); gb.replay(); b.record(); torch.cuda.synchronize()
    res.setdefault("triv", ([], []))[0].append(a.elapsed_time(b) * 1e3)
tb = statistics.median(res["triv"][0])
for name in ("skel", "real"):
    print(f"{name}: replay {statistics.median(res[name][0]):.2f} us (minus trivial {statistics.median(res[name][0]) - tb:.2f}), in-kernel span p50 {statistics.median(res[name][1]):.2f} us")
print("trivial replay", tb)
