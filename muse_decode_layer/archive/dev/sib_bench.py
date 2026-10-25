"""Time the sibling moe kernel (dev/sib_moe.py) on the layer's judge-like routing per benchmark case."""
import sys, json, importlib.util, torch, statistics, fcntl, os
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
path = sys.argv[1] if len(sys.argv) > 1 else '/work/muse_decode_layer/dev/sib_moe.py'
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
cases = json.load(open('/work/muse_decode_layer/cases.json'))['benchmarks']
idxs = [int(i) for i in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(len(cases))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=RS)
wm = {k: w[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
wm["post_norm_w"] = w["post_expert_norm"]
st = sub.prepare(wm)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
x = torch.zeros(1, device='cuda'); g0 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g0): x.add_(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def timeg(g, reps=25):
    ts = []
    for _ in range(reps):
        flush.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
fixed = timeg(g0, 50)
for i in idxs:
    c = cases[i]
    ls = ref.case_fields(c, w)["local_start"]
    d = ref.generate_input(**{**c, "local_start": ls})
    f = ref.ref_front(d, w)
    ids = f["biased"].topk(8, dim=-1).indices
    picked = f["scores"].gather(1, ids)
    tw = (picked / (picked.sum(-1, keepdim=True) + ref.ROUTE_EPS) * ref.ROUTE_SCALE).float().contiguous()
    p = f["h"] @ w["pooler"].float().T
    p = (ref._rms(p) * (1.0 + w["pre_expert_norm"].float())).to(torch.bfloat16).contiguous()
    T = p.shape[0]
    cfg = {"bs": T, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": ls, "local_count": 32, "top_k": 8, "sharding": "ep8"}
    dm = {"hidden_states": p, "topk_ids": ids.to(torch.int32).contiguous(), "topk_weights": tw, "config": cfg}
    out = sub.kernel_fn(dm, st); torch.cuda.synchronize()
    # reference MoE output
    local = (ids.long() - ls) % 256
    refo = ref._experts(p.float(), local, tw, w)
    err = ((out.float() - refo).norm() / refo.norm()).item()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): sub.kernel_fn(dm, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): o2 = sub.kernel_fn(dm, st)
    med = timeg(g) - fixed
    loc = local[local < 32]; cnt = torch.bincount(loc.flatten(), minlength=32)
    print(f"case {i:2d} T={T:4d} {c['layer']:8s} experts {int((cnt>0).sum()):2d} routes {loc.numel():3d} max {int(cnt.max()):3d} | {med:7.1f} us | err {err:.2e}", flush=True)
fcntl.flock(lk, fcntl.LOCK_UN)
