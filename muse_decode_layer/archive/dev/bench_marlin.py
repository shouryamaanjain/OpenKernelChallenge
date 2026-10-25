import sys, json, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module, gen
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
sub = load_module("/work/muse_decode_layer/sub_v3.py", "sub")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=20):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
z0 = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z0.add_(1))
for idx in (8, 9, 10, 11, 4, 5):
    c = cases[idx]
    d = gen(ref, c, w, seed=c["seed"])
    f = ref.ref_front(d, w)
    T = d["config"]["tokens"]
    ids = f["biased"].topk(8, dim=-1).indices.to(torch.int32)
    picked = f["scores"].gather(1, ids.long())
    wts = (picked / picked.sum(-1, keepdim=True)).float()
    p = f["h"] @ w["pooler"].float().T
    pn = (ref._rms(p) * (1 + w["pre_expert_norm"].float())).to(torch.bfloat16)
    local = (ids - d["local_start"]) % 256
    t_m = graph_time(lambda: sub._marlin_experts(pn, wts, local, st["marlin"], st["post_w"])) - fixed
    nexp = int(((local < 32).any(0) if False else torch.unique(local[local < 32]).numel()))
    mb = nexp * 28.3
    print(f"{c['load']:10s} {c['layer']:8s} T={T} experts={nexp} marlin {t_m:7.1f} us  ({mb:.0f} MB -> {mb / t_m:.2f} TB/s)", flush=True)

print("--- custom MoE (T<=32) on the same routings ---")
ext = sub._load()
for idx in (0, 1, 2, 3, 4, 5, 6, 7):
    c = cases[idx]
    d = gen(ref, c, w, seed=c["seed"])
    f = ref.ref_front(d, w)
    T = d["config"]["tokens"]
    ids = f["biased"].topk(8, dim=-1).indices.to(torch.int32).contiguous()
    picked = f["scores"].gather(1, ids.long())
    wts = (picked / picked.sum(-1, keepdim=True)).float().contiguous()
    p = (f["h"] @ w["pooler"].float().T).contiguous()
    pn = torch.empty((T, 4096), device="cuda", dtype=torch.bfloat16)
    ext.prenorm_expert(p, st["g_preexp"], pn)
    ls = d["local_start"]
    h13 = torch.zeros((T * 8, 8192), device="cuda"); y = torch.zeros((T * 8, 4096), device="cuda")
    inter = torch.empty((T * 8, 4096), device="cuda", dtype=torch.bfloat16)
    moe = torch.empty((T, 4096), device="cuda", dtype=torch.bfloat16)
    t_up = graph_time(lambda: ext.moe_up(st["w13p"], st["gs13"], pn, ids, ls, h13)) - fixed
    t_dn = graph_time(lambda: ext.moe_down(st["w2p"], st["gs2"], inter, ids, ls, y)) - fixed
    def allm():
        h13.zero_(); y.zero_()
        ext.moe_up(st["w13p"], st["gs13"], pn, ids, ls, h13)
        ext.silu_mul(h13, ids, ls, inter)
        ext.moe_down(st["w2p"], st["gs2"], inter, ids, ls, y)
        ext.moe_finalize(y, ids, wts, ls, st["post_w32"], moe)
    t_all = graph_time(allm) - fixed
    local = (ids - ls) % 256
    nexp = torch.unique(local[local < 32]).numel()
    t_m = graph_time(lambda: sub._marlin_experts(pn, wts, local, st["marlin"], st["post_w"])) - fixed
    print(f"{c['load']:10s} {c['layer']:8s} T={T} experts={nexp} up {t_up:6.1f} down {t_dn:6.1f} all {t_all:6.1f} us ({nexp * 28.3 / (t_up + t_dn):.2f} TB/s gemvs) | marlin {t_m:6.1f}", flush=True)
