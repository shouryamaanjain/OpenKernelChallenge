"""routing (busiest 32-expert range) of the A/B probe's synthetic inputs vs generate_input, same weights/router"""
import sys, math, importlib.util, json
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_v161.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
st = L.prepare(w)
def counts(ids):
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    ls = 32 * int(pairs.argmax())
    loc = ids[(ids >= ls) & (ids < ls + 32)] - ls
    c = sorted([x for x in torch.bincount(loc.long(), minlength=32).tolist() if x], reverse=True)
    return f"routes {sum(c):3d} E {len(c):2d} {c}"
gen = torch.Generator(device=dev).manual_seed(4321)
mean = torch.randn(8192, generator=gen, device=dev); mean = mean / mean.norm() * 8192 ** 0.5
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
for (lname, Bt, L_) in [("decode 16", 16, 1), ("decode 32", 32, 1), ("verify 1", 1, 8)]:
    T = Bt * L_
    # judge-like
    c = [x for x in cases if x["load"] == lname and x["layer"] == "sliding"][0]
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    inp = ref.generate_input(**cc, local_start=0)
    h = ref.ref_front(inp, w)["h"]
    ids = ref.route(h, w)[1].topk(8, dim=-1).indices
    print(lname, "judge-like:", counts(ids))
    # probe-like: stream = 0.7 mean + 0.7 randn, attn input rmsnorm(stream) -> use the reference front on such inputs
    inp2 = dict(inp)
    _gb = torch.Generator().manual_seed(5354)
    mean2 = torch.randn((8192,), generator=_gb).to(dev); shared = torch.randn((4, 8192), generator=_gb).to(dev)
    coef = torch.randn((T, 4), generator=gen, device=dev)
    scl = torch.ones((Bt, L_, 1), device=dev)
    if 1 < L_ <= 8: scl[:, 1:] = 0.6
    scl = scl.reshape(T, 1)
    stream = scl * (0.7 * mean2 + math.sqrt(0.9 / 4) * coef @ shared) + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev)
    inp2["stream"] = stream
    inp2["attn_input"] = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    h2 = ref.ref_front(inp2, w)["h"]
    ids2 = ref.route(h2, w)[1].topk(8, dim=-1).indices
    print(lname, "probe-like:", counts(ids2))
    print("   judge input stream stats: mean-norm", float(inp["stream"].mean(0).norm()), "row rms", float(inp["stream"].pow(2).mean().sqrt()))
