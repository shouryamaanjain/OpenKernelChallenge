"""Run one scored-like case through a layer file (judge-like router seed) a few times; meant to be wrapped by ncu to
read the XMOE kernel's DRAM bytes. usage: python dev/ncu_xmoe.py FILE LOAD LAYER [iters] [seed_offset]"""
import sys, os, json, importlib.util, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module  # noqa
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
f, load, layer = sys.argv[1], sys.argv[2], sys.argv[3]
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 3
soff = int(sys.argv[5]) if len(sys.argv) > 5 else 0
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
c = [c for c in cases if c["load"] == load and c["layer"] == layer][0]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("sub", f); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
st = sub.prepare(w)
kw = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats", "seed")}
d = ref.generate_input(**kw, seed=c["seed"] + 1000 * soff)
h = ref.ref_front(d, w)["h"]
ids = ref.route(h, w)[1].topk(ref.TOP_K, dim=-1).indices
ls = 32 * int(torch.bincount((ids // 32).flatten(), minlength=8).argmax())
d["local_start"].fill_(ls)
loc = ids[(ids >= ls) & (ids < ls + 32)] - ls
cnt = torch.bincount(loc.flatten(), minlength=32)
nz = sorted([int(x) for x in cnt[cnt > 0].tolist()], reverse=True)
print(f"case {load} {layer}: E={len(nz)} routes={int(cnt.sum())} counts={nz}", flush=True)
torch.cuda.synchronize()
for _ in range(iters):
    out = sub.kernel_fn(d, st)
torch.cuda.synchronize()
print("done", flush=True)
