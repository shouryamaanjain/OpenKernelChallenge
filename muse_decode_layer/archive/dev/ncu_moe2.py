import sys, json, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module, gen
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
sub = load_module("/work/muse_decode_layer/sub_v3.py", "sub")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
ext = sub._load()
c = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"][int(sys.argv[1])]
d = gen(ref, c, w, seed=c["seed"])
f = ref.ref_front(d, w)
T = d["config"]["tokens"]
ids = f["biased"].topk(8, dim=-1).indices.to(torch.int32).contiguous()
p = (f["h"] @ w["pooler"].float().T).contiguous()
pn = torch.empty((T, 4096), device="cuda", dtype=torch.bfloat16)
ext.prenorm_expert(p, st["g_preexp"], pn)
h13 = torch.zeros((T * 8, 8192), device="cuda")
for _ in range(3):
    ext.moe_up(st["w13p"], st["gs13"], pn, ids, d["local_start"], h13)
torch.cuda.synchronize()
