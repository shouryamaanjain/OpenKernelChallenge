import sys, json, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
from run import load_module, gen
import moe_dev2, moe_wg
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
m = moe_wg.mod()
w13p = moe_dev2.pack_experts(w["w13"], w["w13_sf"], True)
gs13 = (w["w13_gs"].float() * 128.0).contiguous()
c = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"][int(sys.argv[1])]
d = gen(ref, c, w, seed=c["seed"])
f = ref.ref_front(d, w)
T = d["config"]["tokens"]
ids = f["biased"].topk(8, dim=-1).indices.to(torch.int32).contiguous()
x = (ref._rms(f["h"] @ w["pooler"].float().T) * (1 + w["pre_expert_norm"].float())).to(torch.bfloat16)
ls = d["local_start"]
items = torch.zeros(4 * (2 + 4 * 96 + 1), dtype=torch.int32, device="cuda")
inv = torch.full((T * 8,), -1, dtype=torch.int32, device="cuda")
counters = torch.zeros(4, dtype=torch.int32, device="cuda")
xs = torch.empty(T * 8, 4096, dtype=torch.bfloat16, device="cuda")
inter_s = torch.empty(T * 8, 4096, dtype=torch.bfloat16, device="cuda")
for _ in range(3):
    m.moe_wg_prep(ids, ls, items, inv, counters, 0)
    m.moe_wg_gather(x, inv, xs)
    m.moe_wg(w13p, gs13, xs, inter_s, items, counters[0:2], 1)
torch.cuda.synchronize()
