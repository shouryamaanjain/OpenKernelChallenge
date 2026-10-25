import sys, torch
sys.path.insert(0, "/work/muse_decode_layer/dev"); sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from moe_dev import mod, pack_experts
from run import load_module
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
m = mod()
w13p = pack_experts(w["w13"], w["w13_sf"], True)
gs13 = (w["w13_gs"].float() * 128.0).contiguous()
T = int(sys.argv[1])
torch.manual_seed(0)
x = torch.randn(T, 4096, device="cuda").to(torch.bfloat16)
logits = torch.randn(T, 256, device="cuda"); logits[:, :32] += torch.linspace(2.0, -1.0, 32, device="cuda")
ids = logits.topk(8, dim=-1).indices.to(torch.int32)
ls = torch.zeros(1, dtype=torch.int32, device="cuda")
h13 = torch.zeros(T * 8, 8192, device="cuda")
for _ in range(3):
    m.moe_up(w13p, gs13, x, ids, ls, h13)
torch.cuda.synchronize()
