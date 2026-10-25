import sys, torch, math
sys.path.insert(0, "/work/muse_decode_layer/dev"); sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from attn_dev import mod
from run import load_module, gen
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
B = int(sys.argv[1]); G = int(sys.argv[2])
case = dict(batch=B, ctx=80000, layer="full", page=1, spread="agentic", dist="soft")
d = ref.generate_input(**case, seed=7, device="cuda")
cfg = d["config"]; T = cfg["tokens"]
q8 = (torch.randn(T, 16, 64, device="cuda")).to(torch.float8_e4m3fn)
part_o = torch.empty(B * G * 16 * 64, device="cuda"); part_ml = torch.empty(B * G * 16 * 2, device="cuda")
m = mod()
sl2 = 0.125 * 5.473 * math.log2(math.e)
for _ in range(3):
    m.attn_decode(q8, d["k_cache"], d["v_cache"], d["page_table"], d["seq_lens"], d["k_scale"], d["v_scale"], part_o, part_ml, 1, 0, G, sl2)
torch.cuda.synchronize()
