import sys, torch, importlib
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
sub = load_module(sys.argv[1], "sub")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
case = dict(batch=4, ctx=6000, layer="sliding", q_len=8, dist="soft")
case = {**case, **ref.case_fields({**case, "seed": 5}, w)}
d = ref.generate_input(**case, seed=5, device="cuda")
cfg = d["config"]; T = cfg["tokens"]
def rel(a, b): return float((a.float() - b.float()).norm() / b.float().norm())
# reference pieces
x = d["attn_input"].float()
qkv_ref = x @ w["qkv_gate"].float().T
ext = sub._load()
qkv = torch.zeros(T, 2304, device="cuda")
ext.gemv(st["qkv_p"], d["attn_input"], qkv, qkv, 2304, 2304, 1)
print("qkv", rel(qkv, qkv_ref))
# attention output (reference with bf16 queries)
import copy
d2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
o_ref, k_new, v_new = ref._attention(d2, x, w)
d3 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
o_ref8, _, _ = ref._attention(d3, x, w, torch.float8_e4m3fn)
print("attn ref bf16 vs fp8 q", rel(o_ref8, o_ref))
# my attention path
d4 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
q8 = torch.empty((T, 16, 64), device="cuda", dtype=torch.float8_e4m3fn)
ext.qk_prep(qkv, d4["positions"], d4["cache_loc"], st["inv_freq"], d4["k_scale"], d4["v_scale"], q8, d4["k_cache"], d4["v_cache"], 1 if cfg["rope_theta"] else 0)
# compare q8 with reference normalized+roped q
q, k, v, g = qkv_ref.split([1024, 128, 128, 1024], dim=-1)
pos = d["positions"]
qn = ref._rms(q.view(-1, 16, 64)); kn = ref._rms(k.view(-1, 2, 64))
if cfg["rope_theta"]:
    qn, kn = ref._rope(qn, pos, cfg["rope_theta"]), ref._rope(kn, pos, cfg["rope_theta"])
print("q8 vs ref q", rel(q8.float(), qn))
kc = d4["k_cache"].view(-1, 2, 64)[d["cache_loc"]].float()
print("k cache vs ref k", rel(kc, kn), " vs ref k_new", rel(kc, k_new.view(-1, 2, 64).float()))
vc = d4["v_cache"].view(-1, 2, 64)[d["cache_loc"]].float()
print("v cache vs ref v", rel(vc, v_new.view(-1, 2, 64).float()))
from sgl_kernel.flash_attn import flash_attn_with_kvcache
window = cfg["window"]
out = flash_attn_with_kvcache(q=q8, k_cache=d4["k_cache"], v_cache=d4["v_cache"], page_table=d4["page_table"],
        cache_seqlens=d4["cache_seqlens"], cu_seqlens_q=d4["cu_seqlens_q"], max_seqlen_q=cfg["q_len"],
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=d4["scheduler_metadata"])
if isinstance(out, tuple): out = out[0]
og = torch.empty((T, 1024), device="cuda", dtype=torch.bfloat16)
ext.norm_gate(out.reshape(T, 16, 64), qkv, og)
print("gated attn out vs ref (bf16 q)", rel(og, o_ref), " vs ref fp8 q", rel(og, o_ref8))
