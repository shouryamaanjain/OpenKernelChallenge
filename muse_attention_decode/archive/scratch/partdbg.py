import sys, importlib.util, torch, math
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
G = int(sys.argv[2])
data = ref.generate_input(batch=2, ctx=6000, heads="tp8", layer="full", q_len=8, seed=5, page=64, device="cuda")
out = impl.kernel_fn(data); torch.cuda.synchronize()
bufs = list(impl._bufs.values())[0]
gpart = bufs[0].view(-1, 128, 68)
cfg = data["config"]; s_l = data["seq_lens"].tolist(); L = 8
T = sum(x + L for x in s_l); P = [0, s_l[0] + L, T]
# reference partials: q normalized, fp8 roundtrip as kernel does (approx: use bf16 q), scores over key ranges
q_in, k_in, v_in, gate = ref.split_qkv(data)
qn = ref._rms(q_in) * cfg["qk_scale_factor"]
kn = ref._rms(k_in)
k_new = ref._quant(kn, data["k_scale"]); v_new = ref._quant(v_in, data["v_scale"])
kf = data["k_cache"].view(-1, 2, 64); vf = data["v_cache"].view(-1, 2, 64)
def part_ref(b, k0, k1):
    s = s_l[b]
    pos = torch.arange(s, device="cuda")
    rows = data["page_table"][b].long()[pos // 64] * 64 + pos % 64
    keys = torch.cat([ref._dequant(kf[rows], data["k_scale"]), ref._dequant(k_new[b], data["k_scale"])])
    vals = torch.cat([ref._dequant(vf[rows], data["v_scale"]), ref._dequant(v_new[b], data["v_scale"])])
    res = []
    for j in range(L):
        kk = torch.arange(k0, k1, device="cuda"); kk = kk[kk <= s + j]
        if len(kk) == 0: res.append(None); continue
        att = torch.einsum("kgd,tkd->kgt", qn[b, j].view(2, 8, 64), keys[kk]) * cfg["sm_scale"]
        p = att.softmax(-1)
        res.append(torch.einsum("kgt,tkd->kgd", p, vals[kk]).reshape(16, 64))
    return res
for b in range(2):
    fb = ((P[b] + 1) * G - 1) // T; lb = (P[b + 1] * G - 1) // T
    pre = 0
    for bb in range(b):
        pre += ((P[bb + 1] * G - 1) // T) - (((P[bb] + 1) * G - 1) // T) + 1
    for gi in range(fb, lb + 1):
        r0 = gi * T // G; r1 = (gi + 1) * T // G
        k0 = max(r0, P[b]) - P[b]; k1 = min(r1, P[b + 1]) - P[b]
        slot = pre + gi - fb
        pr = part_ref(b, k0, k1)
        gp = gpart[slot]
        errs = []
        for j in range(L):
            if pr[j] is None: errs.append("  -  "); continue
            o = gp[j * 16:(j + 1) * 16, :64] / gp[j * 16:(j + 1) * 16, 65:66]
            e = ((o - pr[j]).norm() / pr[j].norm()).item()
            errs.append(f"{e:.3f}")
        print(f"b{b} part {gi - fb} slot {slot} keys [{k0},{k1}) tok errs {errs}  m0 {gp[0,64].item():.2f} l0 {gp[0,65].item():.3g}")
