# Numerics simulation: output error of different P (softmax numerator) quantizations vs the FP32 reference.
# Variants: e4m3 = proper e4m3 rounding of 2^x (current kernels); schr = log-linear e4m3 bits round(8(x+7)) clamped.
import sys, json, importlib.util, torch, math
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
import checks
F8 = torch.float8_e4m3fn

def e4m3_from_bits(b):
    return b.to(torch.uint8).view(F8).float()

def p_variant(x, kind):
    # x = log2-domain value relative to max + OFFSET (<= 8)
    if kind == "exact":
        return torch.exp2(x)
    if kind == "e4m3":
        return torch.exp2(x).clamp(max=448).to(F8).float()
    if kind == "schr":
        b = torch.round(8 * (x + 7)).clamp(0, 126)
        return e4m3_from_bits(b)
    if kind == "schr_sub":   # log-linear for normals, proper e4m3 for the subnormal range
        b = torch.round(8 * (x + 7))
        v = e4m3_from_bits(b.clamp(0, 126))
        sub = torch.exp2(x).clamp(max=448).to(F8).float()
        return torch.where(b < 8, sub, v)
    if kind == "schr_q":   # log-linear with quadratic mantissa correction (proper-ish rounding)
        n = torch.floor(x); f = x - n
        h = -2.77 * f * (1 - f)
        b = torch.round(8 * (x + 7) + h).clamp(0, 126)
        return e4m3_from_bits(b)
    raise ValueError(kind)

def sim(data, kinds, offset=8.0):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    q_in, k_in, v_in, gate = ref.split_qkv(data)
    pos = data["seq_lens"].long()[:, None] + torch.arange(length, device=q_in.device)
    q = ref._rms(q_in)
    k = ref._rms(k_in)
    if cfg["rope_theta"]:
        q, k = ref._rope(q, pos, cfg["rope_theta"]), ref._rope(k, pos, cfg["rope_theta"])
    q8 = q.to(F8).float()                      # normalized query rounded to e4m3 (before qk_scale)
    ks, vs = data["k_scale"], data["v_scale"]
    k_new, v_new = ref._quant(k, ks), ref._quant(v_in, vs)
    k_flat = data["k_cache"].view(-1, hkv, 64)
    v_flat = data["v_cache"].view(-1, hkv, 64)
    group = hq // hkv
    cs = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    outs = {kd: torch.empty((batch, length, hq, 64), device=q.device) for kd in kinds}
    for b in range(batch):
        seq = int(data["seq_lens"][b])
        size = cfg["page_size"]
        past = torch.arange(seq, device=q.device)
        rows = data["page_table"][b].long()[past // size] * size + past % size
        keys = torch.cat([ref._dequant(k_flat[rows], ks), ref._dequant(k_new[b], ks)])
        vals = torch.cat([ref._dequant(v_flat[rows], vs), ref._dequant(v_new[b], vs)])
        for j in range(length):
            p = seq + j
            start = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            kb, vb = keys[start:p + 1], vals[start:p + 1]
            s = torch.einsum("kgd,tkd->kgt", q8[b, j].view(hkv, group, 64), kb) * cs   # log2 units
            m = s.amax(-1, keepdim=True)
            x = s - m + offset
            for kd in kinds:
                if kd.startswith("f16s"):
                    ksf = float(ks) if torch.is_tensor(ks) else ks
                    kraw = kb / ksf
                    qv = q8[b, j].view(hkv, group, 64)
                    s1 = torch.einsum("kgd,tkd->kgt", qv[..., :32], kraw[..., :32]).half()
                    sh = (s1.float() + torch.einsum("kgd,tkd->kgt", qv[..., 32:], kraw[..., 32:])).half()
                    csr = cs * ksf
                    a = torch.tensor(8.0 * csr).half()
                    mh = sh.amax(-1, keepdim=True)
                    R = torch.ceil(8.0 * csr * mh.float())
                    c = 1536.0 + 8.0 * (offset + 7.0) - R
                    t = (sh.double() * a.double() + c.double()).half().float()
                    bits = (t - 1536.0).clamp(0, 126)
                    P = e4m3_from_bits(bits)
                    if kd == "f16s_sub":
                        P = torch.where(bits < 8, torch.exp2(x).clamp(max=448).to(F8).float(), P)
                else:
                    P = p_variant(x, kd)
                o = torch.einsum("kgt,tkd->kgd", P, vb) / P.sum(-1, keepdim=True)
                outs[kd][b, j] = o.reshape(hq, 64)
    res = {}
    for kd in kinds:
        o = ref._rms(outs[kd]) * torch.sigmoid(gate.float()).view(batch, length, hq, 64)
        res[kd] = o.reshape(batch, length, hq * 64)
    return res

cases = json.load(open("/work/muse_attention_decode/cases.json"))
sel = sys.argv[1] if len(sys.argv) > 1 else "tests"
kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["exact", "e4m3", "schr", "schr_sub", "schr_q"]
lst = cases[sel] if sel in ("tests", "benchmarks") else [cases["tests"][int(i)] for i in sel.split(":")[1].split(",")]
for i, c in enumerate(lst):
    c = {k: v for k, v in c.items() if k not in ("load", "weight")}
    seed = c.pop("seed", 1234 + i)
    data = ref.generate_input(**c, seed=seed, device="cuda")
    rout, _, _ = ref.ref_kernel(data, query_dtype=torch.float32)
    r8, _, _ = ref.ref_kernel(data, query_dtype=F8)
    e8 = checks.relative_l2(r8, rout)
    bound = checks.query_precision_bound(e8, ref.FP8_QUERY_FACTOR, ref.FP8_QUERY_FLOOR, ref.REL_L2_TOL, ref.FP8_QUERY_SLACK)
    res = sim(data, kinds)
    line = f"{i:2d} bound {bound:.4f} (e8 {e8:.4f}) |"
    for kd in kinds:
        ok, msg = checks.compare(res[kd].to(torch.bfloat16), rout.to(torch.bfloat16), bound)
        err = checks.relative_l2(res[kd], rout)
        rows = (res[kd] - rout).reshape(-1, 64).norm(dim=-1)
        rr = rout.reshape(-1, 64).norm(dim=-1)
        worst = float((rows / torch.maximum(rr, 0.1 * rr.mean())).max())
        line += f" {kd} {err:.4f}/{worst/5:.4f}{'' if ok else '!'}"
    print(line, c, flush=True)
