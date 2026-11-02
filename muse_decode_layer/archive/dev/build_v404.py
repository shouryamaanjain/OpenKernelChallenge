"""v404 = v403 + QLF: q_len not in {1, 8} (no tuned attention kernel) runs a generic, graph-safe torch attention with the
reference's math (per-head RMS, RoPE, FP8 KV written at the block's slots, masked softmax, per-head RMS, sigmoid gate)
instead of mis-launching the L = 1 kernels. Scored / tested shapes (q_len 1 / 8) are unaffected.
usage: python dev/build_v404.py sub_v403.py sub_v404.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, "    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok:\n",
        "    if L not in (1, 8):\n        _attn_fb(data, qkv_bf, cfg, og)\n"
        "    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok:\n")
s = rep(s, "\ndef kernel_fn(data, st):\n", '''
def _attn_fb(data, qkv, cfg, og):
    B, L, ps, w, th = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"], cfg["rope_theta"]
    dev, u8, f8 = qkv.device, torch.uint8, torch.float8_e4m3fn
    q, k, v, g = qkv.float().split([1024, 128, 128, 1024], -1)
    qp = data["seq_lens"].long()[:, None] + torch.arange(L, device=dev)
    rms = lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5)
    q, k, v = rms(q.reshape(B, L, 16, 64)), rms(k.reshape(B, L, 2, 64)), v.reshape(B, L, 2, 64)
    if th:
        a = qp.float()[..., None, None] * (1.0 / th ** (torch.arange(0, 64, 2, device=dev).float() / 64))
        c, s_ = a.cos(), a.sin()
        rot = lambda t: torch.stack([t[..., 0::2] * c - t[..., 1::2] * s_, t[..., 0::2] * s_ + t[..., 1::2] * c], -1).flatten(-2)
        q, k = rot(q), rot(k)
    q = (q * cfg["qk_scale_factor"]).to(torch.bfloat16).float()
    ks, vs = data["k_scale"].float(), data["v_scale"].float()
    kc, vc = data["k_cache"].view(u8).view(-1, 2, 64), data["v_cache"].view(u8).view(-1, 2, 64)
    pt = data["page_table"].long()
    slot = torch.gather(pt, 1, qp // ps) * ps + qp % ps
    kc[slot.reshape(-1)] = (k / ks).to(f8).view(u8).reshape(-1, 2, 64)
    vc[slot.reshape(-1)] = (v / vs).to(f8).view(u8).reshape(-1, 2, 64)
    kp = torch.arange(pt.shape[1] * ps, device=dev)
    out = []
    for b in range(B):
        rows = pt[b, kp // ps] * ps + kp % ps
        K, V = kc[rows].view(f8).float() * ks, vc[rows].view(f8).float() * vs
        vis = kp[None, :] <= qp[b][:, None]
        if w:
            vis = vis & (kp[None, :] > qp[b][:, None] - w)
        att = torch.einsum("lhgd,phd->lhgp", q[b].view(L, 2, 8, 64), K) * cfg["sm_scale"]
        att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
        out.append(torch.einsum("lhgp,phd->lhgd", att, V).reshape(L, 16, 64))
    og.copy_((rms(torch.stack(out)).reshape(-1, 1024) * torch.sigmoid(g)).to(og.dtype))


def kernel_fn(data, st):
''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
