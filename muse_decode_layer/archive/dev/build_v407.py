"""v407 QLA: q_len not in {1, 8} (e.g. a 4-token draft) on A7 instead of the Python fallback. The block's B x L
query rows become B * L pseudo-sequences of q_len 1: row (b, j) attends at position seq_b + j through sequence b's
page-table row (repeated), so its keys are the cache plus the block's earlier rows. Those rows' K / V are written to
the cache first (_attn_fb's QK-norm / RoPE / FP8 code), so every pseudo-sequence sees them; A7 then writes each row's
own entry again (same slot, same value up to rounding). Gated: _QLA, B * L <= 512, A7 built; else _attn_fb.
usage: python3 dev/build_v407.py src.py out.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:80], n)
    s = s.replace(old, new)


rp("""    q = (q * cfg["qk_scale_factor"]).to(torch.bfloat16).float()
    ks, vs = data["k_scale"].float(), data["v_scale"].float()
    kc, vc = data["k_cache"].view(u8).view(-1, 2, 64), data["v_cache"].view(u8).view(-1, 2, 64)
    pt = data["page_table"].long()
    slot = torch.gather(pt, 1, qp // ps) * ps + qp % ps
    kc[slot.reshape(-1)] = (k / ks).to(f8).view(u8).reshape(-1, 2, 64)
    vc[slot.reshape(-1)] = (v / vs).to(f8).view(u8).reshape(-1, 2, 64)
""", """    q = (q * cfg["qk_scale_factor"]).to(torch.bfloat16).float()
    ks, vs = data["k_scale"].float(), data["v_scale"].float()
    kc, vc = data["k_cache"].view(u8).view(-1, 2, 64), data["v_cache"].view(u8).view(-1, 2, 64)
    pt = data["page_table"].long()
    slot = torch.gather(pt, 1, qp // ps) * ps + qp % ps
    kc[slot.reshape(-1)] = (k / ks).to(f8).view(u8).reshape(-1, 2, 64)
    vc[slot.reshape(-1)] = (v / vs).to(f8).view(u8).reshape(-1, 2, 64)
    if _QLA and _A7 and B * L <= 512:
        # v407 QLA: B * L pseudo-sequences of q_len 1 on A7 (block rows' K / V are in the cache now)
        c1 = dict(cfg, batch=B * L, q_len=1, tokens=B * L)
        _A7__launch7({"config": c1, "qkv": qkv, "seq_lens": qp.reshape(-1).to(torch.int32), "cache_loc": data["cache_loc"],
                      "k_cache": data["k_cache"], "v_cache": data["v_cache"],
                      "page_table": data["page_table"].repeat_interleave(L, dim=0),
                      "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, pdl=False, out=og.view(B * L, 1, og.shape[1]))
        return
""")
rp("""def _attn_fb(data, qkv, cfg, og):
""", """_QLA = int(os.environ.get("MUSE_QLA", "1"))   # v407: q_len not in {1, 8} on A7 pseudo-sequences


def _attn_fb(data, qkv, cfg, og):
""")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s.encode()))
