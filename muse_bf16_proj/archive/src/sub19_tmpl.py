# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v17).

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB + 7 mantissa
bits) and a 4-bit code for the high byte (sign + exponent >> 1) covering 8 consecutive values of exponent >> 1
per sign. Values outside that window (about 1 in 7000) are escapes: the kernels add an exact correction
(+w*x - v*x, two mma with a single nonzero A element) from per-warp records, so every product uses the exact
BF16 weight. The router's FP32 weights run as a BF16 hi + lo pair (each compressed the same way) with FP32
accumulation, as extra k-blocks of one GEMV, or in FP32 directly for m <= 8.

Kernels (see the CUDA sources): sk15 / sk16 stream compressed units through per-warp cp.async rings with
mma.sync (sk16 also reuses each x k-block across the strips of a CTA); mk shares x tiles across warps (TMA ring)
and can split K over a thread block cluster reduced through distributed shared memory; rt14 is the FP32 router
for m <= 8. Shapes where cuBLAS measured faster on H200 use cuBLAS.
"""

import os
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""
@@SK15_CU@@
@@SK16_CU@@
@@MK_CU@@
@@RT14_CU@@
@@WG_CU@@
"""

CPP_SRC = """
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S,
            int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v19", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _ext


# ----------------------------------------------------------------------------------------------
# Compression


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, high byte, low byte)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    elb = lb[rows, cols].long()
    dec = decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=units, base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)


def decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)


def perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


def _records(cta, w, n, rows, cols, hb, lb, G, NW=16):
    """Pack escape records per (CTA, warp) sorted by unit sequence n: [G * NW, 32, 4] int32 (word0, word1, 0, 0)."""
    lane, elem = perm_lane_elem(rows, cols)
    assert (n.numel() == 0) or int(n.max()) < 255
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    gid = cta * NW + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert counts.numel() == G * NW and int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_sk15(S, KB, G, rows, cols, hb, lb):
    """sk15: CTA c owns strips [c*spc, (c+1)*spc); warp w handles units w, w+16, ... of the CTA range."""
    spc = S // G
    u = (rows // 16) * KB + cols // 64
    cta = u // (spc * KB)
    i = u - cta * spc * KB
    return _records(cta, i % 16, i // 16, rows, cols, hb, lb, G)


def plan_sk16(S, KB, SPC, rows, cols, hb, lb, NW=16):
    """sk16: CTA c owns strips [c*SPC, (c+1)*SPC); warp w owns k-blocks w + NW j; unit n = j * SPC + s."""
    strip, kb = rows // 16, cols // 64
    return _records(strip // SPC, kb % NW, (kb // NW) * SPC + strip % SPC, rows, cols, hb, lb, S // SPC, NW)


def plan_mk(S, KB, SPC, CL, rows, cols, hb, lb, part=None):
    """mk: CTA (group, K part); warp (kq, s); router units come as hi/lo pairs of x k-blocks."""
    KBc, KSTEP = KB // CL, 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    if part is None:
        kb = cols // 64
        kp, kbl = kb // KBc, kb % KBc
        w, n = (kbl % KSTEP) * SPC + s, kbl // KSTEP
    else:
        kbp = (cols // 64) * 2 + part
        kp, kbl = kbp // KBc, kbp % KBc
        kxl, h = kbl // 2, kbl % 2
        w, n = (kxl % KSTEP) * SPC + s, (kxl // KSTEP) * 2 + h
    return _records(grp * CL + kp, w, n, rows, cols, hb, lb, S // SPC * CL)


# ----------------------------------------------------------------------------------------------
# Natural-layout units for the wgmma kernel (router at m > 32)


_KNAT = None


def _knat(dev):
    """k (0..63) held by lane column c, byte b of a unit in the natural layout: 16(b>>2) + 2c + (b&1) + 8((b>>1)&1)."""
    c = torch.arange(4).view(4, 1)
    b = torch.arange(16).view(1, 16)
    return (16 * (b >> 2) + 2 * c + (b & 1) + 8 * ((b >> 1) & 1)).to(dev)


def compress_nat(w: torch.Tensor):
    """w [N, K] bf16 -> natural-layout units uint8 [S, KB, 1536], base, escapes (rows, cols, high byte)."""
    N, K = w.shape
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    kn = _knat(w.device)
    lbk = lb.view(S, 16, KB, 64)[:, :, :, kn]          # [S, 16, KB, 4, 16]
    ck = code.view(S, 16, KB, 64)[:, :, :, kn]
    p0 = lbk[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lbk[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (ck[:, 0:8] | (ck[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    # verify: decode (natural) + patch == input
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    def hbf(cd):
        return ((cd >> 3) << 7) | ((cd & 7) + base)
    vg = (hbf(t[:, :, 2] & 15) << 8) | t[:, :, 0]
    vg8 = (hbf(t[:, :, 2] >> 4) << 8) | t[:, :, 1]
    v = torch.stack([vg, vg8], dim=2)                   # [S, KB, 2, 8, 4, 16]
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(S, 16, KB, 4, 16)
    dec = torch.empty((S, 16, KB, 64), dtype=torch.int32, device=w.device)
    dec[:, :, :, kn] = v
    dec = dec.view(N, K)
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "natural compression is not lossless"
    return dict(units=units, base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)


def nat_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's decoded registers) in the natural layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    lane = g * 4 + c
    e = s * 8 + (p + 2 * hi8) * 2 + h
    return lane, e


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


def plan_wg(S, KB, NWG, SPL, rows, cols, hb):
    """Escape records for wg: [RG * SPL, 4 NWG warps, 32] int32 word0 (seq = k-block within the K part)."""
    rows, cols, hb = rows.cpu(), cols.cpu(), hb.cpu()
    KBc = KB // SPL
    strip, kb = rows // 16, cols // 64
    rg, w = strip // (4 * NWG), strip % (4 * NWG)
    ks, n = kb // KBc, kb % KBc
    lane, elem = nat_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = (S // (4 * NWG)) * SPL
    gid = (rg * SPL + ks) * (4 * NWG) + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    counts = torch.bincount(gid, minlength=G * 4 * NWG)
    assert int(counts.max()) <= 32, f"wg: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * 4 * NWG + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * 4 * NWG, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_wg4(S, KB, NWG, SPL, rows, cols, hb):
    """Escape records for wg4 (uneven K split: part ks covers k-blocks [ks*KB//SPL, (ks+1)*KB//SPL)):
    [RG * SPL, 4 NWG warps, 32] int32 word0 records (seq = k-block within the part)."""
    rows, cols, hb = rows.cpu(), cols.cpu(), hb.cpu()
    strip, kb = rows // 16, cols // 64
    rg, w = strip // (4 * NWG), strip % (4 * NWG)
    starts = torch.tensor([(k * KB) // SPL for k in range(SPL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = nat_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = (S // (4 * NWG)) * SPL
    gid = (rg * SPL + ks) * (4 * NWG) + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    counts = torch.bincount(gid, minlength=G * 4 * NWG)
    assert int(counts.max()) <= 32, f"wg4: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * 4 * NWG + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * 4 * NWG, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


# ----------------------------------------------------------------------------------------------
# Dispatch: (layer, m bucket) -> kernel and configuration, from H200 measurements.
#   ("sk15", G, R) | ("sk16", MT, SPC, R) | ("mk", MT, SPC, CL) | ("cublas",)

LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]
CHOICE = {
    ("qkv_gate", 8): ("sk16", 8, 2, 4), ("qkv_gate", 16): ("sk16", 16, 2, 4), ("qkv_gate", 32): ("cublas",),
    ("pooler", 8): ("sk16", 8, 2, 3), ("pooler", 16): ("sk16", 16, 2, 4), ("pooler", 32): ("mk", 32, 4, 2),
    ("o", 2): ("sk15", 128, 4), ("o", 8): ("cublas",), ("o", 16): ("cublas",), ("o", 32): ("cublas",),
    ("unpooler", 8): ("sk15", 64, 4), ("unpooler", 16): ("mk", 16, 4, 1), ("unpooler", 32): ("mk", 32, 4, 1),
}
ROUTER_MK = (1, 4)   # (SPC, CL) for the router at 8 < m <= 32


def _bucket(layer, m):
    for b in (2, 8, 16, 32):
        if m <= b and (layer, b) in CHOICE:
            return b
    return None


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {"plans": {}}
    for name in LAYER_NAMES:
        w = weights[name]
        comp = compress_bf16(w)
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        st[name] = w.contiguous()
        st[name + "_units"] = comp["units"]
        st[name + "_base"] = comp["base"]
        for (ln, b), ch in CHOICE.items():
            if ln != name:
                continue
            Sl = 64 if (name == "unpooler" and b <= 8) else S
            keep = rows < Sl * 16
            r_, c_, h_, l_ = rows[keep], cols[keep], hb[keep], lb[keep]
            if ch[0] == "sk15":
                esc = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_)
            elif ch[0] == "sk16":
                esc = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4] if len(ch) > 4 else 16)
            elif ch[0] == "mk":
                esc = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_)
            else:
                continue
            st["plans"][(name, b)] = dict(esc=esc.to(dev), S=Sl, KB=KB)
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    ch, cl = compress_bf16(hi), compress_bf16(lo)
    S, KB = ch["S"], ch["KB"]
    st["router_units"] = torch.stack([ch["units"], cl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    st["router_base"], st["router_baseb"] = ch["base"], cl["base"]
    rows = torch.cat([ch["rows"], cl["rows"]]).cpu()
    cols = torch.cat([ch["cols"], cl["cols"]]).cpu()
    hb = torch.cat([ch["hb"], cl["hb"]]).cpu()
    lb = torch.cat([ch["lb"], cl["lb"]]).cpu()
    part = torch.cat([torch.zeros_like(ch["rows"]), torch.ones_like(cl["rows"])]).cpu()
    st["router_esc"] = plan_mk(S, 2 * KB, ROUTER_MK[0], ROUTER_MK[1], rows, cols, hb, lb, part=part).to(dev)
    st["router_S"], st["router_KB"] = S, 2 * KB
    st["router"] = r
    nh, nl = compress_nat(hi), compress_nat(lo)
    nunits = torch.stack([nh["units"], nl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    st["router_wg_units"] = wg_units(nunits, 1)
    nrows = torch.cat([nh["rows"], nl["rows"]]); ncols = torch.cat([nh["cols"], nl["cols"]]); nhb = torch.cat([nh["hb"], nl["hb"]])
    npart = torch.cat([torch.zeros_like(nh["rows"]), torch.ones_like(nl["rows"])])
    ncolsp = (ncols // 64) * 128 + npart * 64 + (ncols % 64)
    st["router_wg_esc"] = {spl: plan_wg(S, 2 * KB, 1, spl, nrows, ncolsp, nhb).to(dev) for spl in (16, 32)}
    st["router_wg_base"] = (nh["base"], nl["base"])
    st["wg_ws"] = torch.zeros(8192 * 256, dtype=torch.float32, device=dev)
    st["wg_cnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    st["nodbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    _get_ext()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    ext = _get_ext()
    if layer == "router":
        if m <= 8:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            ext.rt14_run(st["router"], x, out)
            return out
        if m <= 32:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            ext.mk_run(st["router_units"], x, out, st["router_esc"], st["router_KB"], st["router_S"], st["router_base"],
                       16 if m <= 16 else 32, ROUTER_MK[0], ROUTER_MK[1], 3, st["router_baseb"], 1)
            return out
        if m <= 256:
            nt = 64 if m <= 64 else 128
            spl = 32 if m <= 128 else 16
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            ext.wg_run(st["router_wg_units"], x, out, st["router_wg_esc"][spl], st["wg_ws"], st["wg_cnt"], st["router_KB"], spl,
                       st["router_wg_base"][0], st["router_wg_base"][1], nt, 1, 1, 0, st["nodbg"], 2)
            return out
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    b = _bucket(layer, m)
    ch = CHOICE[(layer, b)] if b is not None else ("cublas",)
    if ch[0] == "cublas":
        return x @ st[layer][:n].T
    p = st["plans"][(layer, b)]
    units, base = st[layer + "_units"], st[layer + "_base"]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if ch[0] == "sk15":
        G = ch[1]
        spc = p["S"] // G
        ext.sk15_run(units, x, out, p["esc"], p["KB"], spc, base, base, G, ch[2], spc, 0, 0)
    elif ch[0] == "sk16":
        ext.sk16_run(units, x, out, p["esc"], p["KB"], base, base, ch[1], ch[2], ch[3], 0, ch[4] if len(ch) > 4 else 16)
    else:
        ext.mk_run(units, x, out, p["esc"], p["KB"], p["S"], base, ch[1], ch[2], ch[3], 3, base, 0)
    return out
