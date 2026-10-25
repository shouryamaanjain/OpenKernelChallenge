# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v12).

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB + 7 mantissa
bits) and a 4-bit code for the high byte (sign + exponent >> 1), which covers 8 consecutive values of
exponent >> 1 per sign (16 octaves). Values outside that window (about 1 in 7000) are escapes: the kernel
patches their true high byte into the decoded mma fragment from a per-warp record list, so every product
uses the exact BF16 weight. The router's FP32 weights run as a BF16 hi + lo pair (each compressed the same
way) with FP32 accumulation, interleaved as extra k-blocks of one GEMV.

m <= 8: sk14 skinny kernel and rt14 FP32 router (see the CUDA source). Larger m: cuBLAS for now.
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
@@SK14_CU@@
@@SK15_CU@@
@@MK_CU@@
@@SK16_CU@@
"""

CPP_SRC = """
void sk14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg, int64_t abl);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router);
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v16b", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["sk14_run", "rt14_run", "sk15_run", "mk_run", "sk16_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DSK_ABL"] if os.environ.get("SK_ABL") else []), verbose=False)
    return _ext


# ----------------------------------------------------------------------------------------------
# Compression


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, true high byte)."""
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
    # verify: decoded main values, with escapes patched, equal the input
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
    """(row, col) -> (lane, element 0..31 in the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


# ----------------------------------------------------------------------------------------------
# Skinny plans (m <= 8)

NWARP = 16


def cta_begins(T, KB, G, split, cl=0):
    if cl > 1:
        return [(c // cl) * KB + (c % cl) * (KB // cl) for c in range(G)] + [T]
    if split:
        return [(c * T) // G for c in range(G + 1)]
    S = T // KB
    q, R = divmod(S, G)
    b, s0 = [], 0
    for c in range(G):
        b.append(s0 * KB)
        s0 += q + (1 if c < R else 0)
    b.append(s0 * KB)
    return b


def skinny_plan(T, KB, G, split, units_of_esc, lane, elem, hb, cl=0, lb=None):
    """Per-(CTA, warp) escape records [G, 16, 2, 32] uint32: word0 = seq | lane << 8 | elem << 13 | hb << 18,
    word1 = low byte; sorted by seq."""
    begs = torch.tensor(cta_begins(T, KB, G, split, cl), dtype=torch.int64)
    u, lane, elem, hb, lb = units_of_esc.cpu(), lane.cpu(), elem.cpu(), hb.cpu(), lb.cpu()
    c = torch.searchsorted(begs, u, right=True) - 1
    i = u - begs[c]
    wv = i % NWARP
    n = i // NWARP
    assert int(n.max()) < 255 if n.numel() else True
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    key = (c * NWARP + wv) * 4096 + n
    order = torch.argsort(key)
    rec, grp, lbs = rec[order], (c * NWARP + wv)[order], lb[order]
    counts = torch.bincount(grp, minlength=G * NWARP)
    assert int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NWARP + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[grp]
    tab = torch.full((G * NWARP, 2, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[grp, 0, pos] = rec
    tab[grp, 1, pos] = lbs
    tab = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32)
    return tab


def mk_plan(S, KB, SPC, CL, rows, cols, hb, lb, part=None):
    """Escape records for the mk kernel: [G * 16 warps, 32 lanes, 4] int32 (word0, word1, 0, 0) sorted by seq.
    Router (part given): KB counts hi/lo k-blocks (kb' = 2 * kx + part)."""
    rows, cols, hb, lb = rows.cpu(), cols.cpu(), hb.cpu(), lb.cpu()
    KBc = KB // CL
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    if part is None:
        kb = cols // 64
        kp, kbl = kb // KBc, kb % KBc
        w = (kbl % KSTEP) * SPC + s
        n = kbl // KSTEP
    else:
        kbp = (cols // 64) * 2 + part.cpu()
        kp, kbl = kbp // KBc, kbp % KBc
        kxl, h = kbl // 2, kbl % 2
        w = (kxl % KSTEP) * SPC + s
        n = (kxl // KSTEP) * 2 + h
    cta = grp * CL + kp
    lane, elem = perm_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = S // SPC * CL
    grp_id = cta * 16 + w
    order = torch.argsort(grp_id * 4096 + n)
    rec, gid, lbs = rec[order], grp_id[order], lb[order]
    counts = torch.bincount(gid, minlength=G * 16)
    assert int(counts.max()) <= 32, f"mk: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * 16 + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * 16, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def sk16_plan(S, KB, SPC, rows, cols, hb, lb):
    """Escape records for sk16: [G * 16 warps, 32 lanes, 4] int32 (word0, word1, 0, 0) sorted by seq."""
    rows, cols, hb, lb = rows.cpu(), cols.cpu(), hb.cpu(), lb.cpu()
    keep = rows < S * 16
    rows, cols, hb, lb = rows[keep], cols[keep], hb[keep], lb[keep]
    strip, kb = rows // 16, cols // 64
    cta, s = strip // SPC, strip % SPC
    w = kb % 16
    n = (kb // 16) * SPC + s
    lane, elem = perm_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = S // SPC
    gid = cta * 16 + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * 16)
    assert int(counts.max()) <= 32, f"sk16: too many escapes for one warp: {int(counts.max())}"
    assert int(n.max()) < 255 if n.numel() else True
    start = torch.zeros(G * 16 + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * 16, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]
MKRCFG = tuple(int(v) for v in os.environ.get("MKR", "1,4").split(","))
# layer -> (SPC, CL) for the mk kernel (9 <= m <= 32)
MKCFG = {"qkv_gate": (4, 2), "o": (4, 1), "pooler": (4, 2), "unpooler": (8, 2)}
for _k in list(MKCFG):
    _e = os.environ.get("MK_" + _k)
    if _e:
        MKCFG[_k] = tuple(int(v) for v in _e.split(","))
# layer -> (split, maxseg, U, G, cluster); G = 0: all SMs. Cluster mode: G = strips * cluster.
SKCFG = {"qkv_gate": (0, 2, 4, 72, 0), "o": (0, 4, 4, 128, 0), "pooler": (0, 2, 4, 128, 0), "unpooler": (0, 1, 4, 64, 0),
         "router": (0, 1, 4, 64, 4)}
SKV = int(os.environ.get("SKV", "15"))
SK15ABL = int(os.environ.get("SK15ABL", "0"))
SK15R = {"qkv_gate": 4, "o": 4, "pooler": 4, "unpooler": 4}
for _k in list(SK15R):
    if os.environ.get("R15_" + _k):
        SK15R[_k] = int(os.environ["R15_" + _k])
for _k in list(SKCFG):
    _e = os.environ.get("SK_" + _k)
    if _e:
        SKCFG[_k] = tuple(int(v) for v in _e.split(","))


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    st = {"G": G, "sk": {}, "mk": {}}
    st["ws"] = torch.zeros(512 * 8 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    st["dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in LAYER_NAMES:
        w = weights[name]
        comp = compress_bf16(w)
        S, KB = comp["S"], comp["KB"]
        if name == "unpooler":
            S = 64  # m <= 8: the first 1024 rows
        split, maxseg, U, Gl, cl = SKCFG[name]
        Gl = Gl or G
        T = S * KB
        keep = comp["rows"] < S * 16
        rows, cols, hb = comp["rows"][keep], comp["cols"][keep], comp["hb"][keep]
        lane, elem = perm_lane_elem(rows, cols)
        uidx = (rows // 16) * KB + cols // 64
        esc = skinny_plan(T, KB, Gl, split, uidx, lane, elem, hb, cl, comp["lb"][keep]).to(dev)
        assert (S % Gl == 0) and S // Gl <= maxseg, (name, S, Gl)
        e15 = torch.zeros((Gl * 16, 32, 4), dtype=torch.int32, device=dev)
        e15[:, :, 0] = esc.view(Gl * 16, 2, 32)[:, 0, :]
        e15[:, :, 1] = esc.view(Gl * 16, 2, 32)[:, 1, :]
        st["sk"][name] = dict(units=comp["units"], esc=esc, esc15=e15.contiguous(), T=T, KB=KB, base=comp["base"], baseb=comp["base"],
                              spc=S // Gl, maxseg=maxseg, U=U, router=0, G=Gl, cl=cl)
        st[name] = w.contiguous()
        SPC, CL = MKCFG[name]
        Sf = comp["S"]
        st["mk"][name] = dict(units=comp["units"], KB=KB, S=Sf, base=comp["base"], SPC=SPC, CL=CL,
                              esc=mk_plan(Sf, KB, SPC, CL, comp["rows"], comp["cols"], comp["hb"], comp["lb"]).to(dev))
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    ch, cl = compress_bf16(hi), compress_bf16(lo)
    S, KB = ch["S"], ch["KB"]
    units = torch.stack([ch["units"], cl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    rows = torch.cat([ch["rows"], cl["rows"]])
    cols = torch.cat([ch["cols"], cl["cols"]])
    hb = torch.cat([ch["hb"], cl["hb"]])
    lbr = torch.cat([ch["lb"], cl["lb"]])
    part = torch.cat([torch.zeros_like(ch["rows"]), torch.ones_like(cl["rows"])])
    lane, elem = perm_lane_elem(rows, cols)
    uidx = (rows // 16) * (2 * KB) + (cols // 64) * 2 + part
    split, maxseg, U, Gl, clu = SKCFG["router"]
    Gl = Gl or G
    esc = skinny_plan(S * 2 * KB, 2 * KB, Gl, split, uidx, lane, elem, hb, clu, lbr).to(dev)
    st["sk"]["router"] = dict(units=units, esc=esc, T=S * 2 * KB, KB=2 * KB, base=ch["base"], baseb=cl["base"],
                              spc=1, maxseg=maxseg, U=U, router=1, G=Gl, cl=clu)
    st["router"] = r
    RSPC, RCL = MKRCFG
    st["mkr"] = dict(units=units, KB=2 * KB, S=S, base=ch["base"], baseb=cl["base"], SPC=RSPC, CL=RCL,
                     esc=mk_plan(S, 2 * KB, RSPC, RCL, rows, cols, hb, lbr, part=part).to(dev))
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    _get_ext()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    if m <= 8 and layer == "router" and os.environ.get("RT14", "1") == "1":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rt14_run(st["router"], x, out)
        return out
    if m <= 8 and SKV == 15:
        p = st["sk"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sk15_run(p["units"], x, out, p["esc15"], p["KB"], p["spc"], p["base"], p["baseb"],
                            p["G"], SK15R.get(layer, 4), p["maxseg"], 0, SK15ABL)
        return out
    if m <= 8:
        p = st["sk"][layer]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _get_ext().sk14_run(p["units"], x, out, p["esc"], p["KB"], p["spc"], p["base"], p["baseb"],
                            p["G"], p["U"], p["maxseg"], p["router"], p["cl"], st["dbg"], 0)
        return out
    if 8 < m <= 32 and layer != "router" and os.environ.get("MKOFF") is None:
        p = st["mk"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().mk_run(p["units"], x, out, p["esc"], p["KB"], p["S"], p["base"], 16 if m <= 16 else 32, p["SPC"], p["CL"], 3, p["base"], 0)
        return out
    if 8 < m <= 32 and layer == "router" and os.environ.get("MKROFF") is None:
        p = st["mkr"]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().mk_run(p["units"], x, out, p["esc"], p["KB"], p["S"], p["base"], 16 if m <= 16 else 32, p["SPC"], p["CL"], 3, p["baseb"], 1)
        return out
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
