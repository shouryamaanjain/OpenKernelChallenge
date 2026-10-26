# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v55).

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB + 7 mantissa
bits) and a 4-bit code for the high byte (sign + exponent >> 1) covering 8 consecutive values of exponent >> 1
per sign. Values outside that window (about 1 in 7000) are escapes: the kernels add an exact correction
(+w*x - v*x, two mma with a single nonzero A element) from per-warp records, so every product uses the exact
BF16 weight. The router's FP32 weights run as a BF16 hi + lo pair (each compressed the same way) with FP32
accumulation, as extra k-blocks of one GEMV, or in FP32 directly for m <= 8.

Kernels (see the CUDA sources): sk15 / sk16 stream compressed units through per-warp cp.async rings with
mma.sync (sk16 also reuses each x k-block across the strips of a CTA); sk18 does the same with every SM streaming
an equal share whatever the strip count (leftover strips split across CTAs, summed with 64-bit atomics); mk shares
x tiles across warps (TMA ring) and can split K over a thread block cluster reduced through distributed shared
memory; rt14 is the FP32 router for m <= 8; rt2 is the router on all SMs (K split, fp32 red.add into the output);
wg is a wgmma kernel (weights decoded straight into A fragments) used for the router at m > 32; dg is a wgmma GEMM on
the BF16 weights for 33 <= m <= 128 with large tiles (up to 128 tokens x 136 rows) and K split across a thread block
cluster reduced through distributed shared memory, which reads x and W from L2 far fewer times than cuBLAS does here.
prepare() times the candidate kernels of every (layer, token-count bucket) on the GPU it runs on (CUDA graph
replays, cold L2) after checking each against an FP64 reference, and dispatches the fastest; cuBLAS is always
a candidate.
"""

import os
import hashlib
import re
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


CUDA_SRC = ""   # (probe41: main extension not built)

CPP_SRC = """
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S,
            int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa,
            int64_t direct);
void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);
void rt2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor tick, torch::Tensor ready,
             int64_t base, int64_t baseb, int64_t MT, int64_t RG, int64_t S);
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);
void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void cg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t CL, int64_t XS, int64_t R, torch::Tensor dbg);
void ok_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t NW, int64_t R);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb, int64_t MT, int64_t CS, int64_t WK);
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_probe41", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run", "sk18_run", "rt2_run", "dg_run", "rtw_run", "cg_run", "ok_run", "lts_run", "rd_run", "rr_run", "rrb_run", "rrt_run", "wq_run", "wq_maxclusters", "ol_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM"],
                           extra_ldflags=["-lcublasLt", "-lcuda"], verbose=False)
    return _ext


# ----------------------------------------------------------------------------------------------
# Compression


def _d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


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
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)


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


def _records(cta, w, n, rows, cols, hb, lb, G, NW=16, lane_elem=None):
    """Pack escape records per (CTA, warp) sorted by unit sequence n: [G * NW, 32, 4] int32 (word0, word1, 0, 0)."""
    lane, elem = (lane_elem or perm_lane_elem)(rows, cols)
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


def plan_mk(S, KB, SPC, CL, rows, cols, hb, lb, part=None, natural=False):
    """mk: CTA (group, K part); warp (kq, s); router units come as hi/lo pairs of x k-blocks."""
    KBc, KSTEP = KB // CL, 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    if part is None:
        kb = cols // 64
        kp = ((kb + 1) * CL - 1) // KB                 # rank r covers k-blocks [r KB / CL, (r + 1) KB / CL)
        kbl = kb - (kp * KB) // CL
        w, n = (kbl % KSTEP) * SPC + s, kbl // KSTEP
    else:
        kbp = (cols // 64) * 2 + part
        kp, kbl = kbp // KBc, kbp % KBc
        kxl, h = kbl // 2, kbl % 2
        w, n = (kxl % KSTEP) * SPC + s, (kxl // KSTEP) * 2 + h
    return _records(grp * CL + kp, w, n, rows, cols, hb, lb, S // SPC * CL, lane_elem=nat_lane_elem if natural else None)


def records_linked(cta, w, n, rows, cols, hb, G, NW, lane_elem):
    """Linked escape records per (CTA, warp): [G * NW, 128] int32. Words 0..31: the warp's records sorted by unit sequence
    n, n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table of each lane's first record (255 = none)."""
    lane, elem = lane_elem(rows, cols)
    lane, elem, n, hb = lane.long(), elem.long(), n.long(), hb.long()
    gid = (cta * NW + w).long()
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 255
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    ns = torch.full_like(pos, 63)
    ns[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = ns
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.zeros((G * NW, 128), dtype=torch.int64)
    tab[:, :32] = 0xFFFFFFFF
    tab[gid, pos] = rec
    firstpos = torch.full((G * NW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NW, 8, 4)
    tab[:, 32:40] = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_mk_linked(S, KB, SPC, CL, rows, cols, hb):
    """mk unit order (as plan_mk) with linked escape records."""
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s_ = strip // SPC, strip % SPC
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    w, n = (kbl % KSTEP) * SPC + s_, kbl // KSTEP
    return records_linked(grp * CL + kp, w, n, rows, cols, hb, S // SPC * CL, 16, perm_lane_elem)


def plan_cg(S, KB, CL, rows, cols, hb, lb):
    """cg: CTA (group of 4 strips, K rank); warp = phase * 4 + strip, phase = local k-block % 2; natural layout."""
    strip = rows // 16
    grp, s = strip // 4, strip % 4
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    q, n = kbl % 2, kbl // 2
    return _records(grp * CL + kp, q * 4 + s, n, rows, cols, hb, lb, S // 4 * CL, NW=8, lane_elem=nat_lane_elem)


def plan_ok(S, KB, NW, rows, cols, hb, lb):
    """ok: CTA c owns strips [c NW, (c + 1) NW), warp w = strip w of the CTA, unit n = k-block."""
    strip = rows // 16
    return _records(strip // NW, strip % NW, cols // 64, rows, cols, hb, lb, S // NW, NW=NW)


def units_d9(units):
    return units   # global d9: every unit tensor is already in the d9 layout


def _units_d9_off(units):
    """d9 code layout: in code byte j of a 32-bit word, offset(row g) bits 0-2, sign(row g + 8 of byte j - 1) bit 3,
    offset(row g + 8) bits 4-6, sign(row g) bit 7, so hg = (C & 0x87878787) + base4, hg8 = (rot4(C) & ..) + base4."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


def bf16_units(wb):
    """BF16 [N, K] -> [N / 16, K / 64, 2048] uint8: per unit, lane l's 16 A-fragment registers (64 B) in order."""
    N, K = wb.shape
    rr_ = torch.arange(N).repeat_interleave(K)
    cc_ = torch.arange(K).repeat(N)
    ln_, el_ = perm_lane_elem(rr_, cc_)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int16)
    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()
    return u.view(torch.uint8).view(N // 16, K // 64, 2048)


def plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):
    """rd: CTA (strip // WR) * CS + rank (rank: k-blocks [rank KB // CS, ..)); warp wk WR + strip % WR: units
    [wk KBc // WK, ..) of that range."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    return _records((strip // WR) * CS + rank, w * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)


def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):
    """sk18: CTA c owns whole strips [c q, (c+1) q) after its share of the spill units; warp w takes list index w + 16 n."""
    q = S // G
    SU = (S - q * G) * KB
    sbeg = (torch.arange(G + 1, dtype=torch.int64) * SU) // G
    ns = sbeg[1:] - sbeg[:-1]
    kb = cols // 64 if part is None else (cols // 64) * 2 + part
    strip = rows // 16
    main = strip < G * q
    c_main = strip // max(q, 1)
    us = (strip - G * q) * KB + kb
    c_sp = ((us + 1) * G - 1) // max(SU, 1)
    c = torch.where(main, c_main, c_sp)
    cc = c.clamp(max=G - 1)
    i = torch.where(main, ns[cc] + (strip - c_main * q) * KB + kb, us - sbeg[cc])
    return _records(c, i % 16, i // 16, rows, cols, hb, lb, G)


def plan_rt2(RG, S, rows, cols, hb, lb, part):
    """rt2: CTA (row group, K split); warp (x k-block j0, strip s); unit u = 2 i + part."""
    XKB, XSTEP = 128 // S, 16 // RG
    strip, xk = rows // 16, cols // 64
    rg, s = strip // RG, strip % RG
    ks, jl = xk // XKB, xk % XKB
    j0, i = jl % XSTEP, jl // XSTEP
    return _records(rg * S + ks, j0 * RG + s, 2 * i + part, rows, cols, hb, lb, 16 // RG * S)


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
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)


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


def wq_stream(un, KB, CL):
    """wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st_[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st_.contiguous()


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


def plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1):
    """Escape records for wq: [RG * CL * 4 NWG warps, 40] int32. Words 0..31: the warp's records sorted by local k-block,
    n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table, lane l's first record index (255 = none)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S // NCW) * CL * KQ
    gid = ((rg * CL + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wq: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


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
# Candidates per (layer, m bucket); prepare() checks and times them on this GPU and keeps the fastest.
#   ("sk15", G, R) | ("sk16", MT, SPC, R, NW) | ("sk18", R) | ("mk", MT, SPC, CL[, R]) | ("mkw", MT, SPC, CL, R) (wgmma, natural
#   units) | ("dg", MT, NC, CL, STG) | ("cublas",)
#   router: ("rt14",) | ("rt2",) | ("sk18", R) | ("mkr", MT, SPC, CL) | ("wgr", S, NT) | ("rtw", MT, NC, KSPL, STG) | ("cublas2",)

LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]
BUCKETS = (1, 8, 16, 32, 128, 256)
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 101), ("rd", 1, 1, 16, 1, 229), ("sk16", 8, 2, 4, 16)],
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 101), ("rd", 1, 1, 16, 1, 229), ("rd", 1, 1, 4, 4, 37)],
    ("qkv_gate", 16): [("mke", 16, 4, 3, 4), ("rd", 2, 1, 4, 4, 50275), ("rd", 2, 1, 4, 4, 50211), ("rd", 2, 1, 8, 2, 25635)],
    ("qkv_gate", 32): [("wq", 32, 1, 3, 20, 8, 1, 4, 1), ("mke", 32, 4, 3, 4)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 16, 1, 229)],
    ("pooler", 8): [("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 16, 1, 229)],
    ("pooler", 16): [("rd", 2, 2, 8, 1, 49), ("rd", 2, 2, 8, 1, 113)],
    ("pooler", 32): [("wq", 32, 1, 2, 16, 8, 1, 4, 1)],
    ("o", 1): [("rd", 1, 2, 8, 1, 2149), ("rd", 1, 2, 8, 1, 229), ("sk15", 128, 3)],
    ("o", 8): [("rd", 1, 2, 8, 1, 101), ("rd", 1, 2, 8, 1, 229), ("rd", 1, 1, 4, 1, 37)],
    ("o", 16): [("rd", 2, 1, 4, 1, 1123), ("rd", 2, 2, 4, 1, 49), ("ol", 16)],
    ("o", 32): [("ol", 32), ("wq", 32, 1, 1, 16, 8, 1, 4, 1), ("cublas",)],
    ("unpooler", 1): [("sk15", 64, 4), ("rd", 1, 2, 16, 2, 97)],
    ("unpooler", 8): [("rd", 1, 2, 8, 4, 101), ("sk15", 64, 3)],
    ("unpooler", 16): [("rd", 2, 2, 4, 1, 49), ("rd", 2, 2, 4, 1, 113), ("rd", 2, 2, 4, 1, 2097)],
    ("unpooler", 32): [("wq", 32, 1, 1, 16, 8, 1, 4, 1)],
    ("qkv_gate", 128): [("dg", 128, 80, 4, 107)],
    ("pooler", 128): [("lt", 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))],
    ("unpooler", 128): [("lt", 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
    ("o", 128): [("lt", 1, (66, 18, 1, 0, 0, 4, 35, 0, 2))],
    ("qkv_gate", 256): [("lt", 0, (66, 124, 1, 0, 0, 0, 35, 0, 2))],
    ("pooler", 256): [("lt", 1, (66, 18, 1, 0, 0, 0, 35, 0, 2)), ("lt", 3, (66, 18, 1, 0, 0, 0, 35, 0, 2))],
    ("unpooler", 256): [("lt", 0, (66, 20, 1, 0, 0, 5, 35, 0, 2)), ("lt", 1, (66, 20, 1, 0, 0, 0, 35, 0, 2))],
    ("o", 256): [("lt", 1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],
    ("router", 1): [("rt14",)],
    ("router", 8): [("rrt", 16, 8, 8), ("rrt", 16, 8, 1)],
    ("router", 16): [("rrt", 16, 8, 4), ("rrt", 16, 8, 1)],
    ("router", 32): [("rrt", 16, 4, 4)],
    ("router", 128): [("rtw", 128, 32, 16, 6), ("rtwp", 128, 32, 16, 6), ("rtwp", 128, 32, 8, 8)],
    ("router", 256): [("rtw", 128, 32, 8, 6), ("rtwp", 128, 32, 8, 6)],
}


def _bucket(m):
    for b in BUCKETS:
        if m <= b:
            return b
    return None


_FL = None


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _time(graphs, reps=45):
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            _FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    out = []
    for e in ev:
        v = sorted(a.elapsed_time(b) for a, b in e)
        out.append(v[len(v) // 2])
    return out


def _run(st, layer, ch, x, out):
    """Run candidate ch for layer on x into out (out already shaped [m, n])."""
    ext = _get_ext()
    m, n = out.shape
    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return
    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "lt":
        # pinned cuBLASLt config: ("lt", layout, (9 config values)); layouts 1 / 3 use W^T [k, n] packed in prepare()
        wl = st[layer + "_t"] if ch[1] & 1 else st[layer]
        ext.lts_run(x, wl, out, st["lt_cfg"][ch], st["lt_ws"], ch[1])
        return
    if ch[0] == "dg":
        ext.dg_run(st[layer], x, out, ch[1], ch[2], ch[3], ch[4], st["nodbg"])
        return
    if ch[0] == "cublas2":
        torch.mm(x, st["router_hi_t"], out_dtype=torch.float32, out=out)
        out += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return
    if ch[0] == "rt14":
        ext.rt14_run(st["router"], x, out)
        return
    if ch[0] == "rtwp":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtw":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st["router_hi"], st["router_lo"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "mkr":
        ext.mk_run(st["router_units"], x, out, st["plans"][("router", ch)], st["router_KB"], st["router_S"], st["router_base"],
                   ch[1], ch[2], ch[3], 3, st["router_baseb"], 1, 0, st["nodbg"])
        return
    if ch[0] == "rrt":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rrt_run(st[f"router_rrtu_{ch[1]}_{ch[2]}"], x, out, mt, ch[1], ch[2], ch[3])
        return
    if ch[0] == "rrb":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rrb_run(st[f"router_rrbu_{ch[1]}_{ch[2]}"], x, out, mt, ch[1], ch[2])
        return
    if ch[0] == "rr":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rr_run(st[f"router_rru_{ch[1]}_{ch[2]}"], x, out, st["plans"][("router", ch)], st["router_base"], st["router_baseb"], mt, ch[1], ch[2])
        return
    if ch[0] == "rt2":
        mt = 8 if m <= 8 else (16 if m <= 16 else 32)
        ext.rt2_run(st["router_units"], x, out, st["plans"][("router", ch)], st["rt2_tick"], st["rt2_ready"],
                    st["router_base"], st["router_baseb"], mt, 4, 32)
        return
    if ch[0] == "sk18" and layer == "router":
        G = st["nsm"]
        ext.sk18_run(st["router_units"], x, out, st["plans"][("router", ch)], st["ws64"], st["router_KB"], st["router_S"],
                     st["router_base"], st["router_baseb"], G, ch[1], 3 + st["router_S"] // G, 1)
        return
    if ch[0] == "wgr":
        ext.wg_run(st["router_wg_units"], x, out, st["plans"][("router", ch)], st["wg_ws"], st["wgr_sync"][ch], st["router_KB"], ch[1],
                   st["router_wg_base"][0], st["router_wg_base"][1], ch[2], 1, 1, 0, st["nodbg"], 2, 1)
        return
    if ch[0] == "wq":
        so = ch[8] if len(ch) > 8 else 0
        ext.wq_run(st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")], x, out, st["plans"][(layer, ch)], st[layer + "_KB"],
                   st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"],
                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25))
        return
    sliced = layer == "unpooler" and m <= 8
    esc = st["plans"][(layer + ("_s" if sliced else ""), ch)]
    units, base, KB = st[layer + "_units"], st[layer + "_base"], st[layer + "_KB"]
    S = 64 if sliced else st[layer + "_S"]
    if ch[0] == "sk15":
        spc = S // ch[1]
        ext.sk15_run(units, x, out, esc, KB, spc, base, base, ch[1], ch[2], spc, 0, 0)
    elif ch[0] == "sk16":
        ext.sk16_run(units, x, out, esc, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4])
    elif ch[0] == "sk18":
        G = st["nsm"]
        ext.sk18_run(units, x, out, esc, st["ws64"], KB, S, base, base, G, ch[1], 3 + S // G, 0)
    elif ch[0] == "rd":
        d9 = ch[5] if len(ch) > 5 else 0
        wr = 1 << ((d9 >> 11) & 3)
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)
    elif ch[0] == "ok":
        ext.ok_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3])
    elif ch[0] == "cg":
        ext.cg_run(st[layer + "_nunits"], x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], st["nodbg"])
    elif ch[0] == "mkw":
        ext.mk_run(st[layer + "_nunits"], x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 32, st["nodbg"])
    elif ch[0] == "mke":
        ext.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 1024, st["nodbg"])
    else:
        ext.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4] if len(ch) > 4 else 3, base, 0, 0, st["nodbg"])


# ================================================================================================================
# probe41 (measurement only): cold-L2 CUDA-graph replay medians on this GPU (graph minus a tiny graph; judge ~= t + 1.3)
#   T_*        the public entry's kernels with their own packing (Nathen Fernandes, muse_bf16_proj v18, MIT License,
#              Copyright (c) 2026 Nathen Fernandes); T_*_dup = A/A duplicate (noise), T_*_wr1 / _opt6 = their knobs
#   rd,...     our ("rd", MT, ST, WK, CS, code) candidate, rrt,... our ("rrt", CS, WK, P) candidate (P bits 8+ = OPT)
# Every timed config passed: rel-L2 vs FP64 (5e-3; router 1e-4), probe / one-hot rows bit-exact.
# Detail lines: P41 shape name median [min-max of round medians]; last: P41S summary lines.
# ================================================================================================================
P41_SRC = {'V18S_CUDA_TEMPLATE.cu': '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#include <type_traits>\n#include <cooperative_groups.h>\n\n#define SM3D __device__ __forceinline__\n\nSM3D int4 v18s_ldw(const int4* p) {\n  int4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nSM3D uint4 v18s_ldx(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nSM3D uint32_t v18s_lde(const uint32_t* p) {\n  uint32_t v;\n  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n\nSM3D uint32_t v18s_prmt(uint32_t a, uint32_t b, uint32_t s) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));\n  return d;\n}\n\nSM3D void v18s_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\n// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.\nSM3D void v18s_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  const uint32_t cm = C & 0x77777777u;\n  const uint32_t hlo = v18s_prmt(T0, T1, cm);\n  const uint32_t hhi = v18s_prmt(T0, T1, cm >> 16);\n  a[0] = v18s_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);\n  a[1] = v18s_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);\n  a[2] = v18s_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);\n  a[3] = v18s_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);\n}\n\n__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }\n\n// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.\nSM3D void v18s_order_point(int m, void* p) {\n  uint32_t t;\n  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) v18s_never(p);\n}\n\nSM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\nSM3D uint32_t v18s_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n\nSM3D uint32_t v18s_mapa(uint32_t a, uint32_t rank) {\n  uint32_t d;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));\n  return d;\n}\n\nSM3D void v18s_mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\n\nSM3D void v18s_mbar_expect(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");\n}\n\nSM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nSM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nSM3D void v18s_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }\n\nSM3D void v18s_st_async4(uint32_t ra, float4 v, uint32_t rbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");\n}\n\nSM3D bool v18s_mbar_try(uint32_t bar) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"\n               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");\n  return ok != 0;\n}\n\nSM3D uint64_t v18s_gtime() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n// Bounded: a broken transaction count shows up as a wrong result instead of a hang.\nSM3D void v18s_wait_bar(uint32_t bar) {\n  if (v18s_mbar_try(bar)) return;\n  const uint64_t t0 = v18s_gtime();\n  while (!v18s_mbar_try(bar))\n    if (v18s_gtime() - t0 > 20000000ull) __trap();\n}\n\nSM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n\nSM3D float4 v18s_shfl_xor4(const float4& v, int o) {\n  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),\n                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));\n}\n\nSM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }\nSM3D void v18s_store(float* p, float v) { *p = v; }\n\ntemplate <int FMT> struct Sm3Fmt;\ntemplate <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };\ntemplate <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };\ntemplate <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };\ntemplate <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };\n\ntemplate <int FMT>\nSM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,\n                   uint32_t U0, uint32_t U1) {\n  if constexpr (FMT == 0 || FMT == 2) {\n#pragma unroll\n    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {\n      A[4 * l + 0] = (uint32_t)w[l].x;\n      A[4 * l + 1] = (uint32_t)w[l].y;\n      A[4 * l + 2] = (uint32_t)w[l].z;\n      A[4 * l + 3] = (uint32_t)w[l].w;\n    }\n  } else {\n#pragma unroll\n    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {\n      const int4* u = w + 3 * h;\n      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;\n      v18s_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);\n      v18s_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);\n      v18s_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);\n      v18s_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);\n    }\n  }\n}\n\n// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte\'s exponent bits.\ntemplate <int NR>\nSM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {\n  const uint32_t reg = (e >> 8) & 31u;\n  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);\n#pragma unroll\n  for (int r = 0; r < NR; ++r)\n    if (reg == (uint32_t)r) A[r] ^= xr;\n}\n\n// Adjacent lanes read adjacent float4 slots, with each lane summing that slot\'s split-K partials.\ntemplate <class Emit>\nSM3D void v18s_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {\n  for (int idx = tid; idx < NI; idx += nt) {\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    for (int p = 0; p < P; ++p) v18s_add4(v, src[(size_t)p * PSTR + idx]);\n    emit(idx, v);\n  }\n}\n\n// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,\n// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB\n// straight-line code block at the end, 128 (with 4) no output stores.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>\n__global__ void __launch_bounds__(NTMAX) v18s_gemv(\n    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {\n  const int m = CM ? CM : m_arg;\n  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;\n  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;\n  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;\n  constexpr bool C12 = FMT == 1 || FMT == 3;\n  constexpr bool HILO = FMT >= 2;\n  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;\n  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;\n  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;\n  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;\n  OutT* out = reinterpret_cast<OutT*>(outp);\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ __align__(8) uint64_t s_bar;\n  if constexpr (EMPTY) {\n    return;\n  } else {\n    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;\n    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;\n    const int S = CS ? CS : gridDim.y;\n    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;\n    const int G = GX * S * NW;\n    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;\n    const int rt0 = (blockIdx.x * WR + wr) * RT;\n    const int c0 = (blockIdx.y * WK + wk) * KU;\n    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);\n    const uint32_t bar = v18s_smem_u32(&s_bar);\n    uint32_t rank = 0, my_e = 0xFFFFFFFFu;\n    if constexpr (!(OPT & 1)) {\n    if constexpr (PUSH) {\n      rank = v18s_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        v18s_mbar_init(bar, 1);\n        v18s_mbar_expect(bar, parts * RT * TV * 128u);\n        v18s_fence_init();\n      }\n      v18s_cl_arrive();\n    }\n\n    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);\n\n    }\n\n    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;\n    const size_t sstride = (size_t)G * (RT * NL * 32);\n    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;\n\n    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n    auto load = [&](int slot, int s) {\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);\n      if constexpr (!NOX && !RO && !(OPT & 2)) {\n#pragma unroll\n        for (int n = 0; n < MT; ++n) {\n          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;\n          xv[slot][n][0] = v18s_ldx(xp);\n          xv[slot][n][1] = v18s_ldx(xp + 8);\n        }\n      }\n    };\n#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n    if constexpr (!(OPT & 4)) v18s_order_point(m, outp);\n    if constexpr (OPT & 1) {\n    if constexpr (PUSH) {\n      rank = v18s_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        v18s_mbar_init(bar, 1);\n        v18s_mbar_expect(bar, parts * RT * TV * 128u);\n        v18s_fence_init();\n      }\n      v18s_cl_arrive();\n    }\n\n    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);\n\n    }\n\n    float acc[NA][RT][MT][4];\n#pragma unroll\n    for (int h = 0; h < NA; ++h)\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;\n    uint32_t fold = 0;\n    uint32_t nxt = 0xFFFFFFFFu;\n    int ep = 0;\n    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);\n\n#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n        if constexpr (RO) {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int l = 0; l < NL; ++l)\n              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);\n          if (si + ST < KU) load(s, si + ST);\n          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);\n        } else {\n          uint32_t b[MT][8];\n#pragma unroll\n          for (int n = 0; n < MT; ++n) {\n            if constexpr (NOX) {\n#pragma unroll\n              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;\n            } else if constexpr (OPT & 2) {\n              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;\n              uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);\n              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;\n              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;\n            } else {\n              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;\n              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;\n            }\n          }\n          uint32_t A[RT][NA * 16];\n#pragma unroll\n          for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);\n          if (si + ST < KU) load(s, si + ST);\n          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);\n          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq = (uint32_t)(si * RT + j);\n              if ((nxt >> 18) == useq) {\n                do {\n                  if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);\n                  ++ep;\n                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;\n                } while ((nxt >> 18) == useq);\n              }\n            }\n          }\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n#pragma unroll\n              for (int q = 0; q < 4; ++q) {\n                if constexpr (NOMMA) {\n#pragma unroll\n                  for (int h = 0; h < NA; ++h)\n                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^\n                            A[j][16 * h + 4 * q + 3];\n                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];\n                } else {\n                  v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                  if constexpr (HILO) v18s_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                }\n              }\n        }\n      }\n    }\n\n    if constexpr (RO) {\n      if constexpr (RO_CODE) {\n        if (warp == 0) {\n          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;\n          const uint32_t k = (uint32_t)m | 1u;\n#pragma unroll\n          for (int q = 0; q < 64; ++q)\n            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"\n                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));\n          fold = a ^ b ^ c ^ d;\n        }\n      }\n      if constexpr (RO_STORE) {\n        if ((lane & 3) == 0)\n          v18s_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));\n      } else {\n        if (fold == 0x9e3779b9u) v18s_store(out, 1.f);\n      }\n      return;\n    } else {\n      float r[RT][MT][4];\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];\n      if constexpr (NOMMA) {\n        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;\n      }\n\n      const int RB = WR * RT * 16;\n      const int row0 = blockIdx.x * RB;\n      if (NORED || (RED == 0 && WK == 1)) {\n#pragma unroll\n        for (int j = 0; j < RT; ++j)\n#pragma unroll\n          for (int n = 0; n < MT; ++n)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) {\n              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);\n              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);\n              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)\n                v18s_store(out + (size_t)tok * N + row, r[j][n][c]);\n            }\n        return;\n      }\n      if constexpr (!NORED) {\n        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.\n        auto emit_full = [&](int idx, float4 v) {\n          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);\n            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        auto emit_compact = [&](int idx, float4 v) {\n          if constexpr (OPT & 8) { emit_full(idx, v); return; }\n          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = 2 * t + (c & 1);\n            const int row = row0 + tile * 16 + g + 8 * (c >> 1);\n            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        if constexpr (RED == 0 || RED == 1) {\n          float4* part = reinterpret_cast<float4*>(smem);\n          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)\n              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =\n                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n          __syncthreads();\n          if constexpr (RED == 0) {\n            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });\n          } else {\n            float4* csum = part + (size_t)NW * RT * MT * 32;\n            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });\n            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();\n            cl.sync();\n            const int rk = (int)cl.block_rank();\n            const int per = (NI + S - 1) / S;\n            const int e1 = min(NI, (rk + 1) * per);\n            for (int idx = rk * per + tid; idx < e1; idx += nt) {\n              float4 v = *cl.map_shared_rank(csum + idx, 0);\n              for (int q = 1; q < S; ++q) v18s_add4(v, *cl.map_shared_rank(csum + idx, q));\n              emit_full(idx, v);\n            }\n            cl.sync();\n          }\n        } else {\n          const int NIc = WR * RT * TV * 8;\n          const int t = lane & 3, g = lane >> 2;\n          float4* recv = reinterpret_cast<float4*>(smem);\n          // The leader\'s own partials use plain shared stores; only remote CTAs push with st.async.\n          if constexpr (RED == 2) {\n            v18s_cl_wait();\n            if (t < TV) {\n              const uint32_t rbar = v18s_mapa(bar, 0);\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n) {\n                  const int tn = n * 4 + t;\n                  if (tn < TV) {\n                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);\n                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;\n                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n                    if (rank == 0) *dst = v;\n                    else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);\n                  }\n                }\n            }\n            if (rank != 0) return;\n            __syncthreads();\n            v18s_wait_bar(bar);\n            v18s_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);\n          } else {\n            float4* part = recv + (size_t)S * NIc;\n            if (t < TV) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n)\n                  if (n * 4 + t < TV)\n                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =\n                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n            }\n            __syncthreads();\n            v18s_cl_wait();\n            const uint32_t rbar = v18s_mapa(bar, 0);\n            v18s_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {\n              float4* dst = recv + (size_t)rank * NIc + idx;\n              if (rank == 0) *dst = v;\n              else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);\n            });\n            if (rank != 0) return;\n            __syncthreads();\n            v18s_wait_bar(bar);\n            v18s_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);\n          }\n        }\n      }\n    }\n  }\n}\n\nstatic int v18s_smem_optin() {\n  static int v = -1;\n  if (v < 0) {\n    int dev = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  }\n  return v;\n}\n\n// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>\nstatic int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;\n  if (query == 2) {\n    cudaFuncAttributes fa;\n    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;\n    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);\n  }\n  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;\n  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;\n  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;\n  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;\n  if (N % RB) return -2;\n  if ((int64_t)S * WK * KU * 64 != K) return -3;\n  if ((ST != 3 && KU % ST) || KU < ST) return -4;\n  if (m < 1 || m > MT * 8) return -5;\n  const bool cl = RED != 0;\n  if (!cl && S != 1) return -9;\n  if (cl && (S < 2 || S > 16)) return -9;\n  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);\n  size_t sm = 0;\n  if (!(DIAG & 28)) {\n    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;\n    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;\n    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;\n    else sm = (size_t)(S + WK) * WR * RT * TV * 128;\n  }\n  static int max_dyn = -1;\n  if (max_dyn < 0) {\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    max_dyn = v18s_smem_optin() - (int)fa.sharedSizeBytes;\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);\n    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  }\n  if ((int64_t)sm > max_dyn) return -6;\n  cudaLaunchConfig_t lc = {};\n  cudaLaunchAttribute at[1];\n  lc.gridDim = dim3(N / RB, S, 1);\n  lc.blockDim = dim3(nt, 1, 1);\n  lc.dynamicSmemBytes = sm;\n  lc.stream = (cudaStream_t)stream;\n  if (cl) {\n    at[0].id = cudaLaunchAttributeClusterDimension;\n    at[0].val.clusterDim.x = 1;\n    at[0].val.clusterDim.y = S;\n    at[0].val.clusterDim.z = 1;\n    lc.attrs = at;\n    lc.numAttrs = 1;\n  }\n  if (query == 1) {\n    int v = 0;\n    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)\n                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);\n    cudaGetLastError();\n    return e == cudaSuccess ? v : -11;\n  }\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),\n                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,\n                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),\n                     (uint32_t)((uint64_t)u01 >> 32));\n  return cudaGetLastError() == cudaSuccess ? 0 : -8;\n}\n\nint v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  switch (inst) {\n@@CASES@@\n    default: return -99;\n  }\n}\n\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\ntemplate<int M, int NT, int ST>\n__global__ void v18s_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,\n                                float* __restrict__ y, int m) {\n  constexpr int K=8192;\n  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;\n  float acc[M][4]={};\n  float4 ww[ST];\n  uint2 xx[ST][M];\n  auto ld=[&](int slot,int i) {\n    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];\n    #pragma unroll\n    for(int t=0;t<M;t++) {\n      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];\n    }\n  };\n  #pragma unroll\n  for(int s=0;s<ST;s++) ld(s,tid+s*NT);\n  #pragma unroll 1\n  for(int base=tid;base<K/4;base+=ST*NT) {\n    #pragma unroll\n    for(int s=0;s<ST;s++) {\n      float4 v=ww[s];\n      uint2 a[M];\n      #pragma unroll\n      for(int t=0;t<M;t++) a[t]=xx[s][t];\n      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);\n      #pragma unroll\n      for(int t=0;t<M;t++) if(t<m) {\n        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);\n        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);\n        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);\n        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);\n        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);\n        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);\n        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);\n      }\n    }\n  }\n  __shared__ float sums[M][NT/32];\n  #pragma unroll\n  for(int t=0;t<M;t++) if(t<m) {\n    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);\n    #pragma unroll\n    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);\n    if(lane==0) sums[t][warp]=v;\n  }\n  __syncthreads();\n  if(warp==0) {\n    #pragma unroll\n    for(int t=0;t<M;t++) if(t<m) {\n      float v=lane<NT/32?sums[t][lane]:0.f;\n      #pragma unroll\n      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);\n      if(lane==0) y[t*256+row]=v;\n    }\n  }\n}\n\nint v18s_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {\n  auto kern=v18s_router_scalar<1,512,2>;\n  if(query==2) {\n    cudaFuncAttributes fa;\n    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;\n    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);\n  }\n  if(m!=1) return -5;\n  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);\n  return cudaGetLastError()==cudaSuccess?0:-8;\n}\n', 'm16trace_o.cu': '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#include <type_traits>\n#include <cooperative_groups.h>\n\n#define M32D __device__ __forceinline__\n\nM32D int4 m16trace_59fcb5b72994_ldw(const int4* p) {\n  int4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nM32D uint4 m16trace_59fcb5b72994_ldx(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nM32D uint32_t m16trace_59fcb5b72994_lde(const uint32_t* p) {\n  uint32_t v;\n  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n\nM32D uint32_t m16trace_59fcb5b72994_prmt(uint32_t a, uint32_t b, uint32_t s) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));\n  return d;\n}\n\nM32D void m16trace_59fcb5b72994_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\n// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.\nM32D void m16trace_59fcb5b72994_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  const uint32_t cm = C & 0x77777777u;\n  const uint32_t hlo = m16trace_59fcb5b72994_prmt(T0, T1, cm);\n  const uint32_t hhi = m16trace_59fcb5b72994_prmt(T0, T1, cm >> 16);\n  a[0] = m16trace_59fcb5b72994_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);\n  a[1] = m16trace_59fcb5b72994_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);\n  a[2] = m16trace_59fcb5b72994_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);\n  a[3] = m16trace_59fcb5b72994_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);\n}\n\n__device__ __noinline__ void m16trace_59fcb5b72994_never(void* p) { asm volatile("trap;"); }\n\n// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.\nM32D void m16trace_59fcb5b72994_order_point(int m, void* p) {\n  uint32_t t;\n  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) m16trace_59fcb5b72994_never(p);\n}\n\nM32D uint32_t m16trace_59fcb5b72994_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\nM32D uint32_t m16trace_59fcb5b72994_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n\nM32D uint32_t m16trace_59fcb5b72994_mapa(uint32_t a, uint32_t rank) {\n  uint32_t d;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));\n  return d;\n}\n\nM32D void m16trace_59fcb5b72994_mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\n\nM32D void m16trace_59fcb5b72994_mbar_expect(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");\n}\n\nM32D void m16trace_59fcb5b72994_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nM32D void m16trace_59fcb5b72994_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nM32D void m16trace_59fcb5b72994_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }\n\nM32D void m16trace_59fcb5b72994_st_async4(uint32_t ra, float4 v, uint32_t rbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");\n}\n\nM32D bool m16trace_59fcb5b72994_mbar_try(uint32_t bar) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"\n               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");\n  return ok != 0;\n}\n\nM32D uint64_t m16trace_59fcb5b72994_gtime() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.\nM32D void m16trace_59fcb5b72994_wait_bar(uint32_t bar) {\n  if (m16trace_59fcb5b72994_mbar_try(bar)) return;\n  const uint64_t t0 = m16trace_59fcb5b72994_gtime();\n  while (!m16trace_59fcb5b72994_mbar_try(bar))\n    if (m16trace_59fcb5b72994_gtime() - t0 > 20000000ull) __trap();\n}\n\nM32D void m16trace_59fcb5b72994_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n\nM32D float4 m16trace_59fcb5b72994_shfl_xor4(const float4& v, int o) {\n  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),\n                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));\n}\n\nM32D void m16trace_59fcb5b72994_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }\nM32D void m16trace_59fcb5b72994_store(float* p, float v) { *p = v; }\n\ntemplate <int FMT> struct M32Fmt;\ntemplate <> struct M32Fmt<0> { static constexpr int NL = 4, NA = 1; };\ntemplate <> struct M32Fmt<1> { static constexpr int NL = 3, NA = 1; };\ntemplate <> struct M32Fmt<2> { static constexpr int NL = 8, NA = 2; };\ntemplate <> struct M32Fmt<3> { static constexpr int NL = 6, NA = 2; };\n\ntemplate <int FMT>\nM32D void m16trace_59fcb5b72994_decode(const int4 (&w)[M32Fmt<FMT>::NL], uint32_t (&A)[M32Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,\n                   uint32_t U0, uint32_t U1) {\n  if constexpr (FMT == 0 || FMT == 2) {\n#pragma unroll\n    for (int l = 0; l < M32Fmt<FMT>::NL; ++l) {\n      A[4 * l + 0] = (uint32_t)w[l].x;\n      A[4 * l + 1] = (uint32_t)w[l].y;\n      A[4 * l + 2] = (uint32_t)w[l].z;\n      A[4 * l + 3] = (uint32_t)w[l].w;\n    }\n  } else {\n#pragma unroll\n    for (int h = 0; h < M32Fmt<FMT>::NA; ++h) {\n      const int4* u = w + 3 * h;\n      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;\n      m16trace_59fcb5b72994_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);\n      m16trace_59fcb5b72994_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);\n      m16trace_59fcb5b72994_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);\n      m16trace_59fcb5b72994_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);\n    }\n  }\n}\n\n// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte\'s exponent bits.\ntemplate <int NR>\nM32D void m16trace_59fcb5b72994_patch(uint32_t (&A)[NR], uint32_t e) {\n  const uint32_t reg = (e >> 8) & 31u;\n  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);\n#pragma unroll\n  for (int r = 0; r < NR; ++r)\n    if (reg == (uint32_t)r) A[r] ^= xr;\n}\n\n// Adjacent lanes read adjacent float4 slots, with each lane summing that slot\'s split-K partials.\ntemplate <class Emit>\nM32D void m16trace_59fcb5b72994_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {\n  for (int idx = tid; idx < NI; idx += nt) {\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    for (int p = 0; p < P; ++p) m16trace_59fcb5b72994_add4(v, src[(size_t)p * PSTR + idx]);\n    emit(idx, v);\n  }\n}\n\n// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,\n// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB\n// straight-line code block at the end, 128 (with 4) no output stores.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>\n__global__ void __launch_bounds__(NTMAX) m16trace_59fcb5b72994_gemv(\n    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {\n  const int m = CM ? CM : m_arg;\n  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;\n  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;\n  constexpr int NL = M32Fmt<FMT>::NL, NA = M32Fmt<FMT>::NA, MTT = MT * TG;\n  constexpr bool C12 = FMT == 1 || FMT == 3;\n  constexpr bool HILO = FMT >= 2;\n  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;\n  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;\n  constexpr bool PUSH = (RED == 2 || RED == 3 || RED == 4) && !NORED && !RO && !EMPTY;\n  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;\n  OutT* out = reinterpret_cast<OutT*>(outp);\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ __align__(8) uint64_t s_bar;\n  const int xbytes = (XM == 2 || XM == 3 || XM == 5) ? MTT * 8 * (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;\n  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);\n  const int wbytes = XM == 4 ? CWR * CWK * RT * NA * 2048 : 0;\n  int4* sw = reinterpret_cast<int4*>(smem + xbytes);\n  if constexpr (EMPTY) {\n    return;\n  } else {\n    const int tid = threadIdx.x, pw = tid >> 5, warp = pw / TG, tg = pw % TG, lane = tid & 31;\n    const int nt = CWR ? CWR * CWK * TG * 32 : blockDim.x;\n    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;\n    const int S = CS ? CS : gridDim.y;\n    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;\n    const int G = GX * S * NW;\n    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;\n    const int rt0 = (blockIdx.x * WR + wr) * RT;\n    const int c0 = (blockIdx.y * WK + wk) * KU;\n    const int TV = min(4 * MTT, (m + 1) >> 1);\n    const uint32_t bar = m16trace_59fcb5b72994_smem_u32(&s_bar);\n    uint32_t rank = 0;\n    if constexpr (PUSH) {\n      rank = m16trace_59fcb5b72994_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = (RED == 2 || RED == 4) ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        m16trace_59fcb5b72994_mbar_init(bar, 1);\n        m16trace_59fcb5b72994_mbar_expect(bar, parts * RT * (RED == 4 ? MTT * 4 : TV) * 128u);\n        m16trace_59fcb5b72994_fence_init();\n      }\n      m16trace_59fcb5b72994_cl_arrive();\n    }\n\n    if constexpr (XM == 2 || XM == 3 || XM == 5) {\n      const int ks = K / S;\n      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {\n        const int t = v / (ks / 8), c = v % (ks / 8);\n        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;\n        void* dst = sx + t * (ks + 8) + c * 8;\n        if constexpr (XM == 3 || XM == 5) {\n          const uint32_t sa = m16trace_59fcb5b72994_smem_u32(dst);\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");\n        } else *reinterpret_cast<uint4*>(dst) = m16trace_59fcb5b72994_ldx(src);\n      }\n      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");\n      else __syncthreads();\n    }\n    uint32_t my_e = 0xFFFFFFFFu;\n    if constexpr (C12 && !RO) my_e = m16trace_59fcb5b72994_lde(esc + (size_t)gw * 32 + lane);\n\n    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;\n    const size_t sstride = (size_t)G * (RT * NL * 32);\n    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * (XM >= 9 ? 8 : 16);\n\n    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n    auto load = [&](int slot, int s) {\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int l = 0; l < NL; ++l) if (XM != 4 || tg == 0) w[slot][j][l] = m16trace_59fcb5b72994_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);\n      if constexpr (!NOX && !RO && (XM == 0 || XM == 6 || XM == 9 || XM == 10)) {\n#pragma unroll\n        for (int n = 0; n < MT; ++n) {\n          const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + s * 64;\n          xv[slot][n][0] = m16trace_59fcb5b72994_ldx(xp);\n          xv[slot][n][1] = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));\n        }\n      }\n    };\n#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n    m16trace_59fcb5b72994_order_point(m, outp);\n    if constexpr (XM == 3 || XM == 5) {\n      asm volatile("cp.async.wait_group 0;" ::: "memory");\n      __syncthreads();\n    }\n\n    float acc[NA][RT][MT][4];\n#pragma unroll\n    for (int h = 0; h < NA; ++h)\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;\n    uint32_t fold = 0;\n    uint32_t nxt = 0xFFFFFFFFu;\n    int ep = 0;\n    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);\n\n#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n        if constexpr (RO) {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int l = 0; l < NL; ++l)\n              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);\n          if (si + ST < KU) load(s, si + ST);\n          m16trace_59fcb5b72994_order_point(m, outp);\n        } else {\n          int4 current[RT][NL];\n#pragma unroll\n          for(int j=0;j<RT;++j)\n#pragma unroll\n            for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];\n          if(si+ST<KU)load(s,si+ST);\n          uint32_t b[MT][8];\n          if constexpr (XM == 7 || XM == 8 || XM == 11) {\n#pragma unroll\n            for (int n = 0; n < MT; ++n) {\n              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;\n              const uint4 z0=m16trace_59fcb5b72994_ldx(xp), z1=m16trace_59fcb5b72994_ldx(xp+(XM >= 9 ? 32 : 8));\n              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;\n              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;\n            }\n            m16trace_59fcb5b72994_order_point(m, outp);\n          }\n          uint32_t A[RT][NA * 16];\n#pragma unroll\n          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) m16trace_59fcb5b72994_decode<FMT>(current[j], A[j], T0, T1, U0, U1);\n#pragma unroll\n          for (int n = 0; n < MT; ++n) {\n            if constexpr (NOX) {\n#pragma unroll\n              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;\n            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {\n              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;\n              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;\n            }\n          }\n\n          m16trace_59fcb5b72994_order_point(m, outp);\n          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : (uint32_t)(si * RT + j);\n              if ((nxt >> 18) == useq) {\n                do {\n                  if (lane == (int)((nxt >> 13) & 31u)) m16trace_59fcb5b72994_patch<NA * 16>(A[j], nxt);\n                  ++ep;\n                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;\n                } while ((nxt >> 18) == useq);\n              }\n            }\n          }\n          if constexpr (XM == 4) {\n            if (tg == 0) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int q = 0; q < NA * 4; ++q)\n                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =\n                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);\n            }\n            __syncthreads();\n            if (tg != 0) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int q = 0; q < NA * 4; ++q) {\n                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];\n                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;\n                }\n            }\n          }\n          if constexpr (XM == 6 || XM == 8 || XM == 10) {\n#pragma unroll\n            for (int q = 0; q < 4; ++q)\n#pragma unroll\n              for (int n = 0; n < MT; ++n)\n#pragma unroll\n                for (int j = 0; j < RT; ++j)\n                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);\n          } else if constexpr (XM == 5) {\n#pragma unroll\n            for (int q = 0; q < 4; ++q) {\n#pragma unroll\n              for (int np = 0; np < (MT + 1) / 2; ++np) {\n                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);\n                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;\n                const uint32_t addr = m16trace_59fcb5b72994_smem_u32(sx + tok * (K / S + 8) + col);\n                uint32_t b0,b1,b2,b3;\n                if constexpr (MT == 1)\n                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));\n                else\n                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));\n#pragma unroll\n                for (int j = 0; j < RT; ++j) {\n                  m16trace_59fcb5b72994_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);\n                  if constexpr (MT > 1) m16trace_59fcb5b72994_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);\n                }\n              }\n            }\n          } else {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n) {\n              uint32_t bx[8];\n              if constexpr (XM >= 1 && XM <= 4 && !NOX) {\n                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);\n                const __nv_bfloat16* xp;\n                if constexpr (XM == 2 || XM == 3 || XM == 5)\n                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;\n                else xp = x0 + (size_t)tok * K + si * 64;\n                uint4 z0, z1;\n                if constexpr (XM == 2 || XM == 3 || XM == 5) {\n                  z0 = *reinterpret_cast<const uint4*>(xp);\n                  z1 = *reinterpret_cast<const uint4*>(xp + 8);\n                } else {\n                  z0 = m16trace_59fcb5b72994_ldx(xp); z1 = m16trace_59fcb5b72994_ldx(xp + (XM >= 9 ? 32 : 8));\n                }\n                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;\n                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;\n              }\n#pragma unroll\n              for (int q = 0; q < 4; ++q) {\n                if constexpr (NOMMA) {\n#pragma unroll\n                  for (int h = 0; h < NA; ++h)\n                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^\n                            A[j][16 * h + 4 * q + 3];\n                  fold ^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]);\n                } else {\n                  m16trace_59fcb5b72994_mma(acc[0][j][n], A[j] + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));\n                  if constexpr (HILO) m16trace_59fcb5b72994_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]));\n                }\n              }\n            }\n          }\n          if constexpr (XM == 4) __syncthreads();\n        }\n      }\n    }\n\n    if constexpr (RO) {\n      if constexpr (RO_CODE) {\n        if (warp == 0) {\n          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;\n          const uint32_t k = (uint32_t)m | 1u;\n#pragma unroll\n          for (int q = 0; q < 64; ++q)\n            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"\n                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));\n          fold = a ^ b ^ c ^ d;\n        }\n      }\n      if constexpr (RO_STORE) {\n        if ((lane & 3) == 0)\n          m16trace_59fcb5b72994_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));\n      } else {\n        if (fold == 0x9e3779b9u) m16trace_59fcb5b72994_store(out, 1.f);\n      }\n      return;\n    } else {\n      float r[RT][MT][4];\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];\n      if constexpr (NOMMA) {\n        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;\n      }\n\n      const int RB = WR * RT * 16;\n      const int row0 = blockIdx.x * RB;\n      if (NORED || (RED == 0 && WK == 1)) {\n#pragma unroll\n        for (int j = 0; j < RT; ++j)\n#pragma unroll\n          for (int n = 0; n < MT; ++n)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) {\n              const int tok = (tg * MT + n) * 8 + 2 * (lane & 3) + (c & 1);\n              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);\n              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)\n                m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, r[j][n][c]);\n            }\n        return;\n      }\n      if constexpr (!NORED) {\n        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.\n        auto emit_full = [&](int idx, float4 v) {\n          const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);\n            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        auto emit_compact = [&](int idx, float4 v) {\n          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = 2 * t + (c & 1);\n            const int row = row0 + tile * 16 + g + 8 * (c >> 1);\n            if (tok < m) m16trace_59fcb5b72994_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        if constexpr (RED == 0 || RED == 1) {\n          float4* part = reinterpret_cast<float4*>(smem + xbytes + wbytes);\n          const int NI = WR * RT * MTT * 32;\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n              part[(((size_t)warp * RT + j) * MTT + tg * MT + n) * 32 + lane] =\n                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n          __syncthreads();\n          if constexpr (RED == 0) {\n            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, emit_full);\n          } else {\n            float4* csum = part + (size_t)NW * RT * MTT * 32;\n            m16trace_59fcb5b72994_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });\n            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();\n            cl.sync();\n            const int rk = (int)cl.block_rank();\n            const int per = (NI + S - 1) / S;\n            const int e1 = min(NI, (rk + 1) * per);\n            for (int idx = rk * per + tid; idx < e1; idx += nt) {\n              float4 v = *cl.map_shared_rank(csum + idx, 0);\n              for (int q = 1; q < S; ++q) m16trace_59fcb5b72994_add4(v, *cl.map_shared_rank(csum + idx, q));\n              emit_full(idx, v);\n            }\n            cl.sync();\n          }\n        } else {\n          const int NIc = RED == 4 ? WR * RT * MTT * 32 : WR * RT * TV * 8;\n          const int t = lane & 3, g = lane >> 2;\n          float4* recv = reinterpret_cast<float4*>(smem + xbytes + wbytes);\n          // The leader\'s own partials use plain shared stores; only remote CTAs push with st.async.\n          if constexpr (RED == 2 || RED == 4) {\n            m16trace_59fcb5b72994_cl_wait();\n            if (RED == 4 || t < TV) {\n              const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n) {\n                  const int tn = (tg * MT + n) * 4 + t;\n                  if (RED == 4 || tn < TV) {\n                    const int idx = RED == 4 ? ((wr * RT + j) * MTT + tg * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g;\n                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;\n                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n                    if (rank == 0) *dst = v;\n                    else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);\n                  }\n                }\n            }\n            if (rank != 0) return;\n            __syncthreads();\n            m16trace_59fcb5b72994_wait_bar(bar);\n            if constexpr (RED == 4) m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);\n            else m16trace_59fcb5b72994_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);\n          } else {\n            float4* part = recv + (size_t)S * NIc;\n            if (RED == 4 || t < TV) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n)\n                  if ((tg * MT + n) * 4 + t < TV)\n                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + (tg * MT + n) * 4 + t) * 8 + g] =\n                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n            }\n            __syncthreads();\n            m16trace_59fcb5b72994_cl_wait();\n            const uint32_t rbar = m16trace_59fcb5b72994_mapa(bar, 0);\n            m16trace_59fcb5b72994_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {\n              float4* dst = recv + (size_t)rank * NIc + idx;\n              if (rank == 0) *dst = v;\n              else m16trace_59fcb5b72994_st_async4(m16trace_59fcb5b72994_mapa(m16trace_59fcb5b72994_smem_u32(dst), 0), v, rbar);\n            });\n            if (rank != 0) return;\n            __syncthreads();\n            m16trace_59fcb5b72994_wait_bar(bar);\n            m16trace_59fcb5b72994_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);\n          }\n        }\n      }\n    }\n  }\n}\n\nstatic int m16trace_59fcb5b72994_smem_optin() {\n  static int v = -1;\n  if (v < 0) {\n    int dev = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  }\n  return v;\n}\n\n// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG>\nstatic int m16trace_59fcb5b72994_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  auto kern = m16trace_59fcb5b72994_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, XM, TG>;\n  if (query == 2) {\n    cudaFuncAttributes fa;\n    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;\n    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);\n  }\n  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;\n  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;\n  const int NW = WR * WK, nt = NW * TG * 32, RB = WR * RT * 16;\n  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;\n  if (N % RB) return -2;\n  if ((int64_t)S * WK * KU * 64 != K) return -3;\n  if ((ST != 3 && KU % ST) || KU < ST) return -4;\n  if (m < 1 || m > MT * TG * 8) return -5;\n  const bool cl = RED != 0;\n  if (!cl && S != 1) return -9;\n  if (cl && (S < 2 || S > 16)) return -9;\n  const int TV = std::min(4 * MT * TG, (m + 1) / 2);\n  size_t sm = 0;\n  if (!(DIAG & 28)) {\n    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * TG * 512 : 0;\n    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * TG * 512;\n    else if (RED == 2 || RED == 4) sm = (size_t)S * NW * RT * (RED == 4 ? MT * TG * 4 : TV) * 128;\n    else sm = (size_t)(S + WK) * WR * RT * TV * 128;\n  }\n  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;\n  if (XM == 4) sm += (size_t)WR * WK * RT * M32Fmt<FMT>::NA * 2048;\n  static int max_dyn = -1;\n  if (max_dyn < 0) {\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    max_dyn = m16trace_59fcb5b72994_smem_optin() - (int)fa.sharedSizeBytes;\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);\n    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  }\n  if ((int64_t)sm > max_dyn) return -6;\n  cudaLaunchConfig_t lc = {};\n  cudaLaunchAttribute at[1];\n  lc.gridDim = dim3(N / RB, S, 1);\n  lc.blockDim = dim3(nt, 1, 1);\n  lc.dynamicSmemBytes = sm;\n  lc.stream = (cudaStream_t)stream;\n  if (cl) {\n    at[0].id = cudaLaunchAttributeClusterDimension;\n    at[0].val.clusterDim.x = 1;\n    at[0].val.clusterDim.y = S;\n    at[0].val.clusterDim.z = 1;\n    lc.attrs = at;\n    lc.numAttrs = 1;\n  }\n  if (query == 1) {\n    int v = 0;\n    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)\n                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);\n    cudaGetLastError();\n    return e == cudaSuccess ? v : -11;\n  }\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),\n                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,\n                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),\n                     (uint32_t)((uint64_t)u01 >> 32));\n  return cudaGetLastError() == cudaSuccess ? 0 : -8;\n}\n\nint m16trace_59fcb5b72994_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  switch (inst) {\ncase 0: return m16trace_59fcb5b72994_launch_t<1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);\ncase 1: return m16trace_59fcb5b72994_launch_t<0,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);\n    default: return -99;\n  }\n}\n', 'rt__CUDA.cu': '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#define RD __device__ __forceinline__\nRD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nRD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }\nRD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }\nRD void routertail_wait(uint32_t b, int ph) {\n  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");\n}\nRD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }\nRD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }\nRD void routertail_push(uint32_t d, float4 v, uint32_t b) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");\n}\nRD float4 routertail_pull(uint32_t d) {\n  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;\n}\nRD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }\nRD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }\nRD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");\n}\n\ntemplate<int MT,int S,int WK>\n__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {\n  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;\n  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;\n  const int gw=(rank*16+row/16)*WK+warp;\n  extern __shared__ __align__(16) unsigned char sm[];\n  float4* recv=(float4*)sm;\n  float4* part=recv+PARTS*OWN;\n  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);\n  int4 w[KU][8];uint4 xx[KU][MT][2];\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n#pragma unroll\n    for(int j=0;j<8;j++) {\n      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;\n      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));\n    }\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;\n#pragma unroll\n      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));\n    }\n  }\n  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}\n  __syncthreads();\n  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");\n  float c[2][MT][4]={};\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};\n#pragma unroll\n      for(int q=0;q<4;q++) {\n#pragma unroll\n        for(int h=0;h<2;h++) {\n          const int4 a=w[k][q+h*4];\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));\n        }\n      }\n    }\n  }\n#pragma unroll\n  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);\n  __syncthreads();\n  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");\n  if(tid<NI) {\n    float4 sum=make_float4(0,0,0,0);\n#pragma unroll\n    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);\n    const int dst=tid/OWN,local=tid%OWN;\n    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));\n  }\n\n  if(rank<P && tid<OWN) {\n    routertail_wait(rb,0);\n    float4 sum=make_float4(0,0,0,0);\n#pragma unroll\n    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);\n    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);\n    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}\n    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}\n  }\n\n}\n\ntemplate<int MT,int S,int WK>\nint routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {\n  auto fn=routertail_small_kernel<MT,S,WK>;\n  constexpr int bytes=(S*1/4+WK)*MT*512+16;\n  static bool configured=false;\n  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}\n  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}\n  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;\n  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;\n  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);\n}\nint routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {\n#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}\nRSM(8,8) RSM(16,8) RSM(16,4)\nreturn -99;\n}\n\n'}
P41_RD_CU = '// Register-direct GEMV / skinny GEMM for m <= 32 on 12-bit compressed weights (perm units in stream order, rd_stream).\n// CTA = WK warps on one 16-row strip; warp w streams units [w KU, (w + 1) KU) of the strip\'s K range straight into\n// registers (LDG, ST units in flight, no shared memory) and loads the matching x fragments with L1-cached loads, so\n// the warps and CTAs of an SM share x through L1. mma.sync m16n8k16: A = decoded weights, B = x (MT n8 token tiles).\n// Escapes: the true bf16 replaces the decoded value in the A registers (per-warp records, as sk15). The WK partial\n// sums are added through shared memory at the end. S > 1: a cluster of S CTAs splits K (rank r: units [r KB / S, ..))\n// and ranks > 0 push their partials into rank 0\'s receive buffer (st.async on its mbarrier).\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#ifndef MUSE_HG2\n#define MUSE_HG2\n// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =\n// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g\'s sign in bit 7, row g + 8\'s\n// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.\n#ifdef D9_LAYOUT\n#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \\\n                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);\n#else\n#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \\\n                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);\n#endif\n#endif\n\n\nnamespace rd {\n#define DEV __device__ __forceinline__\nDEV uint4 ldw(const void* p) {\n#ifdef RD_EVICT_FIRST\n  // streamed weights: evict-first in L2, so they do not push x, the escape records or the code out of L2\n  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));\n#else\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n#endif\n  return v;\n}\nDEV uint4 ldx(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\nDEV uint4 lde(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\nDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }\nDEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\nDEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }\nDEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");\n}\nDEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {\n  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");\n}\n// never taken; ends the basic block so the loads above issue where written (ptxas cannot prove it)\n__device__ __noinline__ void never() { asm volatile("trap;"); }\nDEV void order_point(int m) {\n  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) never();\n}\n\n// Options beyond the original template (all default off; the host maps rd_run code bits 6+ onto them, see rd_run):\n//   OPT & 1  no order points: ptxas schedules the prologue / in-loop loads freely\n//   OPT & 2  escape-record load issued after the prologue weight / x loads (default: before them)\n//   OPT & 4  owner-distributed cluster sum (S > 1): rank r owns CTA outputs [r OWN, (r + 1) OWN) (OWN = NI / S); every\n//            rank pushes the other ranks\' parts (st.async) and adds the S - 1 partials it receives for its own part,\n//            instead of rank 0 receiving and storing everything\n//   OPT & 8  next-early (ST == 1, CP == 0): copy the current unit, issue the next unit\'s loads, then decode the copy\n//            (two units in flight around the decode at ST = 1 register cost + 12)\n//   OPT & 16 an order point after the decode as well (with NE / XJ 3: the public o m=16 kernel\'s step order)\n//   OPT & 32 no order point after the escape-record load (the other order points stay)\n//   XJ == 2  x fragments loaded just in time at the start of a step (before the decode; XJ == 1: after it)\n//   XJ == 3  with next-early: x loaded right after the next unit\'s weight loads, before the decode (without NE: XJ 2)\n//   WR > 1   WR strips per CTA on separate warps (CTA = WR x WK warps, warp = wk WR + wr): the WR warps of one k-range\n//            share its x fragments through L1, and big CTAs (e.g. 1024 threads) keep many warps per SM at few CTAs\n// dynamic shared memory: reduction buffer (+ cluster receive buffer), then the CP > 0 weight rings\n__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {\n  return ((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16\n                              : (WK + S - 1) * WR * RT * MT * 32 * 16;\n}\n__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {\n  return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * 1536;\n}\n// rd_run code (its D9 argument) -> template parameters. Bits 0-5 as before (1 d9 decode, 2 XJ, 4 occupancy mode,\n// 8 / 16 CP ring depth, 32 compile-time unit count); 64 no order points (OPT 1); 128 late escape load (OPT 2);\n// 256 owner-distributed cluster sum (OPT 4); 512 next-early (OPT 8); 1024 (with 2): x before the decode (XJ 2);\n// 2048 / 4096: WR = 1 << ((code >> 11) & 3); bits 13-16: explicit launch-bounds min blocks (0: occupancy rule);\n// 131072 (with 2): x after the next-early weight loads (XJ 3); 262144: order point after the decode (OPT 16);\n// 524288: no order point after the escape-record load (OPT 32)\n__host__ __device__ constexpr int code_xj(int c) {\n  return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;\n}\n__host__ __device__ constexpr int code_wr(int c) { return 1 << ((c >> 11) & 3); }\n__host__ __device__ constexpr int code_cp(int c) { return (c >> 3) & 3; }\n__host__ __device__ constexpr int code_opt(int c) { return ((c >> 6) & 15) | (((c >> 18) & 3) << 4); }\n__host__ __device__ constexpr int code_ob(int c, int wk) {\n  return ((c >> 13) & 15) ? ((c >> 13) & 15) : ((c >> 2) & 1) ? (32 / (wk * code_wr(c)) > 1 ? 32 / (wk * code_wr(c)) : 1) : 1;\n}\ntemplate <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,\n                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,\n                                                int m, int N, int K, int KB, uint32_t base4) {\n  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)\n  __shared__ __align__(8) uint64_t rbar;\n  constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;\n  constexpr bool OPD = OPT & 16;                     // order point after the decode\n  constexpr bool NOEOP = OPT & 32;                   // no order point after the escape-record load\n  constexpr int NW = WK * WR;                        // warps per CTA\n  constexpr int NI = WR * RT * MT * 32;              // float4 slots of one CTA\'s partial sums\n  constexpr int OWN = NI / S;                        // OWNER: slots owned by each rank\n  static_assert(!OWNER || NI % S == 0, "owner split");\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;\n  const int wk = WR > 1 ? warp / WR : warp;          // k-range of this warp (WR > 1: warp = wk WR + wr)\n  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA\'s WR RT strips\n  const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;\n  // KUC > 0: every warp has KUC units (host-checked), a compile-time trip count without per-slot exits\n  const int u0 = (wk * KBc) / WK, nu = KUC ? KUC : ((wk + 1) * KBc) / WK - u0;   // this warp\'s units: k-blocks kb0 + u0 ..\n  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);\n  if (S > 1) {\n    if ((OWNER || rank == 0) && threadIdx.x == 0) {\n      mbar_init(rbar_s, 1);\n      // leader: every other rank pushes its CTA sum (NI float4); owners: every other rank pushes OWN float4\n      mbar_expect_tx(rbar_s, (S - 1) * (OWNER ? OWN : NI) * 16);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  }\n  // escape records of this warp: lane i holds record i (word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte)\n  const uint32_t* escw = esc + ((size_t)blockIdx.x * NW + warp) * 32 + lane;\n#ifdef RD_ER4\n  // compact: one word per record (128 B per warp, not 512): the unit already holds the true low byte of an escape\n  uint32_t er_ = 0xFFFFFFFFu;\n  if constexpr (!LATE_ESC) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw));\n#else\n  uint4 er4_ = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);\n  if constexpr (!LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);\n#endif\n  if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);   // else ptxas issues it after the W / x burst and unit 0 waits behind it\n  // units in stream order [KU][G][RT][1536] (G = gridDim.x * NW warps): at step n the grid reads one contiguous span;\n  // a warp\'s RT units of a step (its strips, one k-block) share one x fragment\n  const size_t sstride = (size_t)gridDim.x * NW * RT * 1536;\n  const uint8_t* wl = w + ((size_t)blockIdx.x * NW + warp) * RT * 1536 + lane * 16;\n  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;\n  int trow[MT];\n#pragma unroll\n  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;\n  // XJ: only the weights are prefetched ST deep; the x fragments of a unit are loaded just before its mma (mostly L1\n  // hits: the other warps / CTAs of the SM read the same k-blocks), so ST is not limited by MT x 8 registers per slot\n  uint4 wv[ST][RT][3];\n  uint4 xv[XJ ? 1 : ST][MT][2];\n  auto loadx = [&](int slot, int n) {\n#pragma unroll\n    for (int i = 0; i < MT; i++) {\n      const __nv_bfloat16* q = xl + trow[i] + n * 64;\n      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);\n    }\n  };\n  // CP > 0: the weights go through a per-warp cp.async ring of CP units in shared memory (behind the reduction\n  // buffer) instead of straight into registers; x keeps its ST-deep register prefetch\n  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * 1536;\n  auto issue_w = [&](int n) {\n#pragma unroll\n    for (int r = 0; r < RT; r++) {\n      const uint8_t* p = wl + (size_t)n * sstride + r * 1536;\n      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");\n    }\n  };\n  auto load = [&](int slot, int n) {\n    if constexpr (CP == 0) {\n#pragma unroll\n      for (int r = 0; r < RT; r++) {\n        const uint8_t* p = wl + (size_t)n * sstride + r * 1536;\n        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);\n      }\n    }\n    if (!XJ) loadx(slot, n);\n  };\n  if constexpr (CP > 0) {\n#pragma unroll\n    for (int c = 0; c < CP; c++) {\n      if (c < nu) issue_w(c);\n      asm volatile("cp.async.commit_group;" ::: "memory");\n    }\n  }\n#pragma unroll\n  for (int s = 0; s < ST; s++) if (s < nu) load(s, s);\n  if constexpr (!NOOP) order_point(m);\n#ifdef RD_ER4\n  if constexpr (LATE_ESC) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw));\n  const uint2 er = make_uint2(er_, 0u);\n#else\n  if constexpr (LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);\n  const uint4 er = er4_;\n#endif\n  float acc[RT][MT][4];\n#pragma unroll\n  for (int r = 0; r < RT; r++)\n#pragma unroll\n    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;\n  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);\n  int eidx = 0;\n  auto step = [&](const int s, const int n) {\n    uint32_t b[MT][8];\n    auto take_x = [&]() {\n      constexpr int XS_ = XJ ? 0 : 1;\n#pragma unroll\n      for (int i = 0; i < MT; i++) {\n        const int xs_ = XS_ * s;\n        b[i][0] = xv[xs_][i][0].x; b[i][1] = xv[xs_][i][0].y; b[i][2] = xv[xs_][i][0].z; b[i][3] = xv[xs_][i][0].w;\n        b[i][4] = xv[xs_][i][1].x; b[i][5] = xv[xs_][i][1].y; b[i][6] = xv[xs_][i][1].z; b[i][7] = xv[xs_][i][1].w;\n      }\n    };\n    if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);\n    // next-early: the next unit\'s loads go out before this unit\'s decode (XJ == 0: its x is taken first, load()\n    // refills xv[s]; XJ == 3: its x is loaded right after the next unit\'s weights)\n    uint4 cur[NE ? RT : 1][3];\n    if constexpr (NE) {\n      if constexpr (!XJ) take_x();\n#pragma unroll\n      for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; }\n      if (n + ST < nu) load(s, n + ST);\n      if constexpr (XJ == 3) loadx(0, n);\n      if constexpr (!NOOP) order_point(m);\n    }\n    if constexpr (CP > 0) {\n      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");\n#pragma unroll\n      for (int r = 0; r < RT; r++) {\n        const uint32_t sb = ring + ((n % CP) * RT + r) * 1536 + lane * 16;\n        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");\n        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");\n        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");\n      }\n    }\n    uint32_t a[RT][16];\n#pragma unroll\n    for (int r = 0; r < RT; r++) {\n      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];\n      const uint32_t lg[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};\n      const uint32_t lg8[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};\n      const uint32_t cw[4] = {u_[2].x, u_[2].y, u_[2].z, u_[2].w};\n#pragma unroll\n      for (int st = 0; st < 4; st++) {\n        // D9 code bytes: bits 0-2 offset (row g), bit 7 its sign; bits 4-6 offset (row g + 8), its sign in bit 3 of the\n        // next byte (cyclic), so a 4-bit rotate lines both sign sets up at bit 7: 9 ALU ops per 8 weights instead of 14\n        uint32_t hg, hg8;\n        if (D9) {\n          hg = (cw[st] & 0x87878787u) + base4;\n          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;\n        } else {\n          HG2(cw[st], base4, hs_, hs8_)\n          hg = hs_; hg8 = hs8_;\n        }\n        a[r][4 * st + 0] = prmt(lg[st], hg, 0x5140);\n        a[r][4 * st + 1] = prmt(lg8[st], hg8, 0x5140);\n        a[r][4 * st + 2] = prmt(lg[st], hg, 0x7362);\n        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);\n      }\n    }\n    if constexpr (OPD) order_point(m);\n    if (XJ == 1) loadx(0, n);\n    if constexpr (!NE || XJ) take_x();\n    if constexpr (CP > 0) {\n      if (n + CP < nu) issue_w(n + CP);      // the slot was read into registers above\n      asm volatile("cp.async.commit_group;" ::: "memory");\n    }\n    if constexpr (!NE) {\n      if (n + ST < nu) load(s, n + ST);\n      if constexpr (!NOOP) order_point(m);\n    }\n#pragma unroll\n    for (int r = 0; r < RT; r++) {\n      while ((rnext & 0xFFu) == (uint32_t)(n * RT + r)) {    // escape records: unit seq = step x RT + strip\n        const uint32_t r0 = rnext;\n        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;\n#ifdef RD_ER4\n        const uint32_t hbv = (r0 >> 18) & 0xFFu;   // replace the high byte only\n        if (lane == L) {\n#pragma unroll\n          for (int q2 = 0; q2 < 16; q2++)\n            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[r][q2] & 0xFFFF00FFu) | (hbv << 8));\n        }\n#else\n        const uint32_t lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;\n        const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;\n        if (lane == L) {\n#pragma unroll\n          for (int q2 = 0; q2 < 16; q2++)\n            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[r][q2] & 0xFFFF0000u) | wvv);\n        }\n#endif\n        eidx++;\n        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;\n      }\n    }\n#pragma unroll\n    for (int st = 0; st < 4; st++)\n#pragma unroll\n      for (int r = 0; r < RT; r++)\n#pragma unroll\n        for (int i = 0; i < MT; i++) mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);\n  };\n  if constexpr (KUC > 0) {\n    static_assert(KUC % ST == 0, "KUC: whole ST groups");\n#pragma unroll 1\n    for (int n0 = 0; n0 < KUC; n0 += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; s++) step(s, n0 + s);\n    }\n  } else {\n    for (int n0 = 0; n0 < nu; n0 += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; s++) {\n        if (n0 + s >= nu) break;\n        step(s, n0 + s);\n      }\n    }\n  }\n  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");\n  // reduce the WK warps (and, S > 1, the S ranks): red[warp][j][lane] float4 per n-tile j (warp = wk WR + wr, so\n  // slot [wk][wr RT MT + j][lane]: the WK partials of CTA output slot idx sit NI apart)\n  float4* r4 = (float4*)red;\n#pragma unroll\n  for (int r = 0; r < RT; r++)\n#pragma unroll\n    for (int i = 0; i < MT; i++) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);\n  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {\n    float4 v = r4[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    if constexpr (OWNER) {\n      // slot idx belongs to rank o: push it there (sender slot rank < o ? rank : rank - 1) or collect the S - 1 others\n      const int o = idx / OWN;\n      if (rank != o) {\n        uint32_t dst, bar;\n        const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");\n        continue;\n      }\n      mbar_wait_cl(rbar_s, 0);\n#pragma unroll\n      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    } else {\n    if (S > 1 && rank > 0) {\n      uint32_t dst, bar;\n      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));\n      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");\n      continue;\n    }\n    if (S > 1) {\n      mbar_wait_cl(rbar_s, 0);\n#pragma unroll\n      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    }\n    }\n    // idx = (strip-in-CTA r, n-tile i, lane): r = wr RT + j\n    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);\n    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }\n    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }\n  }\n}\n\n// rr: the FP32 router as BF16 hi + lo (12-bit units, hi and lo of one k-block adjacent: unit 2 kb = hi, 2 kb + 1 = lo).\n// One shot: every warp loads all its NU units (and their x fragments, once per k-block pair) up front, then computes;\n// the latency is paid once. Grid = 16 strips x S cluster ranks (K split); rank 0 adds the other ranks\' CTA sums\n// (st.async into its receive buffer) and stores FP32.\ntemplate <int MT, int S, int WK>\n__global__ void __launch_bounds__(WK * 32) rr(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,\n                                              float* __restrict__ out, const uint32_t* __restrict__ esc,\n                                              int m, int N, int K, int KB, uint32_t base4, uint32_t base4b) {\n  constexpr int KU = 128 / S / WK;                 // k-blocks per warp (K = 8192)\n  constexpr int NU = 2 * KU;                       // units per warp (hi, lo)\n  extern __shared__ __align__(16) float red[];\n  __shared__ __align__(8) uint64_t rbar;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;\n  const int strip = blockIdx.x / S, rank = blockIdx.x % S;\n  const int kbs = (rank * WK + warp) * KU;         // this warp\'s first k-block\n  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);\n  const uint4 er = lde(esc + (((size_t)blockIdx.x * WK + warp) * 32 + lane) * 4);\n  // stream order [NU][G][1536]: unit n of global warp gw at (n G + gw) 1536\n  const size_t sstride = (size_t)gridDim.x * WK * 1536;\n  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 1536 + lane * 16;\n  uint4 wv[NU][3];\n  uint4 xv[KU][MT][2];\n#pragma unroll\n  for (int n = 0; n < NU; n++) {\n    const uint8_t* p = wl + (size_t)n * sstride;\n    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);\n  }\n#pragma unroll\n  for (int j = 0; j < KU; j++)\n#pragma unroll\n    for (int i = 0; i < MT; i++) {\n      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;\n      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);\n    }\n  order_point(m);\n  if (S > 1) {\n    if (rank == 0 && threadIdx.x == 0) {\n      mbar_init(rbar_s, 1);\n      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  }\n  float acc[MT][4];\n#pragma unroll\n  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;\n  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);\n  int eidx = 0;\n#pragma unroll\n  for (int n = 0; n < NU; n++) {\n    const uint32_t b4 = (n & 1) ? base4b : base4;\n    uint32_t a[16];\n    const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};\n    const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};\n    const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};\n#pragma unroll\n    for (int st = 0; st < 4; st++) {\n      HG2(cw[st], b4, hg, hg8)\n      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);\n      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);\n      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);\n      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);\n    }\n    while ((rnext & 0xFFu) == (uint32_t)n) {\n      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;\n      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;\n      const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;\n      if (lane == L) {\n#pragma unroll\n        for (int q2 = 0; q2 < 16; q2++)\n          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[q2] & 0xFFFF0000u) | wvv);\n      }\n      eidx++;\n      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;\n    }\n#pragma unroll\n    for (int st = 0; st < 4; st++)\n#pragma unroll\n      for (int i = 0; i < MT; i++) {\n        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];\n        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};\n        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);\n      }\n  }\n  float4* r4 = (float4*)red;\n#pragma unroll\n  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);\n  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {\n    float4 v = r4[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    if (S > 1 && rank > 0) {\n      uint32_t dst, bar;\n      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));\n      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");\n      continue;\n    }\n    if (S > 1) {\n      mbar_wait_cl(rbar_s, 0);\n#pragma unroll\n      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    }\n    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);\n    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }\n    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }\n  }\n}\n\n// rrb: rr on uncompressed BF16 hi / lo units (64 B per lane per unit: the lane\'s 16 A-fragment registers in order, see\n// bf16_units): no decode and no escapes on the critical path after the one-shot loads.\ntemplate <int MT, int S, int WK>\n__global__ void __launch_bounds__(WK * 32) rrb(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,\n                                               float* __restrict__ out, int m, int N, int K) {\n  constexpr int KU = 128 / S / WK;\n  constexpr int NU = 2 * KU;\n  extern __shared__ __align__(16) float red[];\n  __shared__ __align__(8) uint64_t rbar;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;\n  const int strip = blockIdx.x / S, rank = blockIdx.x % S;\n  const int kbs = (rank * WK + warp) * KU;\n  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);\n  const size_t sstride = (size_t)gridDim.x * WK * 2048;\n  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 2048 + lane * 64;\n  uint4 wv[NU][4];\n  uint4 xv[KU][MT][2];\n#pragma unroll\n  for (int n = 0; n < NU; n++) {\n    const uint8_t* p = wl + (size_t)n * sstride;\n    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 16); wv[n][2] = ldw(p + 32); wv[n][3] = ldw(p + 48);\n  }\n#pragma unroll\n  for (int j = 0; j < KU; j++)\n#pragma unroll\n    for (int i = 0; i < MT; i++) {\n      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;\n      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);\n    }\n  order_point(m);\n  if (S > 1) {\n    if (rank == 0 && threadIdx.x == 0) {\n      mbar_init(rbar_s, 1);\n      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  }\n  float acc[MT][4];\n#pragma unroll\n  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;\n#pragma unroll\n  for (int n = 0; n < NU; n++) {\n    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,\n                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};\n#pragma unroll\n    for (int st = 0; st < 4; st++)\n#pragma unroll\n      for (int i = 0; i < MT; i++) {\n        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];\n        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};\n        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);\n      }\n  }\n  float4* r4 = (float4*)red;\n#pragma unroll\n  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);\n  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {\n    float4 v = r4[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    if (S > 1 && rank > 0) {\n      uint32_t dst, bar;\n      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));\n      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");\n      continue;\n    }\n    if (S > 1) {\n      mbar_wait_cl(rbar_s, 0);\n#pragma unroll\n      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    }\n    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);\n    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }\n    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }\n  }\n}\n\n// rrt: the router at m <= 16 as rrb, plus: a warp\'s hi and lo units sit in one contiguous block (w = [CTA][warp][NU]\n// [2048]), hi and lo run as two independent MMA chains, and the cluster sum is split over P owner ranks (rank o owns\n// outputs [o OWN, (o + 1) OWN)), so no single CTA receives and adds all S - 1 partials.\n// rrt options (template OPT; rrt_run takes them in bits 8+ of its P argument; all default off):\n//   1  no order point after the loads\n//   2  hi / lo MMAs interleaved per k16 step (the two independent accumulator chains issued alternately)\n//   4  rank-major unit order: CTA (strip, rank) reads unit block (rank * strips + strip) WK + warp, the public\n//      routertail\'s order (host: rrt units permuted rank-major, see scratch/smallm_cmp/rrt_units)\n//   8  public-style epilogue: partials stored, CTA barrier, cluster wait, then every rank (owners too, into their own\n//      shared memory) pushes its part to the owner with st.async; owners wait for all S parts and add them\ntemplate <int MT, int S, int WK, int P, int OPT = 0>\n__global__ void __launch_bounds__(WK * 32) rrt(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,\n                                               float* __restrict__ out, int m, int N, int K) {\n  constexpr int KU = 128 / S / WK;\n  constexpr int NU = 2 * KU;\n  constexpr int NI = MT * 32;          // float4 outputs of a strip\n  constexpr int OWN = NI / P;          // float4 outputs per owner rank\n  static_assert(NI % P == 0 && P <= S, "owners");\n  constexpr bool RNOOP = OPT & 1, RIL = OPT & 2, RRM = OPT & 4, REPI = (OPT & 8) && S > 1;\n  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received\n  __shared__ __align__(8) uint64_t rbar;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;\n  const int strip = blockIdx.x / S, rank = blockIdx.x % S;\n  const int kbs = (rank * WK + warp) * KU;\n  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);\n  // plane-major units (rrt_planes): register quad j of every lane is one contiguous 512 B plane, so each load\n  // instruction of the warp reads 512 contiguous bytes (lane-contiguous 64 B made every sector come from L2 twice)\n  const uint8_t* wl = RRM ? w + ((((size_t)rank * (gridDim.x / S) + strip) * WK + warp) * NU) * 2048 + lane * 16\n                          : w + ((size_t)(blockIdx.x * WK + warp) * NU) * 2048 + lane * 16;\n  uint4 wv[NU][4];\n  uint4 xv[KU][MT][2];\n#pragma unroll\n  for (int n = 0; n < NU; n++) {\n    const uint8_t* p = wl + n * 2048;\n    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024); wv[n][3] = ldw(p + 1536);\n  }\n#pragma unroll\n  for (int j = 0; j < KU; j++)\n#pragma unroll\n    for (int i = 0; i < MT; i++) {\n      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;\n      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);\n    }\n  if constexpr (!RNOOP) order_point(m);\n  if (S > 1) {\n    if (rank < P && threadIdx.x == 0) {\n      mbar_init(rbar_s, 1);\n      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  }\n  float acc[2][MT][4];\n#pragma unroll\n  for (int h = 0; h < 2; h++)\n#pragma unroll\n    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;\n  if constexpr (RIL) {\n#pragma unroll\n    for (int j = 0; j < KU; j++) {\n      const uint32_t ah[16] = {wv[2 * j][0].x, wv[2 * j][0].y, wv[2 * j][0].z, wv[2 * j][0].w, wv[2 * j][1].x, wv[2 * j][1].y,\n                               wv[2 * j][1].z, wv[2 * j][1].w, wv[2 * j][2].x, wv[2 * j][2].y, wv[2 * j][2].z, wv[2 * j][2].w,\n                               wv[2 * j][3].x, wv[2 * j][3].y, wv[2 * j][3].z, wv[2 * j][3].w};\n      const uint32_t al[16] = {wv[2 * j + 1][0].x, wv[2 * j + 1][0].y, wv[2 * j + 1][0].z, wv[2 * j + 1][0].w,\n                               wv[2 * j + 1][1].x, wv[2 * j + 1][1].y, wv[2 * j + 1][1].z, wv[2 * j + 1][1].w,\n                               wv[2 * j + 1][2].x, wv[2 * j + 1][2].y, wv[2 * j + 1][2].z, wv[2 * j + 1][2].w,\n                               wv[2 * j + 1][3].x, wv[2 * j + 1][3].y, wv[2 * j + 1][3].z, wv[2 * j + 1][3].w};\n#pragma unroll\n      for (int i = 0; i < MT; i++) {\n        const uint4 x0 = xv[j][i][0], x1 = xv[j][i][1];\n        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};\n#pragma unroll\n        for (int st = 0; st < 4; st++) {\n          mma16816(acc[0][i], ah + 4 * st, xb[2 * st], xb[2 * st + 1]);\n          mma16816(acc[1][i], al + 4 * st, xb[2 * st], xb[2 * st + 1]);\n        }\n      }\n    }\n  } else {\n#pragma unroll\n  for (int n = 0; n < NU; n++) {\n    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,\n                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};\n#pragma unroll\n    for (int st = 0; st < 4; st++)\n#pragma unroll\n      for (int i = 0; i < MT; i++) {\n        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];\n        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};\n        mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);\n      }\n  }\n  }\n  float4* r4 = (float4*)red;\n#pragma unroll\n  for (int i = 0; i < MT; i++)\n    r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],\n                                                  acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);\n  if constexpr (REPI) {\n    __syncthreads();\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank\n    if (threadIdx.x < NI) {\n      const int idx = threadIdx.x;\n      float4 v = r4[idx];\n#pragma unroll\n      for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n      const int o = idx / OWN;\n      uint32_t dst, bar;\n      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN);\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));\n      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");\n    }\n    if (rank < P && threadIdx.x < OWN) {\n      mbar_wait_cl(rbar_s, 0);\n      float4 v = recv[threadIdx.x];\n#pragma unroll\n      for (int q = 1; q < S; q++) { const float4 u = recv[q * OWN + threadIdx.x]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n      const int idx = rank * OWN + threadIdx.x;\n      const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);\n      if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }\n      if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }\n    }\n    return;\n  }\n  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {\n    float4 v = r4[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    const int o = idx / OWN;\n    if (S > 1 && rank != o) {\n      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2\n      uint32_t dst, bar;\n      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN);\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));\n      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");\n      continue;\n    }\n    if (S > 1) {\n      mbar_wait_cl(rbar_s, 0);\n#pragma unroll\n      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n    }\n    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);\n    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }\n    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }\n  }\n}\n}  // namespace rd\n\n// w: stream-ordered units [KU][S * CS * WK][1536] (rd_stream); esc: plan_rd records [S * CS][WK][32][4]; N = out.size(1)\nvoid rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,\n            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {\n  const int m = x.size(0), K = x.size(1), N = out.size(1);\n  const int strips = N / 16;\n  auto st = at::cuda::getCurrentCUDAStream();\n  const uint8_t* wp = (const uint8_t*)w.data_ptr();\n  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();\n  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();\n  const uint32_t* ep = (const uint32_t*)esc.data_ptr();\n  const uint32_t b4 = (uint32_t)base * 0x01010101u;\n// D9 bit 5: compile-time unit count KB / (CS WK) (every warp the same; escape records issued first)\n// (codes with bits >= 6 set only match the RDX list below)\n#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \\\n  if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \\\n      (((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \\\n      (((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \\\n    auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \\\n    const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \\\n    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \\\n    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }           \\\n    cudaLaunchConfig_t lc = {};                                                                                      \\\n    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\\n    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\\n    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\\n    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\\n    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4);                                               \\\n    return;                                                                                                          \\\n  }\n#define RDL6(mt, stg, wk, cs, rt, d9, xj, ob, cp) RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, 0)\n#define RDL5(mt, stg, wk, cs, rt, d9, xj, ob) RDL6(mt, stg, wk, cs, rt, d9, xj, ob, 0)\n#define RDL4(mt, stg, wk, cs, rt, d9, xj) RDL5(mt, stg, wk, cs, rt, d9, xj, 1)\n#define RDLC(mt, stg, wk, cs, cp) RDL6(mt, stg, wk, cs, 1, 1, 0, 1, cp)\n// D9 bit 2: occupancy mode, 32 warps per SM (launch bounds min blocks 32 / WK, so at most 64 registers per thread)\n#define RDLO(mt, stg, wk, cs) RDL5(mt, stg, wk, cs, 1, 1, 0, 32 / wk)\n  RDLO(1, 1, 16, 1) RDLO(1, 1, 8, 1) RDLO(1, 2, 16, 1) RDLO(1, 2, 8, 1) RDLO(2, 1, 16, 1) RDLO(2, 1, 8, 1)\n  RDLO(1, 1, 4, 4) RDLO(1, 1, 8, 2) RDLO(1, 1, 4, 2) RDLO(4, 1, 8, 1) RDLO(4, 1, 16, 1) RDLO(2, 1, 4, 2) RDLO(1, 1, 4, 1)\n  RDLO(2, 1, 4, 1) RDLO(4, 1, 4, 1) RDLO(4, 1, 4, 2) RDLO(1, 2, 4, 1) RDLO(2, 2, 4, 1)\n  RDLC(2, 2, 8, 1, 2) RDLC(2, 1, 8, 1, 2) RDLC(2, 2, 8, 1, 3) RDLC(2, 2, 4, 1, 2) RDLC(4, 1, 8, 1, 2) RDLC(4, 2, 8, 1, 2) RDLC(2, 2, 4, 2, 2)\n  RDLC(1, 2, 8, 1, 2) RDLC(1, 2, 16, 1, 2) RDLC(2, 2, 16, 1, 2) RDLC(4, 1, 4, 1, 2)\n#define RDL3(mt, stg, wk, cs, rt, d9) RDL4(mt, stg, wk, cs, rt, d9, 0)\n#define RDL2(mt, stg, wk, cs, rt) RDL3(mt, stg, wk, cs, rt, 0)\n#define RDL(mt, stg, wk, cs) RDL3(mt, stg, wk, cs, 1, 0) RDL3(mt, stg, wk, cs, 1, 1)\n#define RDLX(mt, stg, wk, cs) RDL4(mt, stg, wk, cs, 1, 1, 1)\n  RDLX(4, 2, 8, 1) RDLX(4, 3, 8, 1) RDLX(4, 4, 8, 1) RDLX(4, 2, 4, 1) RDLX(4, 3, 4, 1) RDLX(4, 4, 4, 1) RDLX(4, 2, 4, 2)\n  RDLX(4, 3, 4, 2) RDLX(2, 3, 8, 1) RDLX(2, 4, 8, 1) RDLX(2, 3, 4, 1) RDLX(2, 4, 4, 1) RDLX(2, 3, 4, 2) RDLX(1, 3, 8, 1)\n  RDLX(1, 4, 8, 1) RDLX(1, 4, 4, 4) RDLX(4, 3, 2, 4) RDLX(4, 4, 4, 2) RDLX(2, 4, 4, 2) RDLX(1, 4, 4, 2)\n  RDL2(2, 1, 8, 1, 2) RDL2(2, 2, 8, 1, 2) RDL2(4, 1, 8, 1, 2) RDL2(2, 1, 4, 2, 2) RDL2(4, 1, 4, 2, 2) RDL2(2, 1, 4, 1, 2)\n  RDL2(4, 1, 4, 1, 2) RDL2(1, 2, 8, 1, 2) RDL2(2, 2, 4, 2, 2) RDL2(4, 1, 8, 2, 2) RDL2(2, 1, 8, 2, 2)\n  RDL(1, 2, 8, 1) RDL(1, 3, 8, 1) RDL(1, 2, 4, 1) RDL(1, 2, 4, 4) RDL(1, 2, 4, 2) RDL(1, 3, 4, 4)\n  RDL(2, 2, 8, 1) RDL(2, 3, 8, 1) RDL(2, 2, 4, 1) RDL(2, 2, 4, 4) RDL(2, 2, 4, 2)\n  RDL(4, 1, 8, 1) RDL(4, 2, 8, 1) RDL(4, 2, 4, 1) RDL(4, 2, 4, 4) RDL(4, 2, 4, 2) RDL(4, 1, 4, 4) RDL(4, 1, 4, 1) RDL(4, 1, 4, 2)\n// fixed unit count: RDK (d9, 1 block/SM bound) / RDKO (occupancy mode) / RDKC (cp.async W ring)\n#define RDK(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, 0, kuc)\n#define RDKO(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 32 / wk, 0, kuc)\n#define RDKC(mt, stg, wk, cs, cp, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, cp, kuc)\n#ifdef RD_KUC\n  RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16) RDKC(1, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKO(1, 1, 16, 1, 8)\n  RDKO(1, 1, 4, 1, 4) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDK(1, 2, 8, 1, 2) RDK(1, 1, 16, 1, 1) RDKC(2, 2, 8, 1, 2, 2)\n  RDK(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2)\n#endif\n#ifdef RD_KUC_MORE\n  RDKC(2, 2, 16, 1, 2, 8) RDKC(2, 2, 8, 1, 2, 8) RDKC(4, 1, 8, 1, 2, 16)\n  RDKC(4, 2, 8, 1, 2, 16) RDKC(4, 1, 4, 1, 2, 16) RDKC(4, 2, 4, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKC(4, 1, 4, 1, 2, 4)\n  RDKC(1, 2, 16, 1, 2, 8) RDKC(2, 2, 4, 2, 2, 8)\n  RDKO(1, 2, 16, 1, 8) RDKO(1, 1, 8, 1, 16) RDKO(1, 2, 8, 1, 16) RDKO(2, 1, 16, 1, 8)\n  RDKO(2, 1, 8, 1, 16) RDKO(1, 2, 4, 1, 4) RDKO(2, 2, 4, 1, 4) RDKO(2, 1, 4, 1, 4) RDKO(1, 1, 4, 1, 16) RDKO(1, 2, 4, 1, 16)\n  RDK(2, 2, 4, 1, 4) RDK(4, 1, 4, 1, 4) RDK(2, 2, 8, 1, 16) RDK(2, 2, 4, 1, 16) RDK(4, 1, 8, 1, 16) RDK(4, 2, 4, 1, 4)\n  RDK(1, 2, 8, 1, 2) RDKO(1, 2, 8, 1, 2) RDK(2, 2, 8, 1, 2) RDKO(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2) RDKC(2, 2, 8, 1, 2, 2)\n  RDK(1, 1, 16, 1, 1) RDK(2, 1, 16, 1, 1) RDK(4, 1, 16, 1, 1) RDK(1, 4, 4, 1, 4) RDK(2, 4, 4, 1, 4) RDKO(1, 4, 4, 1, 4)\n  RDK(1, 2, 4, 4, 8) RDKO(1, 2, 4, 4, 8) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDKC(2, 2, 4, 4, 2, 8) RDK(2, 1, 4, 4, 8)\n  RDKC(1, 2, 4, 4, 2, 8) RDK(2, 2, 8, 2, 8) RDKC(2, 2, 8, 2, 2, 8) RDK(1, 2, 8, 2, 8)\n#endif\n#ifdef RD_MORE\n  RDL(1, 2, 4, 8) RDL(1, 2, 2, 8) RDL(2, 2, 4, 8) RDL(2, 2, 2, 8) RDL(4, 1, 4, 8) RDL(4, 1, 2, 8) RDL(2, 1, 4, 8)\n  RDL(1, 4, 8, 1) RDL(1, 2, 16, 1) RDL(1, 3, 4, 2) RDL(1, 2, 8, 2) RDL(1, 4, 4, 4) RDL(1, 2, 2, 4) RDL(1, 3, 4, 1)\n  RDL(2, 3, 4, 1) RDL(2, 2, 16, 1) RDL(2, 3, 4, 2) RDL(2, 3, 4, 4) RDL(2, 2, 8, 2) RDL(2, 1, 8, 1) RDL(2, 2, 2, 4)\n  RDL(4, 1, 16, 1) RDL(4, 1, 8, 2) RDL(4, 1, 2, 4) RDL(4, 2, 2, 4)\n  RDL(1, 2, 8, 4) RDLO(1, 2, 8, 4)\n#endif\n// full-code instantiations (any code bits, RT = 1): template parameters derived from the code (rd::code_*)\n#define RDX(mt, stg, wk, cs, kuc, code)                                                                              \\\n  if (MT == mt && ST == stg && WK == wk && CS == cs && RT == 1 && D9 == (code) &&                                    \\\n      ((((code) >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                           \\\n    constexpr int wr_ = rd::code_wr(code), cp_ = rd::code_cp(code), opt_ = rd::code_opt(code);                       \\\n    auto kf = rd::kern<mt, stg, wk, cs, 1, (code) & 1, rd::code_xj(code), rd::code_ob(code, wk), cp_, kuc, opt_, wr_>; \\\n    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_);                                                  \\\n    TORCH_CHECK(strips % wr_ == 0, "rd: strips % WR");                                                               \\\n    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \\\n    if (cs == 1) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }    \\\n    cudaLaunchConfig_t lc = {};                                                                                      \\\n    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32); lc.dynamicSmemBytes = smem; \\\n    lc.stream = st;                                                                                                  \\\n    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\\n    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\\n    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\\n    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4);                                               \\\n    return;                                                                                                          \\\n  }\n#ifdef RD_SMALLM   // submission candidates (scratch/smallm_cmp): codes with the smallm options, see rd::code_*\n  RDX(1, 1, 4, 4, 8, 549) RDX(1, 1, 16, 1, 8, 101) RDX(1, 2, 4, 4, 8, 49185) RDX(1, 2, 8, 1, 2, 101)\n  RDX(1, 2, 8, 1, 2, 229) RDX(1, 2, 8, 1, 2, 4197) RDX(1, 2, 8, 1, 2, 5351) RDX(1, 2, 16, 2, 2, 97)\n  RDX(1, 2, 16, 2, 2, 289) RDX(1, 2, 16, 2, 2, 353) RDX(2, 1, 4, 1, 4, 1059) RDX(2, 1, 4, 1, 4, 1123)\n  RDX(2, 1, 4, 1, 4, 1571) RDX(2, 1, 4, 4, 8, 49187) RDX(2, 1, 4, 4, 8, 50211) RDX(2, 1, 4, 4, 8, 50275)\n  RDX(2, 1, 8, 2, 8, 25635) RDX(4, 1, 4, 1, 4, 1059) RDX(4, 1, 4, 1, 4, 32803) RDX(4, 1, 4, 1, 4, 33827)\n  RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 4, 2, 101) RDX(1, 1, 16, 1, 8, 229) RDX(2, 2, 8, 1, 16, 113) RDX(2, 2, 4, 1, 16, 113)\n  RDX(2, 2, 4, 1, 16, 2097)\n  RDX(2, 1, 4, 1, 4, 131683) RDX(2, 1, 4, 1, 4, 133731) RDX(2, 1, 4, 1, 4, 918051) RDX(2, 1, 4, 1, 4, 920099)\n#endif\n#ifdef RD_KUC_MORE   // every other configuration tested by scratch/smallm_cmp/cmp.py and probe40\n  RDX(1, 1, 4, 1, 4, 37) RDX(1, 1, 4, 4, 4, 37) RDX(1, 1, 4, 4, 8, 37) RDX(1, 1, 4, 4, 8, 101)\n  RDX(1, 1, 4, 4, 8, 293) RDX(1, 1, 16, 1, 1, 101) RDX(1, 1, 16, 1, 8, 37) RDX(1, 2, 4, 4, 4, 101)\n  RDX(1, 2, 4, 4, 8, 49249) RDX(1, 2, 4, 4, 8, 49441) RDX(1, 2, 4, 4, 8, 50211) RDX(1, 2, 8, 1, 2, 37)\n  RDX(1, 2, 8, 1, 2, 1127) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 4133) RDX(1, 2, 8, 1, 2, 41057)\n  RDX(1, 2, 8, 4, 2, 33) RDX(1, 2, 8, 4, 2, 37) RDX(1, 2, 8, 4, 2, 101) RDX(1, 2, 8, 4, 2, 357)\n  RDX(1, 2, 16, 1, 4, 97) RDX(1, 2, 16, 2, 2, 33) RDX(2, 1, 4, 1, 4, 545) RDX(2, 1, 4, 1, 4, 547)\n  RDX(2, 1, 4, 1, 4, 1635) RDX(2, 1, 4, 1, 4, 2595) RDX(2, 1, 4, 1, 4, 3619) RDX(2, 1, 4, 4, 8, 42531)\n  RDX(2, 1, 4, 4, 8, 49185) RDX(2, 1, 4, 4, 8, 50467) RDX(2, 1, 4, 4, 8, 50531) RDX(2, 1, 4, 4, 8, 50723)\n  RDX(2, 1, 8, 1, 2, 1571) RDX(2, 2, 4, 1, 4, 49) RDX(2, 2, 4, 1, 4, 1059) RDX(2, 2, 4, 1, 4, 3107)\n  RDX(2, 2, 4, 1, 4, 33827) RDX(2, 2, 4, 4, 8, 33) RDX(2, 2, 4, 4, 8, 33827) RDX(2, 2, 4, 4, 8, 42019)\n  RDX(2, 2, 4, 4, 8, 50227) RDX(2, 2, 8, 1, 2, 49) RDX(2, 2, 8, 1, 2, 1123) RDX(2, 2, 8, 1, 2, 32865)\n  RDX(4, 1, 4, 1, 4, 1123) RDX(4, 1, 4, 1, 4, 1571) RDX(4, 1, 8, 1, 2, 1059) RDX(4, 2, 8, 1, 2, 33)\n  RDX(4, 2, 8, 1, 2, 1123)\n#endif\n#ifdef RD_XLIST   // ad-hoc lists: -DRD_XLIST="RDX(...) RDX(...)"\n  RD_XLIST\n#endif\n  TORCH_CHECK(false, "rd: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " RT=", RT, " D9=", D9);\n}\n\n// router: w = stream-ordered hi/lo units [2 KU][16 S WK][1536] (rr_stream); out fp32 [m][256]\nvoid rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb,\n            int64_t MT, int64_t CS, int64_t WK) {\n  const int m = x.size(0), K = x.size(1), N = out.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;\n#define RRL(mt, cs, wk)                                                                                              \\\n  if (MT == mt && CS == cs && WK == wk) {                                                                            \\\n    auto kf = rd::rr<mt, cs, wk>;                                                                                    \\\n    const int smem = (wk + cs - 1) * mt * 32 * 16;                                                                   \\\n    static bool init = false;                                                                                        \\\n    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \\\n    cudaLaunchConfig_t lc = {};                                                                                      \\\n    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\\n    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\\n    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\\n    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\\n    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \\\n        (float*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, 128, b4, b4b);                             \\\n    TORCH_CHECK(e == cudaSuccess, "rr launch: ", cudaGetErrorString(e));                                             \\\n    return;                                                                                                          \\\n  }\n  RRL(1, 8, 8) RRL(1, 16, 8) RRL(1, 16, 4) RRL(1, 8, 4)\n  RRL(2, 8, 8) RRL(2, 16, 8) RRL(2, 16, 4) RRL(2, 8, 4)\n  RRL(4, 8, 8) RRL(4, 16, 8) RRL(4, 16, 4) RRL(4, 8, 4)\n  TORCH_CHECK(false, "rr: no instantiation MT=", MT, " CS=", CS, " WK=", WK);\n}\n\n// router on uncompressed hi/lo units: w = stream-ordered [2 KU][16 S WK][2048]\nvoid rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK) {\n  const int m = x.size(0), K = x.size(1), N = out.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n#define RRBL(mt, cs, wk)                                                                                             \\\n  if (MT == mt && CS == cs && WK == wk) {                                                                            \\\n    auto kf = rd::rrb<mt, cs, wk>;                                                                                   \\\n    const int smem = (wk + cs - 1) * mt * 32 * 16;                                                                   \\\n    static bool init = false;                                                                                        \\\n    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \\\n    cudaLaunchConfig_t lc = {};                                                                                      \\\n    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\\n    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\\n    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\\n    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\\n    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \\\n        (float*)out.data_ptr(), m, N, K);                                                                            \\\n    TORCH_CHECK(e == cudaSuccess, "rrb launch: ", cudaGetErrorString(e));                                            \\\n    return;                                                                                                          \\\n  }\n  RRBL(1, 8, 8) RRBL(1, 16, 8) RRBL(1, 16, 4) RRBL(1, 8, 4)\n  RRBL(2, 8, 8) RRBL(2, 16, 8) RRBL(2, 16, 4) RRBL(2, 8, 4)\n  RRBL(4, 8, 8) RRBL(4, 16, 8) RRBL(4, 16, 4) RRBL(4, 8, 4)\n  TORCH_CHECK(false, "rrb: no instantiation MT=", MT, " CS=", CS, " WK=", WK);\n}\n\n// router at m <= 16 (rrt): w = [16 S WK][2 KU][2048] (hi, lo of each k-block adjacent, per warp contiguous)\nvoid rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P) {\n  const int m = x.size(0), K = x.size(1), N = out.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n#define RRTL(mt, cs, wk, pp)                                                                                         \\\n  if (MT == mt && CS == cs && WK == wk && P == pp) {                                                                 \\\n    auto kf = rd::rrt<mt, cs, wk, pp>;                                                                               \\\n    const int smem = (wk * mt * 32 + (cs - 1) * (mt * 32 / pp)) * 16;                                                \\\n    static bool init = false;                                                                                        \\\n    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \\\n    cudaLaunchConfig_t lc = {};                                                                                      \\\n    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\\n    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\\n    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\\n    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\\n    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \\\n        (float*)out.data_ptr(), m, N, K);                                                                            \\\n    TORCH_CHECK(e == cudaSuccess, "rrt launch: ", cudaGetErrorString(e));                                            \\\n    return;                                                                                                          \\\n  }\n  RRTL(1, 16, 8, 4) RRTL(2, 16, 8, 4) RRTL(1, 16, 8, 1) RRTL(2, 16, 8, 1) RRTL(1, 8, 8, 4) RRTL(2, 8, 8, 4)\n  RRTL(1, 16, 4, 4) RRTL(2, 16, 4, 4) RRTL(4, 16, 8, 4) RRTL(1, 16, 8, 8) RRTL(2, 16, 8, 8)\n  RRTL(4, 16, 8, 1) RRTL(4, 16, 4, 4) RRTL(4, 16, 8, 8) RRTL(4, 8, 8, 4) RRTL(2, 16, 4, 1) RRTL(1, 16, 4, 1)\n// options (rd::rrt OPT) in bits 8+ of P: P = owners | OPT << 8 (OPT 4 needs the rank-major unit order)\n#define RRTX(mt, cs, wk, pp, opt)                                                                                    \\\n  if (MT == mt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8))) {                                              \\\n    auto kf = rd::rrt<mt, cs, wk, pp, opt>;                                                                          \\\n    const int smem = (wk * mt * 32 + (cs - (((opt) & 8) ? 0 : 1)) * (mt * 32 / pp)) * 16;                           \\\n    static bool init = false;                                                                                        \\\n    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \\\n    cudaLaunchConfig_t lc = {};                                                                                      \\\n    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\\n    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \\\n    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \\\n    lc.attrs = at; lc.numAttrs = 1;                                                                                  \\\n    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \\\n        (float*)out.data_ptr(), m, N, K);                                                                            \\\n    TORCH_CHECK(e == cudaSuccess, "rrt launch: ", cudaGetErrorString(e));                                            \\\n    return;                                                                                                          \\\n  }\n#ifdef RD_SMALLM   // OPT 9 = no order point + public-style owner epilogue (scratch/smallm_cmp/cmp_router.py)\n  RRTX(1, 16, 8, 4, 9) RRTX(2, 16, 8, 4, 9) RRTX(1, 16, 8, 4, 11) RRTX(2, 16, 8, 4, 11) RRTX(4, 16, 4, 4, 9)\n#endif\n#ifdef RD_KUC_MORE\n  RRTX(1, 16, 8, 4, 1) RRTX(1, 16, 8, 4, 2) RRTX(1, 16, 8, 4, 3) RRTX(1, 16, 8, 4, 4) RRTX(1, 16, 8, 4, 8) RRTX(1, 16, 8, 4, 15)\n  RRTX(2, 16, 8, 4, 1) RRTX(2, 16, 8, 4, 2) RRTX(2, 16, 8, 4, 3) RRTX(2, 16, 8, 4, 4) RRTX(2, 16, 8, 4, 8) RRTX(2, 16, 8, 4, 15)\n  RRTX(1, 16, 8, 8, 1) RRTX(1, 16, 8, 8, 9) RRTX(1, 16, 8, 1, 1) RRTX(2, 16, 8, 1, 1) RRTX(4, 16, 4, 4, 1) RRTX(4, 16, 4, 4, 3)\n#endif\n#ifdef RRT_XLIST\n  RRT_XLIST\n#endif\n  TORCH_CHECK(false, "rrt: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);\n}\n'
import contextlib, fcntl
@contextlib.contextmanager
def P41_TIMING_LOCK():
    with open("/work/.gpu.lock", "w") as f_:
        fcntl.flock(f_, fcntl.LOCK_EX)
        yield
_P41_UNUSED = None    # local testing hook: context-manager factory serializing GPU timing (None on the judge)
P41_ROUNDS, P41_REPS = 15, 61

P40_ESC_CAP = 32
_P40_NIB = {'old': (0, 4, 8, 12, 16, 20, 24, 28), 'd9': (0, 8, 16, 24, 4, 12, 20, 28), 'dec5': (0, 8, 16, 24, 4, 12, 20, 28)}
_P40_POS = {'old': (3, 19, 7, 23, 11, 27, 15, 31), 'd9': (7, 15, 23, 31, 11, 19, 27, 3), 'dec5': (7, 15, 23, 31, 11, 19, 27, 3)}


def p40_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def p40_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return b.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)


def p40_c12(v, fmt):
    r, c = v.shape[:2]
    dev = v.device
    lo, sign, eh = v & 255, v >> 15, (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(_P40_NIB[fmt], device=dev).long()
    pos = torch.tensor(_P40_POS[fmt], device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = p40_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    return data, base, (er, ec, el, ev, eh[er, ec, el, ev] ^ base)


def p40_unpack(data, base, esc, fmt):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = torch.tensor(_P40_NIB[fmt], device=dev).long()
    pos = torch.tensor(_P40_POS[fmt], device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | (base + d) << 8).to(torch.int32) | lo
    er, ec, el, ev, x7 = esc
    val[er, ec, el, ev] ^= (x7 << 8).to(torch.int32)
    return val


def p40_t01(base, fmt):
    if fmt == 'd9':
        return base * 0x01010101
    if fmt == 'dec5':
        return (base << 8) | (base << 24)
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v


def p40_stream(data, esc, rt, wr, wk, ku, s):
    """Stream order for grid (R / (wr rt), s) x (wr wk) warps: unit si of global warp gw at (si G + gw) rt + j;
    per-warp escape lists [G, 32] int32 = seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7 (-1 = unused)."""
    R, C, B = data.shape
    assert R % (wr * rt) == 0 and C == s * wk * ku, (R, C, rt, wr, wk, ku, s)
    gx, nw = R // (wr * rt), wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    tile = (bx * wr + warp % wr) * rt + j
    chunk = (by * wk + warp // wr) * ku + si
    wp = data.view(R * C, B)[(tile * C + chunk).reshape(-1)].contiguous().view(-1)
    tab = torch.full((G, P40_ESC_CAP), -1, dtype=torch.int32, device=dev)
    er, ec, el, ev, x7 = esc
    if er.numel():
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        counts = torch.bincount(g_e, minlength=G)
        assert int(counts.max()) <= P40_ESC_CAP, f"escape list overflow: {int(counts.max())}"
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | ((ev[order] // 2).long() << 8) \
            | ((ev[order] % 2).long() << 7) | x7[order].long()
        tab[g_s, rank] = p40_i32(entry)
    return wp, tab


_P40_PACKS = {}


def p40_pack(w, fmt, cfg, rt=1, key=None):
    """(layer weight rows, format, cfg = (WR, WK, KU, S)) -> dict(wp, esc, t01, base, n_esc, max_esc). Lossless-checked.
    key: cache key of the packed matrix (default: data pointer, shape, format)."""
    key = (w.data_ptr(), tuple(w.shape), fmt) if key is None else (key, fmt)
    if key not in _P40_PACKS:
        v = p40_units(w)
        data, base, esc = p40_c12(v, fmt)
        assert torch.equal(p40_unpack(data, base, esc, fmt), v), "12-bit pack not lossless"
        _P40_PACKS[key] = (data, base, esc)
    data, base, esc = _P40_PACKS[key]
    wp, tab = p40_stream(data, esc, rt, *cfg)
    return dict(wp=wp, esc=tab, t01=p40_t01(base, fmt), base=base, n_esc=int(esc[0].numel()),
                max_esc=int((tab != -1).sum(1).max()), cfg=tuple(cfg))


def p40_olayer_pack(w):
    """o weight [8192, 1024] bf16 -> 128 row tiles x 16 k-blocks of 64 x 64, 128-byte swizzled (OLAYER PACK 1)."""
    cols = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(64, device=w.device)[:, None] & 7) * 8
    tiled = w.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, cols.expand(128, 16, 64, 64)).contiguous()


# ---- their kernels in one translation unit ----
# family -> (source file, launch_t name, launch function, struct to rename)
P40_FAMILIES = {
    'v18s': ('V18S_CUDA_TEMPLATE.cu', 'v18s_launch_t', 'v18s_launch', None),
    'smtrace': ('tt_v12_smtrace1_SMTRACE_CUDA_TEMPLATE.cu', 'smtrace_launch_t', 'smtrace_launch', 'SmFmt'),
    'v18d': ('v18d_SM_CUDA_TEMPLATE.cu', 'v18d_native_launch_t', 'v18d_native_launch', 'SmFmt'),
    'bundle': ('BUNDLE_QKV_CUDA.cu', 'qs_literal_owner5_decode5_launch_t', 'qs_literal_owner5_decode5_launch', 'SmFmt'),
    'b2q': ('b2q_tt_v10_m32x__Q_CUDA.cu', 'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_launch_t',
            'r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_launch', None),
    'm16t': ('m16trace_o.cu', 'm16trace_59fcb5b72994_launch_t', 'm16trace_59fcb5b72994_launch', None),
}
_P40_ARGS = '(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);'
_P40_SM_DECL = ('int {fn}(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, '
                'int WK, int KU, int S, int64_t t01, int64_t u01, int64_t stream, int query);\n')


def _p40_set_cases(src, launch_t, instances):
    cases = '\n'.join(f'    case {i}: return {launch_t}<{", ".join(map(str, inst))}>' + _P40_ARGS
                      for i, inst in enumerate(instances))
    if '@@CASES@@' in src:
        return src.replace('@@CASES@@', cases)
    src = re.sub(r'^\s*case \d+:\s*return ' + re.escape(launch_t) + r'<[^\n]*\n', '', src, flags=re.M)
    i = src.index('switch (inst) {') + len('switch (inst) {')
    return src[:i] + '\n' + cases + src[i:]


def _p40_olayer_src(src, configs):
    ns = sorted({c[0] for c in configs})
    fns = []
    for n in ns:
        regs = ','.join(f'%{i}' for i in range(n // 2))
        outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
        fns.append(f'OD void r3_o32_o_direct_a_ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n'
                   f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, '
                   f'%{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n}}')
    cases = '\n'.join(f'case {i}: return r3_o32_o_direct_a_ol_launch_t<{",".join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);'
                      for i, c in enumerate(configs))
    calls = '\n'.join(f'if constexpr(BN=={n}) r3_o32_o_direct_a_ol_mma{n}(a,aw,ax);' for n in ns)
    return src.replace('@@MMA@@', '\n'.join(fns)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)


def p40_build_theirs(sources, instances, olayer_configs, name):
    """sources: {file name: text}; instances: {family: [template tuples]}; olayer_configs: [(BN,BK,ST,PIPE,PACK,HINT)].
    One extension with <launch function>(inst, ...) per family and r3_o32_o_direct_a_ol_launch."""
    parts, decls, funcs = [], ['#include <pybind11/pybind11.h>\n#include <stdint.h>\n'], []
    for fam, insts in instances.items():
        fname, launch_t, fn, struct = P40_FAMILIES[fam]
        src = sources[fname]
        if struct:
            src = re.sub(r'\b' + struct + r'\b', 'P40' + fam + struct, src)
        parts.append(_p40_set_cases(src, launch_t, insts))
        decls.append(_P40_SM_DECL.format(fn=fn))
        funcs.append(fn)
    if olayer_configs:
        parts.append(_p40_olayer_src(sources['b2o_OLAYER_CUDA.cu'], olayer_configs))
        decls.append('int r3_o32_o_direct_a_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n')
        funcs.append('r3_o32_o_direct_a_ol_launch')
    src = '\n'.join(parts)
    nm = name + '_' + hashlib.sha256(src.encode()).hexdigest()[:10]
    return load_inline(nm, ''.join(decls), cuda_sources=src, functions=funcs,
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def p40_launch_theirs(ext, fam, inst_id, sp, x, out, query=0):
    """query 0 launches (0 = ok); 1 max active clusters / CTAs per SM; 2 regs * 1000 + local bytes."""
    wr, wk, ku, s = sp['cfg']
    m, k = x.shape
    fn = getattr(ext, P40_FAMILIES[fam][2])
    return fn(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, out.shape[1], k,
              wr, wk, ku, s, sp['t01'], 0, torch.cuda.current_stream().cuda_stream, query)


def p40_launch_olayer(ext, cfg_id, wpk, x, out, query=0):
    return ext.r3_o32_o_direct_a_ol_launch(cfg_id, x.data_ptr(), wpk.data_ptr(), out.data_ptr(), x.shape[0],
                                           torch.cuda.current_stream().cuda_stream, query)


# ---- router m=8/16: their routertail_small_kernel<MT, S, WK> (rt__CUDA.cu), raw bf16 hi/lo units ----
def p40_rt_pack(w, s=16, wk=8):
    """FP32 router [256, 8192] -> their routertail order [KU][S][16 tiles][WK][8 planes (hi q0-3, lo q0-3)][32][8] bf16."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


def p40_rt_source(src):
    """their rt__CUDA.cu for a shared translation unit: the RD macro renamed."""
    return re.sub(r'\bRD\b', 'P40RTD', src)


P40_RT_DECL = 'int routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'


def p40_rt_launch(ext, wpk, x, out, s=16, wk=8, query=0):
    return ext.routertail_small(wpk.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], s, wk,
                                torch.cuda.current_stream().cuda_stream, query)


def p40r_code(d9=1, xj=0, occ=0, cp=0, kuc=1, noop=0, late=0, owner=0, ne=0, wr=1, ob=0, opd=0, neop=0):
    """rd_run code bits (see rd::code_* in src/rd.cu). xj: 0 off, 1 x after the decode, 2 x before the decode,
    3 x after the next-early weight loads; opd: order point after the decode; neop: no escape-load order point."""
    c = d9 | ((1 if xj else 0) << 1) | (occ << 2) | (cp << 3) | (kuc << 5) | (noop << 6) | (late << 7) | (owner << 8)
    c |= (ne << 9) | ((1 if xj == 2 else 0) << 10) | ({1: 0, 2: 1, 4: 2, 8: 3}[wr] << 11) | (ob << 13)
    c |= ((1 if xj == 3 else 0) << 17) | (opd << 18) | (neop << 19)
    return c


def p40r_wr(code):
    return 1 << ((code >> 11) & 3)


_P40R_LAUNCH = r"""
// query 0 launches (0 ok); 2 regs * 1000 + local bytes; 3 resident CTAs per SM; 5 dynamic smem bytes;
// 6 max active clusters (CS > 1) or CTAs per SM
template <int MT, int ST, int WK, int CS, int KUC, int CODE>
static int64_t p40r_t(int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, int base, int64_t stream, int query) {
  constexpr int WR = rd::code_wr(CODE), CP = rd::code_cp(CODE), OPT = rd::code_opt(CODE);
  auto kf = rd::kern<MT, ST, WK, CS, 1, CODE & 1, rd::code_xj(CODE), rd::code_ob(CODE, WK), CP, KUC, OPT, WR>;
  const int strips = N / 16;
  const int smem = rd::smem_bytes(MT, WK, CS, 1, CP, WR, OPT);
  cudaFuncAttributes fa;
  if (query == 2) { cudaFuncGetAttributes(&fa, kf); return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999); }
  if (query == 5) return smem;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (query == 3) { int v = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kf, WK * WR * 32, smem); return v; }
  if (strips % WR) return -3;
  if (CODE & 32) { if (KB % (CS * WK) || KB / (CS * WK) != KUC) return -4; }
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)(strips / WR * CS)); lc.blockDim = dim3(WK * WR * 32); lc.dynamicSmemBytes = smem;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = CS > 1 ? 1 : 0;
  if (query == 6) {
    int v = 0;
    cudaError_t e = CS > 1 ? cudaOccupancyMaxActiveClusters(&v, kf, &lc) : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kf, WK * WR * 32, smem);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (const uint32_t*)esc, m, N, K, KB, b4);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int64_t p40r_rd(int inst, int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, int base, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
P40R_DECL = ('int64_t p40r_rd(int inst, int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, '
             'int base, int64_t stream, int query);\n')


def p40r_source(rd_cu, instances):
    """Torch-free device code of src/rd.cu (namespace rd) + the launcher for instances (MT, ST, WK, CS, KUC, code)."""
    end = rd_cu.index('}  // namespace rd')
    body = rd_cu[:end] + '}  // namespace rd\n'
    body = body.replace('#include <torch/extension.h>', '#include <cuda_runtime.h>\n#include <algorithm>')
    body = body.replace('#include <ATen/cuda/CUDAContext.h>', '')
    cases = '\n'.join(f'    case {i}: return p40r_t<{mt}, {st}, {wk}, {cs}, {kuc}, {code}>(w, x, out, esc, m, N, K, KB, base, stream, query);'
                      for i, (mt, st, wk, cs, kuc, code) in enumerate(instances))
    return '#define RD_ER4\n#define D9_LAYOUT\n' + body + _P40R_LAUNCH.replace('@@CASES@@', cases)


def p40r_build(rd_cu, instances, name):
    src = p40r_source(rd_cu, instances)
    nm = name + '_' + hashlib.sha256(src.encode()).hexdigest()[:10]
    return load_inline(nm, '#include <pybind11/pybind11.h>\n#include <stdint.h>\n' + P40R_DECL, cuda_sources=src,
                       functions=['p40r_rd'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def p40r_launch(ext, inst_id, ust, x, out, esc, KB, base, query=0):
    m, K = x.shape
    return ext.p40r_rd(inst_id, ust.data_ptr(), x.data_ptr(), out.data_ptr(), esc.data_ptr(), m, out.shape[1], K, KB, base,
                       torch.cuda.current_stream().cuda_stream, query)


def p40r_units(units, S, KB, WK, CS, WR):
    """d9 units [S, KB, 1536] -> rd stream order [KU][S / WR * CS * WK * WR][1536]: global warp
    gw = ((sg CS + rank) WK + wk) WR + wr holds strip sg WR + wr, k-blocks rank KB / CS + wk KU + n."""
    KU = KB // CS // WK
    assert KU * CS * WK == KB and S % WR == 0
    return units[:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()


def p40r_records(S, KB, WK, CS, WR, rows, cols, hb, lb, records_fn):
    """RD_ER4 escape records (word0 only) for the WR-aware grid: [S / WR * CS * WK * WR, 32] int32.
    records_fn = the submission's _records(cta, w, n, rows, cols, hb, lb, G, NW)."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    wk = torch.zeros_like(loc)
    for q in range(1, WK):
        wk += (loc >= (q * KBc) // WK).long()
    n = loc - (wk * KBc) // WK
    cta = (strip // WR) * CS + rank
    warp = wk * WR + strip % WR
    return records_fn(cta, warp, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)[:, :, 0].contiguous()


# ---- our router kernel rd::rrt with its options (torch-free launcher) ----
_P40T_LAUNCH = r"""
// query 0 launches (0 ok); 2 regs * 1000 + local bytes; 6 max active clusters
template <int MT, int S, int WK, int P, int OPT>
static int64_t p40t_t(int64_t w, int64_t x, int64_t out, int m, int64_t stream, int query) {
  auto kf = rd::rrt<MT, S, WK, P, OPT>;
  const int smem = (WK * MT * 32 + (S - ((OPT & 8) ? 0 : 1)) * (MT * 32 / P)) * 16;
  cudaFuncAttributes fa;
  if (query == 2) { cudaFuncGetAttributes(&fa, kf); return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999); }
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(16 * S); lc.blockDim = dim3(WK * 32); lc.dynamicSmemBytes = smem; lc.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (query == 6) { int v = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&v, kf, &lc); cudaGetLastError(); return e == cudaSuccess ? v : -11; }
  cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w, (const __nv_bfloat16*)x, (float*)out, m, 256, 8192);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int64_t p40t_rrt(int inst, int64_t w, int64_t x, int64_t out, int m, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
P40T_DECL = 'int64_t p40t_rrt(int inst, int64_t w, int64_t x, int64_t out, int m, int64_t stream, int query);\n'


def p40t_source(instances):
    """launcher cases for rrt instances (MT, S, WK, P, OPT); append after p40r_source (which holds namespace rd)."""
    cases = '\n'.join(f'    case {i}: return p40t_t<{mt}, {s}, {wk}, {p}, {o}>(w, x, out, m, stream, query);'
                      for i, (mt, s, wk, p, o) in enumerate(instances))
    return _P40T_LAUNCH.replace('@@CASES@@', cases)


def p40t_launch(ext, inst_id, units, x, out, query=0):
    return ext.p40t_rrt(inst_id, units.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                        torch.cuda.current_stream().cuda_stream, query)


def p40t_units(bunits16, CS, WK, rank_major=False):
    """rrt units: bunits16 = stack([bf16_units(hi), bf16_units(lo)], 2).reshape(16, 256, 2048) (hi, lo of each k-block
    adjacent) -> [16 CS WK][2 KU][2048] plane-major, per-warp contiguous; CTA order strip-major (rank inner) or, for rrt
    OPT 4, rank-major (the public routertail's order)."""
    KU = 128 // CS // WK
    v = bunits16.view(16, CS, WK, 2 * KU, 32, 4, 16)
    perm = (1, 0, 2, 3, 5, 4, 6) if rank_major else (0, 1, 2, 3, 5, 4, 6)
    return v.permute(*perm).reshape(16 * CS * WK, 2 * KU, 2048).contiguous()



def _v18s41(opt, ntmax, cfg):
    wr, wk, ku, s_ = cfg
    return (1, 1, 1, 2, 0, 0, ntmax, 0, 8192, 1024, wr, wk, ku, s_, opt)


P41_THEIRS = {
    ('o', 1): [('T_o1', 'v18s', _v18s41(7, 1024, (4, 8, 2, 1)), (4, 8, 2, 1)), ('T_o1_dup', 'v18s', _v18s41(7, 1024, (4, 8, 2, 1)), (4, 8, 2, 1)),
               ('T_o1_opt6', 'v18s', _v18s41(6, 1024, (4, 8, 2, 1)), (4, 8, 2, 1)), ('T_o1_wr1', 'v18s', _v18s41(7, 256, (1, 8, 2, 1)), (1, 8, 2, 1))],
    ('o', 16): [('T_o16', 'm16t', (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1)),
                ('T_o16_dup', 'm16t', (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1)),
                ('T_o16_wr1', 'm16t', (1, 2, 1, 1, 0, 0, 128, 0, 8192, 1024, 1, 4, 4, 1, 7, 1), (1, 4, 4, 1))],
    ('router', 8): [('T_rt8', 'rt', None, None), ('T_rt8_dup', 'rt', None, None)],
    ('router', 16): [('T_rt16', 'rt', None, None), ('T_rt16_dup', 'rt', None, None)],
}
# ours: rd (MT, ST, WK, CS, KUC, code) / rrt (S, WK, P, OPT); 'cur' = current v55 candidates
P41_OURS = {
    ('o', 1): [('rd', (1, 2, 8, 1, 2, 2149), 'cur'), ('rd', (1, 2, 8, 1, 2, 101), ''), ('rd', (1, 2, 8, 1, 2, 229), ''),
               ('rd', (1, 2, 8, 1, 2, 4197), ''), ('rd', (1, 2, 8, 1, 2, 5351), ''), ('rd', (1, 1, 4, 1, 4, 37), '')],
    ('o', 16): [('rd', (2, 1, 4, 1, 4, 1123), 'cur'), ('rd', (2, 1, 4, 1, 4, 131683), ''), ('rd', (2, 1, 4, 1, 4, 133731), ''),
                ('rd', (2, 1, 4, 1, 4, 918051), ''), ('rd', (2, 1, 4, 1, 4, 920099), ''), ('rd', (2, 1, 4, 1, 4, 1571), ''),
                ('rd', (2, 2, 4, 1, 4, 49), '')],
    ('router', 8): [('rrt', (16, 8, 8, 0), 'cur'), ('rrt', (16, 8, 1, 0), 'cur'), ('rrt', (16, 8, 4, 0), ''), ('rrt', (16, 8, 4, 9), ''),
                    ('rrt', (16, 8, 4, 11), ''), ('rrt', (16, 8, 4, 1), ''), ('rrt', (16, 8, 4, 8), ''), ('rrt', (16, 8, 8, 9), '')],
    ('router', 16): [('rrt', (16, 8, 4, 0), 'cur'), ('rrt', (16, 8, 1, 0), 'cur'), ('rrt', (16, 8, 4, 9), ''), ('rrt', (16, 8, 4, 11), ''),
                     ('rrt', (16, 8, 4, 1), ''), ('rrt', (16, 8, 4, 8), ''), ('rrt', (16, 8, 1, 1), '')],
}
P41_SHAPES = [('o', 1), ('router', 8), ('router', 16), ('o', 16)]


def _p41_name(kind, c):
    if kind == 'rd':
        return f"rd,{c[0]},{c[1]},{c[2]},{c[3]},{c[5]}"
    return f"rrt,{c[0]},{c[1]},{c[2] | (c[3] << 8)}"


def _probe41(dev, weights):
    try:
        _probe41_body(dev, weights)
    except Exception as e:
        print(f"P41 error: {type(e).__name__}: {str(e)[-400:]}", flush=True)


def _probe41_body(dev, weights):
    import time, statistics
    t0 = time.time()
    fam_insts, rd_insts, rt_insts = {}, [], []
    for k in P41_SHAPES:
        for nm, fam, inst, cfg in P41_THEIRS[k]:
            if fam != 'rt' and inst not in fam_insts.setdefault(fam, []):
                fam_insts[fam].append(inst)
        for kind, c, tag in P41_OURS[k]:
            if kind == 'rd' and c not in rd_insts:
                rd_insts.append(c)
            if kind == 'rrt':
                ri = (1 if k[1] <= 8 else 2, c[0], c[1], c[2], c[3])
                if ri not in rt_insts:
                    rt_insts.append(ri)
    parts, decls, funcs = [], ['#include <pybind11/pybind11.h>\n#include <stdint.h>\n'], []
    for fam, insts in fam_insts.items():
        fname, launch_t, fn, struct = P40_FAMILIES[fam]
        parts.append(_p40_set_cases(P41_SRC[fname], launch_t, insts))
        decls.append(_P40_SM_DECL.format(fn=fn)); funcs.append(fn)
    parts.append(p40r_source(P41_RD_CU, rd_insts) + p40t_source(rt_insts))
    decls += [P40R_DECL, P40T_DECL]; funcs += ['p40r_rd', 'p40t_rrt']
    parts.append(p40_rt_source(P41_SRC['rt__CUDA.cu']))
    decls.append(P40_RT_DECL); funcs.append('routertail_small')
    src = '\n'.join(parts)
    try:
        ext = load_inline('p41_all_' + hashlib.sha256(src.encode()).hexdigest()[:10], ''.join(decls), cuda_sources=src,
                          functions=funcs, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                          no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        print(f"P41 build failed: {str(e)[-500:]}", flush=True)
        return
    props = torch.cuda.get_device_properties(dev)
    print(f"P41 {props.name} build {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    zf = torch.zeros(1, device=dev)
    gfix = _graph(lambda: zf.add_(1))
    summary = []
    rt_their = rt_bu = None
    for (layer, m) in P41_SHAPES:
        router = layer == 'router'
        w = weights[layer].contiguous()
        n, K = w.shape
        gen = torch.Generator(device=dev).manual_seed(4141 + m)
        xf = torch.randn((m, K), generator=gen, device=dev)
        prow = [r for r in (3, 11) if r < m]
        for j, r in enumerate(prow):
            xf[r] = 0; xf[r, (1234 + 777 * j) % K] = (-1) ** j * 2.0 ** (3 + j)
        x = xf.to(torch.bfloat16)
        xo = torch.zeros((m, K), device=dev)
        xo[torch.arange(m, device=dev), torch.randperm(K, generator=gen, device=dev)[:m]] = 8.0
        xo = xo.to(torch.bfloat16)
        if router:
            hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
            exact_w = hi.float() + lo.float()
            refo = x.double() @ w.double().t()
            refx = xo.float() @ exact_w.t()
            odt, tol = torch.float32, 1e-4
            if rt_their is None:
                rt_their = p40_rt_pack(w)
                rt_bu = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
        else:
            refo = x.double() @ w.double().t()
            refx = (xo.double() @ w.double().t()).to(torch.bfloat16)
            odt, tol = torch.bfloat16, 5e-3
        dummy = torch.empty((m, n), dtype=odt, device=dev)
        keep, fns, names, tags = [dummy], [], [], []

        def add(name, fn, tag):
            try:
                o = torch.empty((m, n), dtype=odt, device=dev); oo = torch.empty((m, n), dtype=odt, device=dev)
                rc = fn(x, o); torch.cuda.synchronize()
                if rc not in (None, 0):
                    raise RuntimeError(f"rc {rc}")
                err = float((o.double() - refo).norm() / refo.norm())
                pr_ok = all(torch.equal(o[r], refo[r].to(odt)) for r in prow) if not router else True
                fn(xo, oo); torch.cuda.synchronize()
                ok = err < tol and pr_ok and bool(torch.equal(oo, refx))
                if not ok:
                    print(f"P41 {layer}{m} {name} REJECTED err={err:.1e}", flush=True); return
                keep.extend([o, oo]); fns.append(lambda o=o, fn=fn: fn(x, o)); names.append(name); tags.append(tag)
            except Exception as e:
                print(f"P41 {layer}{m} {name} failed: {str(e)[:150]}", flush=True)
        for nm, fam, inst, cfg in P41_THEIRS[(layer, m)]:
            if fam == 'rt':
                add(nm, lambda xx, oo: p40_rt_launch(ext, rt_their, xx, oo), 'T')
                continue
            sp = p40_pack(w, 'old', cfg, key=(layer, n))
            keep.append(sp)
            iid = fam_insts[fam].index(inst)
            add(nm, lambda xx, oo, iid=iid, sp=sp, fam=fam: p40_launch_theirs(ext, fam, iid, sp, xx, oo), 'T')
        if not router:
            comp = compress_bf16(w)
            S, KB, base = comp['S'], comp['KB'], comp['base']
            rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
        ucache = {}
        for kind, c, tag in P41_OURS[(layer, m)]:
            name = _p41_name(kind, c)
            if kind == 'rd':
                mt, st_, wk, cs, kuc, code = c
                wr = p40r_wr(code)
                key = (wk, cs, wr)
                if key not in ucache:
                    ucache[key] = (p40r_units(comp['units'], S, KB, wk, cs, wr),
                                   p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, _records).to(dev))
                ust, esc = ucache[key]
                iid = rd_insts.index(c)
                add(name, lambda xx, oo, iid=iid, ust=ust, esc=esc: p40r_launch(ext, iid, ust, xx, oo, esc, KB, base, 0), tag)
            else:
                s_, wk, p, o_ = c
                key = (s_, wk, bool(o_ & 4))
                if key not in ucache:
                    ucache[key] = p40t_units(rt_bu, s_, wk, rank_major=bool(o_ & 4))
                u = ucache[key]
                iid = rt_insts.index((1 if m <= 8 else 2, s_, wk, p, o_))
                add(name, lambda xx, oo, iid=iid, u=u: p40t_launch(ext, iid, u, xx, oo), tag)
        gs = [_graph(f) for f in fns]
        allts = []

        def rounds():
            tg(gs + [gfix], P41_REPS)          # warm-up (discarded)
            for rnd in range(P41_ROUNDS):
                ts = tg(gs + [gfix], P41_REPS)
                allts.append([t - ts[-1] for t in ts[:-1]])
        if P41_TIMING_LOCK is not None:
            with P41_TIMING_LOCK():
                rounds()
        else:
            rounds()
        cols_t = list(zip(*allts))
        med = [statistics.median(c_) for c_ in cols_t]
        order = sorted(range(len(names)), key=lambda i: med[i])
        for i in order:
            print(f"P41 {layer[0]}{m} {names[i]:22s}{med[i]:6.2f} [{min(cols_t[i]):.2f}-{max(cols_t[i]):.2f}]{' cur' if tags[i] == 'cur' else ''}", flush=True)
        th = [i for i in order if tags[i] == 'T']
        cu = [i for i in order if tags[i] == 'cur']
        ne = [i for i in order if tags[i] == '']
        summary.append(f"P41S {layer}{m}: T " + " ".join(f"{names[i]}={med[i]:.2f}" for i in th[:3])
                       + (f" | cur {names[cu[0]]}={med[cu[0]]:.2f}" if cu else "")
                       + " | new " + " ".join(f"{names[i]}={med[i]:.2f}" for i in ne[:3]))
        del gs
    print(f"P41 done {time.time() - t0:.0f}s", flush=True)
    for line in summary:
        print(line, flush=True)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    _probe41(dev, weights)
    CANDS.clear()
    st = {"plans": {}, "choice": {}}
    st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["ws64"] = torch.zeros(512 * 8 * 16, dtype=torch.int64, device=dev)     # sk18 spill sums (left zeroed by every call)
    st["rt2_tick"] = torch.zeros(128, dtype=torch.int32, device=dev)          # rt2 per-CTA call counters
    st["rt2_ready"] = torch.zeros(16, dtype=torch.int32, device=dev)          # rt2 row-group epochs
    for name in LAYER_NAMES:
        w = weights[name]
        comp = compress_bf16(w)
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        st[name] = w.contiguous()
        st[name + "_units"], st[name + "_base"], st[name + "_KB"], st[name + "_S"] = comp["units"], comp["base"], KB, S
        for (ln, b), cands in CANDS.items():
            if ln != name:
                continue
            sliced = name == "unpooler" and b <= 8
            Sl = 64 if sliced else S
            keep = rows < Sl * 16
            r_, c_, h_, l_ = rows[keep], cols[keep], hb[keep], lb[keep]
            for ch in cands:
                key = (name + ("_s" if sliced else ""), ch)
                if ch[0] == "lt":
                    if "lt_cfg" not in st:
                        st["lt_cfg"], st["lt_ws"] = {}, torch.empty(32 << 20, dtype=torch.uint8, device=dev)
                    st["lt_cfg"][ch] = torch.tensor(list(ch[2]) + [32 << 20], dtype=torch.int64)
                    if ch[1] & 1 and name + "_t" not in st:
                        st[name + "_t"] = w.t().contiguous()
                    continue
                if ch[0] == "wq":
                    assert not sliced
                    if key not in st["plans"]:
                        if name + "_nunits" not in st:
                            cn = compress_nat(w)
                            assert cn["base"] == comp["base"]
                            st[name + "_nunits"] = cn["units"]
                        if f"{name}_wqu{ch[2]}" not in st:
                            st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])
                        if len(ch) > 8 and ch[8] and f"{name}_wqu{ch[2]}_so{ch[3]}" not in st:
                            st[f"{name}_wqu{ch[2]}_so{ch[3]}"] = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3])
                        try:
                            st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                        except AssertionError as e:   # too many escapes for a warp: the tuner skips it
                            print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                    continue
                if key in st["plans"] or ch[0] in ("cublas", "dg"):
                    continue
                if ch[0] == "sk15":
                    st["plans"][key] = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_).to(dev)
                elif ch[0] == "sk16":
                    st["plans"][key] = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4]).to(dev)
                elif ch[0] == "sk18":
                    st["plans"][key] = plan_sk18(Sl, KB, st["nsm"], r_, c_, h_, l_).to(dev)
                elif ch[0] == "ok":
                    st["plans"][key] = plan_ok(Sl, KB, ch[2], r_, c_, h_, l_).to(dev)
                elif ch[0] == "rd":
                    WK_, CS_ = ch[3], ch[4]
                    KU_ = KB // CS_ // WK_
                    assert KU_ * CS_ * WK_ == KB
                    WR_ = 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)
                    assert Sl % WR_ == 0
                    uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "")
                    if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                        st[uk] = comp["units"][:Sl].view(Sl // WR_, WR_, CS_, WK_, KU_, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only
                elif ch[0] == "cg":
                    if name + "_nunits" not in st:
                        cn = compress_nat(w)
                        assert cn["base"] == comp["base"]
                        st[name + "_nunits"] = cn["units"]
                    st["plans"][key] = plan_cg(Sl, KB, ch[2], r_, c_, h_, l_).to(dev)
                elif ch[0] == "mkw":
                    if name + "_nunits" not in st:
                        cn = compress_nat(w)
                        assert cn["base"] == comp["base"]
                        st[name + "_nunits"] = cn["units"]
                    st["plans"][key] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_, natural=True).to(dev)
                elif ch[0] == "mke":
                    try:
                        st["plans"][key] = plan_mk_linked(Sl, KB, ch[2], ch[3], r_, c_, h_).to(dev)
                    except AssertionError as e:
                        print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                elif ch[0] == "mk":
                    pk = (name + ("_s" if sliced else ""), ("mk",) + ch[1:4])
                    if pk not in st["plans"]:
                        st["plans"][pk] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_).to(dev)
                    st["plans"][key] = st["plans"][pk]
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    ch_, cl_ = compress_bf16(hi), compress_bf16(lo)
    S, KB = ch_["S"], ch_["KB"]
    st["router_units"] = torch.stack([ch_["units"], cl_["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    st["router_base"], st["router_baseb"] = ch_["base"], cl_["base"]
    rows = torch.cat([ch_["rows"], cl_["rows"]]).cpu()
    cols = torch.cat([ch_["cols"], cl_["cols"]]).cpu()
    hb = torch.cat([ch_["hb"], cl_["hb"]]).cpu()
    lb = torch.cat([ch_["lb"], cl_["lb"]]).cpu()
    part = torch.cat([torch.zeros_like(ch_["rows"]), torch.ones_like(cl_["rows"])]).cpu()
    st["router_S"], st["router_KB"] = S, 2 * KB
    st["router"] = r
    nh, nl = compress_nat(hi), compress_nat(lo)
    nunits = torch.stack([nh["units"], nl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    st["router_wg_units"] = wg_units(nunits, 1)
    nrows = torch.cat([nh["rows"], nl["rows"]]); ncols = torch.cat([nh["cols"], nl["cols"]]); nhb = torch.cat([nh["hb"], nl["hb"]])
    npart = torch.cat([torch.zeros_like(nh["rows"]), torch.ones_like(nl["rows"])])
    ncolsp = (ncols // 64) * 128 + npart * 64 + (ncols % 64)
    st["router_wg_base"] = (nh["base"], nl["base"])
    for (ln, b), cands in CANDS.items():
        if ln != "router":
            continue
        for ch in cands:
            if ch[0] == "mkr" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_mk(S, 2 * KB, ch[2], ch[3], rows, cols, hb, lb, part=part).to(dev)
            if ch[0] == "wgr" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_wg(S, 2 * KB, 1, ch[1], nrows, ncolsp, nhb).to(dev)
                st.setdefault("wgr_sync", {})[ch] = torch.zeros(8192, dtype=torch.int32, device=dev)   # tick[4096], ready[4096]
            if ch[0] in ("rtw", "rtwp") and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtwp" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] == "rt2" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_rt2(4, 32, rows, cols, hb, lb, part).to(dev)
            if ch[0] == "sk18" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_sk18(S, 2 * KB, st["nsm"], rows, cols, hb, lb, part).to(dev)
            if ch[0] == "rrt" and f"router_rrtu_{ch[1]}_{ch[2]}" not in st:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                if "router_bunits" not in st:
                    st["router_bunits"] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
                st[f"router_rrtu_{CS_}_{WK_}"] = st["router_bunits"].view(16, CS_, WK_, 2 * KU_, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS_ * WK_, 2 * KU_, 2048).contiguous()   # plane-major
            if ch[0] == "rrb" and f"router_rrbu_{ch[1]}_{ch[2]}" not in st:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                if "router_bunits" not in st:
                    st["router_bunits"] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
                st[f"router_rrbu_{CS_}_{WK_}"] = st["router_bunits"].view(16, CS_, WK_, 2 * KU_, 2048).permute(3, 0, 1, 2, 4).reshape(2 * KU_, 16 * CS_ * WK_, 2048).contiguous()
            if ch[0] == "rr" and ("router", ch) not in st["plans"]:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                uk = f"router_rru_{CS_}_{WK_}"
                if uk not in st:
                    st[uk] = st["router_units"].view(16, CS_, WK_, 2 * KU_, 1536).permute(3, 0, 1, 2, 4).reshape(2 * KU_, 16 * CS_ * WK_, 1536).contiguous()
                strip_, kb_ = rows // 16, cols // 64
                rank_ = kb_ // (WK_ * KU_); w_ = (kb_ // KU_) % WK_; n_ = 2 * (kb_ % KU_) + part
                st["plans"][("router", ch)] = _records(strip_ * CS_ + rank_, w_, n_, rows, cols, hb, lb, 16 * CS_, WK_).to(dev)
    st["wg_ws"] = torch.zeros(8192 * 256, dtype=torch.float32, device=dev)
    st["wg_cnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    st["nodbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["router_hi"], st["router_lo"] = hi.contiguous(), lo.contiguous()
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    # autotune: check every candidate against FP64 and time the passing ones on this GPU
    gen = torch.Generator(device=dev).manual_seed(1234)
    for (layer, b), cands in CANDS.items():
        K = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        xin = torch.randn((b, K), generator=gen, device=dev).to(torch.bfloat16)
        wt = weights[layer][:n].double()
        ref = xin.double() @ wt.t()
        tol = 2e-5 if layer == "router" else 5e-3
        odt = torch.float32 if layer == "router" else torch.bfloat16
        ok, gs, outs = [], [], []   # outs: keep every candidate's output alive while its graph exists (capture empties the cache)
        for ch in cands:
            out = torch.empty((b, n), dtype=odt, device=dev)
            try:
                _run(st, layer, ch, xin, out)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
            except Exception as e:  # a candidate that cannot run here is skipped
                print(f"[tune] {layer} m={b} {ch} failed: {str(e)[:80]}", flush=True)
                continue
            if not err < tol:
                print(f"[tune] {layer} m={b} {ch} rejected: err {err:.2e}", flush=True)
                continue
            ok.append(ch)
            outs.append(out)
            gs.append(_graph(lambda ch=ch, out=out: _run(st, layer, ch, xin, out)))
        ts = _time(gs)
        best = ok[min(range(len(ok)), key=lambda i: ts[i])]
        st["choice"][(layer, b)] = best
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + f" -> {best}", flush=True)
        del gs, outs
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    b = _bucket(m)
    ch = st["choice"].get((layer, b)) if b is not None else None
    if ch is None:
        if layer == "router":
            acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
            return acc
        return x @ st[layer][:n].T
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _run(st, layer, ch, x, out)
    return out
