# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v86).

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
#define WQ_LIST(X) X(32, 1, 11, 2, 4, 2, 1) X(32, 1, 3, 16, 12, 1, 4) X(32, 1, 11, 2, 3, 2, 1) X(32, 1, 12, 2, 3, 2, 1) X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 2, 12, 12, 1, 4) X(32, 1, 1, 16, 16, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(32, 1, 2, 4, 4, 2, 1) X(128, 1, 3, 8, 8, 1, 4) X(128, 1, 2, 12, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4)
#define RX_LIST(X) X(2, 2, 4, 2, 4, 16) X(1, 1, 8, 1, 4, 2) X(2, 1, 8, 1, 4, 2) X(4, 1, 4, 1, 4, 4)
#define RD_XLIST RDX(1, 1, 16, 1, 8, 229) RDX(1, 1, 16, 1, 8, 101) RDX(1, 1, 4, 4, 8, 549) RDX(1, 1, 16, 1, 8, 8388837) RDX(1, 1, 16, 1, 8, 8388709) RDX(1, 1, 16, 1, 8, 8388725) RDX(1, 1, 16, 1, 8, 8389349) RDX(1, 1, 16, 1, 8, 8389221) RDX(1, 1, 16, 1, 8, 2155872485) RDX(1, 1, 16, 1, 8, 8598323429) RDX(1, 1, 16, 1, 8, 25778192613) RDX(1, 1, 16, 1, 8, 2155872357) RDX(1, 1, 16, 1, 8, 8598323301) RDX(1, 1, 16, 1, 8, 25778192485) RDX(1, 1, 16, 1, 8, 2155872373) RDX(1, 1, 16, 1, 8, 8598323317) RDX(1, 1, 16, 1, 8, 25778192501) RDX(1, 1, 16, 1, 8, 2155872997) RDX(1, 1, 16, 1, 8, 8598323941) RDX(1, 1, 16, 1, 8, 25778193125) RDX(1, 1, 16, 1, 8, 2155872869) RDX(1, 1, 16, 1, 8, 8598323813) RDX(1, 1, 16, 1, 8, 25778192997) RDX(1, 1, 4, 4, 8, 37) RDX(2, 1, 4, 4, 8, 50275) RDX(2, 1, 4, 4, 8, 50211) RDX(2, 2, 4, 4, 8, 50275) RDX(2, 1, 4, 4, 8, 8438883) RDX(2, 1, 4, 4, 8, 2155922531) RDX(2, 1, 4, 4, 8, 8598373475) RDX(2, 1, 4, 4, 8, 25778242659) RDX(1, 1, 16, 1, 8, 37) RDX(1, 1, 16, 1, 8, 8388645) RDX(1, 1, 16, 1, 8, 2155872293) RDX(1, 1, 16, 1, 8, 8598323237) RDX(1, 1, 16, 1, 8, 25778192421) RDX(2, 2, 8, 1, 16, 49) RDX(2, 2, 8, 1, 16, 113) RDX(2, 2, 8, 1, 16, 8388657) RDX(2, 2, 8, 1, 16, 8388721) RDX(2, 2, 8, 1, 16, 2155872305) RDX(2, 2, 8, 1, 16, 8598323249) RDX(2, 2, 8, 1, 16, 25778192433) RDX(2, 2, 8, 1, 16, 2155872369) RDX(2, 2, 8, 1, 16, 8598323313) RDX(2, 2, 8, 1, 16, 25778192497) RDX(4, 1, 8, 1, 16, 1635) RDX(4, 1, 8, 1, 16, 1059) RDX(1, 2, 8, 1, 2, 101) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 229) RDX(1, 1, 8, 1, 2, 613) RDX(1, 2, 8, 1, 2, 8388837) RDX(1, 2, 8, 1, 2, 8388709) RDX(1, 2, 8, 1, 2, 12583141) RDX(1, 2, 8, 1, 2, 2155872485) RDX(1, 2, 8, 1, 2, 8598323429) RDX(1, 2, 8, 1, 2, 25778192613) RDX(1, 2, 8, 1, 2, 2155872357) RDX(1, 2, 8, 1, 2, 8598323301) RDX(1, 2, 8, 1, 2, 25778192485) RDX(2, 1, 4, 1, 4, 1123) RDX(2, 1, 4, 1, 4, 131683) RDX(2, 1, 4, 1, 4, 8389731) RDX(2, 1, 4, 1, 4, 2155873379) RDX(2, 1, 4, 1, 4, 8598324323) RDX(2, 1, 4, 1, 4, 25778193507) RDX(1, 2, 8, 4, 2, 101) RDX(1, 2, 8, 4, 2, 8388709) RDX(1, 2, 8, 4, 2, 2155872357) RDX(1, 2, 8, 4, 2, 8598323301) RDX(1, 2, 8, 4, 2, 25778192485) RDX(2, 2, 4, 1, 16, 49) RDX(2, 2, 4, 1, 16, 2097) RDX(2, 2, 4, 1, 16, 113) RDX(2, 2, 4, 1, 16, 8388657) RDX(2, 2, 4, 1, 16, 2155872305) RDX(2, 2, 4, 1, 16, 8598323249) RDX(2, 2, 4, 1, 16, 25778192433)

@@LIGHT_PRELUDE@@
@@SK15_CU@@
@@SK16_CU@@
@@MK_CU@@
@@RT14_CU@@
@@DG_CU@@
@@RTW_CU@@
@@LTS_CU@@
@@RD_CU@@
@@WQ_CU@@
@@OL_CU@@
@@RRC_CU@@
@@R8_CU@@
@@RTC2_CU@@
@@RX_CU@@
@@OG_CU@@
@@RTWS_CU@@
@@RRZ_CU@@
#define SAB_LIST(X) X(4, 2, 8, 2, 1, 16, 2081)
@@SAB_CU@@
@@RQ_CU@@
@@RTX_CU@@
"""

CPP_SRC = """
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);
void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);
void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);
void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC);
void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo);
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL);
void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);
void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb, int64_t MT, int64_t CS, int64_t WK);
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);
void sab_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);
int64_t sab_smem(int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v56", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "dg_run", "rtw_run", "lts_run", "rd_run", "rr_run", "rrb_run", "rrt_run", "wq_run", "wq_maxclusters", "ol_run", "rrc_run", "r8_run", "rtc2_run", "rx_run", "og_run", "rtws_run", "rrz_run", "sab_run", "sab_smem", "rq_f32_run", "rq_z1_run", "rq_zc_run", "rq_zs_run", "rtx_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_NO_LEGACY", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM", "-DRD_ESR=16", "-DRRC_POST"],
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


# host side of src/r8.cu: 8-row-strip units (two k-blocks per unit) and per-warp escape records


def sab_chunks(K, WK, S, uneven):
    """32-k groups of every (rank, ks): c0 [S, WK], kg [S, WK] (first group, count), and per group cq: rank, ks, q."""
    Q = K // 32
    c0 = torch.zeros(S, WK, dtype=torch.long)
    kg = torch.zeros(S, WK, dtype=torch.long)
    for r in range(S):
        if uneven:
            a, b = (r * Q) // S, ((r + 1) * Q) // S
            for k_ in range(WK):
                c0[r, k_] = a + (k_ * (b - a)) // WK
                kg[r, k_] = a + ((k_ + 1) * (b - a)) // WK - c0[r, k_]
        else:
            for k_ in range(WK):
                c0[r, k_] = r * (Q // S) + k_ * (Q // (S * WK))
                kg[r, k_] = Q // (S * WK)
    rank_of = torch.zeros(Q, dtype=torch.long)
    ks_of = torch.zeros(Q, dtype=torch.long)
    q_of = torch.zeros(Q, dtype=torch.long)
    for r in range(S):
        for k_ in range(WK):
            a, n_ = int(c0[r, k_]), int(kg[r, k_])
            rank_of[a:a + n_] = r
            ks_of[a:a + n_] = k_
            q_of[a:a + n_] = torch.arange(n_)
    return c0, kg, rank_of, ks_of, q_of


def sab_geom(N, K, R, WK, RG, S, uneven=False):
    rows_cta = RG * 8 * R
    assert N % rows_cta == 0 and K % 32 == 0 and (uneven or K % (S * WK * 32) == 0), (N, K, R, WK, RG, S)
    NW = RG * WK
    Q = K // 32
    KG = ((Q + S - 1) // S + WK - 1) // WK if uneven else K // (S * WK * 32)
    return dict(rows_cta=rows_cta, NW=NW, KG=KG, KU=KG * (R // 4), kgmin=(Q // S) // WK if uneven else KG,
                ncta=(N // rows_cta) * S, G=(N // rows_cta) * S * NW)


def sab_pack(w, R, WK, RG, S, ESR=32, desc=False, xrot=False, uneven=False, ein=False):
    """w [N, K] bf16 (cuda) -> dict(units uint8 [KU * G, 1536] (stream order), base, esc int32 [G, ESR] (desc:
    [G, ESR, 2]), nesc_max)."""
    N, K = w.shape
    gm = sab_geom(N, K, R, WK, RG, S, uneven)
    NW, KU, G, rows_cta = gm["NW"], gm["KU"], gm["G"], gm["rows_cta"]
    assert not (xrot and uneven)
    dev = w.device
    c0t, kgt, rank_of, ks_of, q_of = sab_chunks(K, WK, S, uneven)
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
    # byte grid [KU, G, plane 2, lane 32, word 4, byte 4] -> (row, k)
    n = torch.arange(KU, device=dev).view(KU, 1, 1, 1, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1, 1, 1, 1)
    p = torch.arange(2, device=dev).view(1, 1, 2, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1, 1)
    wd = torch.arange(4, device=dev).view(1, 1, 1, 1, 4, 1)
    j = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 4)
    cta, warp = gw // NW, gw % NW
    ks, rg = warp // RG, warp % RG
    rb, rank = cta // S, cta % S
    row0 = rb * rows_cta + rg * 8 * R
    c0g = c0t.to(dev)[rank, ks]                      # first 32-k group of the warp
    kgg = kgt.to(dev)[rank, ks]                      # its group count
    g, c = lane // 4, lane % 4
    KG = gm["KG"]
    if R == 4:
        strip, s, q = wd, p, n
    else:
        strip, s, q = wd + 4 * p, n % 2, n // 2
    if xrot:   # step (n // UPG) of the warp works on k group (step + rb) % KG
        q = (q + rb) % KG
    row = row0 + 8 * strip + g
    k = 32 * (c0g + torch.minimum(q, kgg - 1)) + 8 * c + 4 * s + j   # (uneven: steps past kg are never loaded)
    flat = (row * K + k).expand(KU, G, 2, 32, 4, 4).reshape(-1)
    LB = lb.flatten()[flat].view(KU, G, 2, 512)
    CD = code.flatten()[flat].view(KU, G, 2, 512)
    del flat
    cpl = (CD[:, :, 0] | (CD[:, :, 1] << 4)).view(KU, G, 1, 512)
    units = torch.cat([LB, cpl], dim=2).to(torch.uint8).view(KU * G, 1536)
    units = _d9(units).contiguous()
    # escapes -> (warp gw, unit n, lane, element e); element e = 2 (4 wd + p + 2 (j >> 1)) + (j & 1)
    idx = (~ok).nonzero()
    rows_e, cols_e = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows_e, cols_e].long()
    elb = lb[rows_e, cols_e].long()
    rbE, rr = rows_e // rows_cta, rows_e % rows_cta
    rgE, stE, gE = rr // (8 * R), (rr % (8 * R)) // 8, rr % 8
    cq = cols_e // 32
    rankE, ksE, qE, wi = rank_of.to(dev)[cq], ks_of.to(dev)[cq], q_of.to(dev)[cq], cols_e % 32
    cE, sE, jE = wi // 8, (wi % 8) // 4, wi % 4
    if xrot:   # k group -> step
        qE = (qE - rbE) % KG
    if R == 4:
        wdE, pE, nE = stE, sE, qE
    else:
        wdE, pE, nE = stE % 4, stE // 4, 2 * qE + sE
    laneE = 4 * gE + cE
    eE = 2 * (4 * wdE + pE + 2 * (jE >> 1)) + (jE & 1)
    gwE = (rbE * S + rankE) * NW + ksE * RG + rgE
    assert nE.numel() == 0 or int(nE.max()) < 255
    if desc:   # group q | strip << 8 | row in strip << 11 | k offset in the group << 14; hb | lb << 8
        rec = qE | (stE << 8) | (gE << 11) | (wi << 14)
        rec1 = ehb | (elb << 8)
        order = torch.argsort(gwE * 4096 + qE)
        rec1 = rec1[order].cpu()
    else:
        rec = nE | (laneE << 8) | (eE << 13) | (ehb << 18)
        order = torch.argsort(gwE * 4096 + nE)
    rec, gwE = rec[order].cpu(), gwE[order].cpu()
    counts = torch.bincount(gwE, minlength=G)
    nmax = int(counts.max()) if counts.numel() else 0
    assert nmax <= ESR, f"sab: too many escapes for one warp: {nmax} > {ESR}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gwE]
    if desc:
        tab = torch.zeros((G, ESR, 2), dtype=torch.int64)
        tab[:, :, 0] = 0xFFFFFFFF
        tab[gwE, pos, 0] = rec
        tab[gwE, pos, 1] = rec1
    else:
        tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
        tab[gwE, pos] = rec
    esc = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous().to(dev)
    if ein:   # step 0 = [G][UPG 1536 + records], steps >= 1 = [G][UPG][1536]
        assert ESR == 32
        UPG = R // 4
        KG = gm["KG"]
        U = units.view(KG, UPG, G, 1536).permute(0, 2, 1, 3).reshape(KG, G, UPG * 1536)
        RBy = esc.view(G, -1).view(torch.uint8)
        blk0 = torch.cat([U[0], RBy], dim=1).reshape(-1)
        units = torch.cat([blk0, U[1:].reshape(-1)]).contiguous()
        esc = esc[:1].contiguous()   # unused by the kernel
    return dict(units=units, base=base, esc=esc, nesc_max=nmax, nesc=int(rec.numel()), **gm)


def sab_pack_dyn(w, R, WK, RG, S):
    """kdyn units: stream [Q][CTAs][RG][UPG][1552]: the 1536 B unit (same byte layout as sab) + a 16 B escape header
    (count, then up to 5 records lane | elem << 5 | hb << 10, 3 bytes each). Q = K / (32 S) k groups per row group."""
    N, K = w.shape
    rows_cta = RG * 8 * R
    assert N % rows_cta == 0 and K % 32 == 0
    UPG = R // 4
    Qt = K // 32
    c0r = torch.tensor([(r * Qt) // S for r in range(S + 1)])
    Q = int((c0r[1:] - c0r[:-1]).max())
    NCTA = (N // rows_cta) * S
    dev = w.device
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
    # grid [Q, NCTA, RG, UPG, plane 2, lane 32, word 4, byte 4]
    j = torch.arange(Q, device=dev).view(Q, 1, 1, 1, 1, 1, 1, 1)
    cta = torch.arange(NCTA, device=dev).view(1, NCTA, 1, 1, 1, 1, 1, 1)
    rg = torch.arange(RG, device=dev).view(1, 1, RG, 1, 1, 1, 1, 1)
    uu = torch.arange(UPG, device=dev).view(1, 1, 1, UPG, 1, 1, 1, 1)
    p = torch.arange(2, device=dev).view(1, 1, 1, 1, 2, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 1, 1, 32, 1, 1)
    wd = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 1, 4, 1)
    jb = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 1, 1, 4)
    rb, rank = cta // S, cta % S
    g, c = lane // 4, lane % 4
    if R == 4:
        strip, s = wd, p
    else:
        strip, s = wd + 4 * p, uu
    row = rb * rows_cta + rg * 8 * R + 8 * strip + g
    c0g = c0r.to(dev)[rank]
    nrg = (c0r[1:] - c0r[:-1]).to(dev)[rank]
    k = 32 * (c0g + torch.minimum(j, nrg - 1)) + 8 * c + 4 * s + jb   # (groups past a rank's share: never loaded)
    shp = (Q, NCTA, RG, UPG, 2, 32, 4, 4)
    flat = (row * K + k).expand(*shp).reshape(-1)
    LB = lb.flatten()[flat].view(Q * NCTA * RG * UPG, 2, 512)
    CD = code.flatten()[flat].view(Q * NCTA * RG * UPG, 2, 512)
    del flat
    cpl = (CD[:, 0] | (CD[:, 1] << 4)).view(-1, 1, 512)
    units = _d9(torch.cat([LB, cpl], dim=1).to(torch.uint8).view(-1, 1536))
    NU = units.shape[0]
    # escapes -> unit id, lane, element
    idx = (~ok).nonzero()
    rows_e, cols_e = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows_e, cols_e].long()
    rbE, rr = rows_e // rows_cta, rows_e % rows_cta
    rgE, stE, gE = rr // (8 * R), (rr % (8 * R)) // 8, rr % 8
    cq = cols_e // 32
    rankE = torch.bucketize(cq, c0r[1:].to(dev), right=True)
    jE, wi = cq - c0r.to(dev)[rankE], cols_e % 32
    cE, sE, jbE = wi // 8, (wi % 8) // 4, wi % 4
    if R == 4:
        wdE, pE, uE = stE, sE, torch.zeros_like(sE)
    else:
        wdE, pE, uE = stE % 4, stE // 4, sE
    ctaE = rbE * S + rankE
    unitE = ((jE * NCTA + ctaE) * RG + rgE) * UPG + uE
    laneE = 4 * gE + cE
    eE = 2 * (4 * wdE + pE + 2 * (jbE >> 1)) + (jbE & 1)
    rec = laneE | (eE << 5) | (ehb << 10)
    order = torch.argsort(unitE)
    unitE, rec = unitE[order].cpu(), rec[order].cpu()
    counts = torch.bincount(unitE, minlength=NU)
    nmax = int(counts.max()) if counts.numel() else 0
    assert nmax <= 5, f"sab dyn: {nmax} escapes in one unit (header holds 5)"
    start = torch.zeros(NU + 1, dtype=torch.long)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[unitE]
    hdr = torch.zeros(NU, 16, dtype=torch.uint8)
    hdr[:, 0] = counts.to(torch.uint8)
    for b_ in range(3):
        hdr[unitE, 1 + 3 * pos + b_] = ((rec >> (8 * b_)) & 0xFF).to(torch.uint8)
    blk = torch.cat([units.cpu(), hdr], dim=1).contiguous().to(dev)   # [NU][1552], NU in stream order
    return dict(units=blk.view(-1), base=base, esc=torch.zeros(1, dtype=torch.int32, device=dev), nesc=int(rec.numel()),
                nesc_max=nmax, ncta=NCTA, NW=RG * WK, KG=Q, Q=Q)


def compress_r8(w, d9):
    """w [N, K] bf16 -> units uint8 [N/8, K/128, 1536] (r8 layout), base, escapes (rows, cols, high byte)."""
    N, K = w.shape
    S8, KH = N // 8, K // 128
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
    lb6 = lb.view(S8, 8, KH, 2, 4, 16)          # [strip, g, unit, half (k-block of the pair), c, 16 k]
    c6 = code.view(S8, 8, KH, 2, 4, 16)
    p0 = lb6[:, :, :, 0].permute(0, 2, 1, 3, 4)  # [strip, unit, g, c, 16]
    p1 = lb6[:, :, :, 1].permute(0, 2, 1, 3, 4)
    p2 = (c6[:, :, :, 0] | (c6[:, :, :, 1] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S8, KH, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    return dict(units=d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=lb[rows, cols].long(), S8=S8, KH=KH)


def plan_r8_ve(S8, KH, NW, rows, cols, hb, lb, ESR=16):
    """r8 VE records [S8 * NW, ESR] int32: row % 8 | k << 4 | hb << 14 | low << 22, k within the warp's k range."""
    KU = KH // NW
    rows, cols, hb, lb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long(), lb.cpu().long()
    strip = rows // 8
    warp = (cols // 128) // KU
    kloc = cols - warp * KU * 128
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "r8 VE: warp k range above 1024"
    rec = (rows % 8) | (kloc << 4) | (hb << 14) | (lb << 22)
    gid = strip * NW + warp
    order = torch.argsort(gid, stable=True)
    rec, gid = rec[order], gid[order]
    G = S8 * NW
    counts = torch.bincount(gid, minlength=G)
    assert int(counts.max()) <= ESR, f"r8 VE: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_r8(S8, KH, NW, rows, cols, hb, ESR=16):
    """Escape records [S8 * NW, ESR] int32: n | lane << 8 | elem << 13 | hb << 18 sorted by n (n = unit of the warp)."""
    KU = KH // NW
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    strip, g = rows // 8, rows % 8
    kb = cols // 64
    unit, h = kb // 2, kb % 2
    kk = cols % 64
    c, i = kk // 16, kk % 16
    s, j = i // 4, i % 4
    q = 4 * s + h + 2 * (j >= 2).long()
    e = 2 * q + (j % 2)
    lane = g * 4 + c
    warp, n = unit // KU, unit % KU
    rec = n | (lane << 8) | (e << 13) | (hb << 18)
    gid = strip * NW + warp
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    G = S8 * NW
    counts = torch.bincount(gid, minlength=G)
    assert int(counts.max()) <= ESR, f"r8: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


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



# 11-bit units for rd (code bit 21): per 1024-weight unit [low bytes rows g: 512][rows g + 8: 512][code words A0, A1 per
# lane: 256][code word B per lane: 128]; code = sign + 2-bit offset of exp >> 1 from base b (window b .. b + 3);
# escapes stored as offset 0, fixed in the kernel by xor-ing b ^ e7 into the decoded high byte (per-warp records)
def compress11(w: torch.Tensor, shift=False):
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    if shift:   # shifted pairing: s = (e8 + 1) >> 1 = e7 + exp0 (exp0 = top bit of the low byte)
        e7 = e7 + (lb >> 7)
    cnt = torch.bincount(e7.flatten(), minlength=129).cpu()
    b = int(max(range(125), key=lambda i: int(cnt[i:i + 4].sum())))
    off = e7 - b
    ok = (off >= 0) & (off <= 3)
    assert int(e7.max()) <= b + 4, "F11: exponent range"
    code = torch.where(ok, off, torch.zeros_like(off))
    def lanes(t):
        t5 = t.view(S, 16, KB, 4, 16)
        return torch.stack([t5[:, 0:8], t5[:, 8:16]]).permute(0, 1, 3, 2, 4, 5).reshape(2, S, KB, 32, 4, 4).long()
    C, Sg = lanes(code), lanes(sign)
    j = torch.arange(4, device=w.device)
    def word(st_, extra):
        v = (C[0, :, :, :, st_] << (8 * j)) | (Sg[0, :, :, :, st_] << (8 * j + 7)) | (C[1, :, :, :, st_] << (8 * j + 3)) \
            | (Sg[1, :, :, :, st_] << ((8 * j + 10) % 32)) | extra
        return v.sum(-1)
    cA0 = word(0, C[0, :, :, :, 3] << (8 * j + 5))
    cA1 = word(1, C[1, :, :, :, 3] << (8 * j + 5))
    cB = word(2, (Sg[0, :, :, :, 3] << (8 * j + 5)) | (Sg[1, :, :, :, 3] << (8 * j + 6)))
    def bytes_le(v):
        return torch.stack([(v >> (8 * i)) & 0xFF for i in range(4)], -1)
    lb5 = lb.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    pa = torch.stack([bytes_le(cA0), bytes_le(cA1)], 3).reshape(S, KB, 256)
    pb = bytes_le(cB).reshape(S, KB, 128)
    units = torch.cat([p0, p1, pa, pb], -1).to(torch.uint8).contiguous()
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    c11 = dict(units=units, base=b, rows=rows.cpu(), cols=cols.cpu(), e7=e7[rows, cols].long().cpu(), N=N, K=K, S=S, KB=KB, shift=shift)
    assert torch.equal(_decode11(c11).view(torch.int16), w.contiguous().view(torch.int16)), "F11: not lossless"
    return c11


def _esc_rec11(rows, cols, e7, b):
    r16, c64 = rows % 16, cols % 64
    h, g = r16 // 8, r16 % 8
    c4, b16 = c64 // 16, c64 % 16
    st_, jj = b16 // 4, b16 % 4
    t = e7 - b + 59
    assert bool(((t >= 0) & (t <= 63)).all())
    return (g * 4 + c4) | (jj << 5) | ((2 * st_ + h) << 7) | (t << 10)


def _decode11(c11):
    """the kernel's decode (bit ops + escape xor) on the GPU -> bf16 [N, K] (lossless check)."""
    S, KB, b = c11["S"], c11["KB"], c11["base"]
    u = c11["units"].long().view(S, KB, 1408)
    def w32(t):
        t = t.view(*t.shape[:-1], -1, 4)
        return t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16) | (t[..., 3] << 24)
    A = w32(u[:, :, 1024:1280]).view(S, KB, 32, 2)
    cA0, cA1, cB = A[..., 0], A[..., 1], w32(u[:, :, 1280:1408])
    M = 0xFFFFFFFF
    rotr = lambda x, k: ((x >> k) | (x << (32 - k))) & M
    rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M
    b4 = b * 0x01010101
    h = [(cA0 & 0x83838383) + b4, (rotr(cA0, 3) & 0x83838383) + b4, (cA1 & 0x83838383) + b4, (rotr(cA1, 3) & 0x83838383) + b4,
         (cB & 0x83838383) + b4, (rotr(cB, 3) & 0x83838383) + b4,
         ((rotr(cA0, 5) & 0x03030303) + b4) | (rotl(cB, 2) & 0x80808080), ((rotr(cA1, 5) & 0x03030303) + b4) | (rotl(cB, 1) & 0x80808080)]
    H = torch.stack(h, -1)
    Hb = torch.stack([(H >> (8 * i)) & 0xFF for i in range(4)], -1)
    rec = _esc_rec11(c11["rows"], c11["cols"], c11["e7"], b).to(Hb.device)
    lane, jj, q, t = rec & 31, (rec >> 5) & 3, (rec >> 7) & 7, rec >> 10
    sidx, kidx = (c11["rows"] // 16).to(Hb.device), (c11["cols"] // 64).to(Hb.device)
    Hb[sidx, kidx, lane, q, jj] ^= (b ^ (b - 59 + t)) & 0x7F
    Hb = Hb.view(S, KB, 8, 4, 4, 2, 4)
    hbN = Hb.permute(0, 5, 2, 1, 3, 4, 6).reshape(S * 16, KB * 64)
    lbt = u[:, :, :1024].view(S, KB, 2, 8, 4, 16).permute(0, 2, 3, 1, 4, 5).reshape(S * 16, KB * 64)
    if c11.get("shift"):   # shifted pairing: the decoded byte is sign | s, exp0 is subtracted
        hbN = hbN - (lbt >> 7)
    return ((hbN << 8) | lbt).to(torch.int32).to(torch.int16).view(torch.bfloat16)


def plan_rd11(S, KB, WK, CS, WR, c11):
    """per-warp record blocks (warp ((sg CS + rank) WK + wk) WR + wr): [G, rs] uint8 = 16 count bytes (one per unit),
    then the u16 records in unit order; rs multiple of 16."""
    rows, cols, e7, b = c11["rows"], c11["cols"], c11["e7"], c11["base"]
    keep = rows < S * 16
    rows, cols, e7 = rows[keep], cols[keep], e7[keep]
    KU = KB // (CS * WK)
    assert KU * CS * WK == KB and KU <= 16 and S % WR == 0
    G = S * CS * WK
    strip, kb = rows // 16, cols // 64
    KBc = KB // CS
    rank, loc = kb // KBc, kb % KBc
    wk, n = loc // KU, loc % KU
    gw = ((strip // WR * CS + rank) * WK + wk) * WR + strip % WR
    rec = _esc_rec11(rows, cols, e7, b)
    key = gw * 16 + n
    order = torch.argsort(key, stable=True)
    key, rec, gw = key[order], rec[order], gw[order]
    counts = torch.bincount(key, minlength=G * 16).view(G, 16)
    assert int(counts.max()) <= 255
    tot = counts.sum(1)
    rs = (16 + 2 * int(tot.max()) + 15) // 16 * 16
    start = torch.zeros(G + 1, dtype=torch.long)
    start[1:] = torch.cumsum(tot, 0)
    pos = torch.arange(rec.numel()) - start[gw]
    blk = torch.zeros((G, rs // 2), dtype=torch.int32)
    blk[gw, 8 + pos] = rec.int()
    out = torch.zeros((G, rs), dtype=torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 0] = (blk & 0xFF).to(torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 1] = (blk >> 8).to(torch.uint8)
    out[:, :16] = counts.to(torch.uint8)
    return out, rs



def pack_w_og(w):
    """og (WP=1): [N, K] bf16 -> [N / 64][K / 64][64 rows][64 k] k-block tiles in the 128B-swizzle layout (16 B chunk c of
    row r stored at chunk c ^ (r % 8)), one 8 KB bulk copy per stage. A lossless permutation of the weights."""
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()



def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):
    """VE escape records for rd (code bit 23): per (CTA, warp) as plan_rd, record = row % 16 | k << 4 | hb << 14 |
    low << 22 with k within the warp's k range; [G * NW, ESR] int32, -1 sentinels."""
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
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "VE: warp k range above 1024"
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, "VE: too many escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()



# 13-bit lossless hi / lo units for rrz (router, m=16/32): low bytes verbatim, exponent >> 1 nibble over a 16-value window
# (no escapes: the candidate is skipped if a matrix does not fit), lo nibble 0 codes an exact zero, sign bit planes
def _z13_lanes(t):
    N, K = t.shape
    rr = torch.arange(N).repeat_interleave(K)
    cc = torch.arange(K).repeat(N)
    ln, el = perm_lane_elem(rr, cc)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int32)
    u[rr // 16, cc // 64, ln, el] = t.contiguous().view(torch.int16).cpu().flatten().int() & 0xFFFF
    return u


def _z13_planes(u, zero_code):
    E = (u >> 8) & 0x7F
    nzm = (u & 0x7FFF) != 0
    if not zero_code and not bool(nzm.all()):
        raise ValueError("z13: exact zero outside a zero-coded matrix")
    En = E[nzm]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("z13: exponent range wider than the window")
    L = (u & 0xFF).to(torch.uint8)
    S = ((u >> 15) & 1).long()
    nib = torch.where(nzm, E - base, torch.zeros_like(E)).long()
    li = (8 * torch.arange(4).view(4, 1) + torch.arange(4).view(1, 4)).flatten()
    Nb = (nib[..., li] | (nib[..., li + 4] << 4)).to(torch.uint8)
    ii = torch.arange(8).view(8, 1)
    bb = torch.arange(4).view(1, 4)
    G = (S[..., (4 * ii + bb).flatten()] << (8 * bb + ii).flatten()).sum(-1)
    G = torch.where(G >= 2 ** 31, G - 2 ** 32, G).to(torch.int32)
    return L, Nb, G, base


def pack_z13(hi, lo, CS, WK, WR=1, lo_zero_code=True):
    KU = 128 // CS // WK
    NU = 2 * KU
    parts = [_z13_planes(_z13_lanes(hi), False), _z13_planes(_z13_lanes(lo), lo_zero_code)]
    L = torch.stack([p[0] for p in parts], dim=2)
    Nb = torch.stack([p[1] for p in parts], dim=2)
    G = torch.stack([p[2] for p in parts], dim=2)
    L = L.view(16, CS, WK, KU, 2, 32, 2, 16).permute(0, 1, 2, 3, 4, 6, 5, 7)
    Nb = Nb.view(16, CS, WK, KU, 2, 1, 32, 16)
    units = torch.cat([L, Nb], dim=5).reshape(16 * CS * WK, NU * 1536)
    sg = G.view(16, CS, WK, KU, 2, 32).permute(0, 1, 2, 5, 3, 4).reshape(16 * CS * WK, 32 * NU).contiguous()
    blk = torch.cat([units, sg.view(torch.uint8)], dim=1)
    blk = blk.view(16 // WR, WR, CS, WK, NU * 1664).permute(0, 2, 3, 1, 4).reshape(16 * CS * WK, NU * 1664).contiguous()
    return blk.to(hi.device), parts[0][3], parts[1][3]



# src/rq.cu host packing (scratch/agent_router2/rq_host.py)
def pack_f32(w, NW, RPC):
    """f32k: W FP32 [256, 8192] -> [256 / RPC][RPC][KL / 4][NW][32] float4 (lane (w, l) covers k in [(32 w + l) KL, + KL))."""
    KL = 8192 // (32 * NW)
    return w.contiguous().view(256 // RPC, RPC, NW, 32, KL // 4, 4).permute(0, 1, 4, 2, 3, 5).contiguous()


def _rq_fields(t, zero_code):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    E = (u >> 8) & 0x7F
    nz = (u & 0x7FFF) != 0
    if not zero_code and not bool(nz.all()):
        raise ValueError("13-bit: exact zero in a matrix without the zero code")
    En = E[nz]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("13-bit: exponent range wider than the window")
    return u & 0xFF, torch.where(nz, E - base, torch.zeros_like(E)), (u >> 15) & 1, base


def pack_z1(hi, lo, NW, hzc=False):
    """z1k: per row [L hi planes][L lo planes][nibble planes][sign words] (see src/rq.cu) -> (uint8 [256, 26624], bases)."""
    KL = 8192 // (32 * NW)
    NL, NLN = KL // 16, NW * 32
    Lh, Nh, Sh, bh = _rq_fields(hi, hzc)
    Ll, Nl, Sl, bl = _rq_fields(lo, True)
    lpl = lambda L: L.view(256, NLN, NL, 16).permute(0, 2, 1, 3)

    def nbytes(N):
        N = N.view(256, NLN, KL // 8, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(256, NLN, KL // 2)

    def sword(S, off):
        S = S.view(256, NLN, KL // 4, 4).long()
        q = torch.arange(KL // 4, device=S.device).view(1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(2, 3))
    parts = [lpl(Lh).reshape(256, -1), lpl(Ll).reshape(256, -1)]
    if NL == 1:
        parts.append(torch.cat([nbytes(Nh), nbytes(Nl)], dim=2).reshape(256, -1))
        sw = sword(Sh, 0) | sword(Sl, 4)
        sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=2).reshape(256, -1)
    else:
        parts += [nbytes(Nh).reshape(256, -1), nbytes(Nl).reshape(256, -1)]
        sh, sl = sword(Sh, 0), sword(Sl, 0)
        sbytes = torch.stack([(s_ >> (8 * i)) & 0xFF for s_ in (sh, sl) for i in range(4)], dim=2).reshape(256, -1)
    blk = torch.cat([p_.to(torch.int32) for p_ in parts] + [sbytes.to(torch.int32)], dim=1).to(torch.uint8)
    assert blk.shape[1] == 26624
    return blk.contiguous(), bh, bl


def pack_zs(hi, lo, CS, WK, hzc=False):
    """zsk: CTA (8-row strip, rank) -> warp -> KU k-blocks; per k-block [L hi | L lo | nibbles] (32 lanes x 16 B; lane
    4g + c = row g, k in [64 kb + 16 c, + 16)), then the warp's [32 lanes][KU] sign words."""
    KU = 128 // CS // WK
    Lh, Nh, Sh, bh = _rq_fields(hi, hzc)
    Ll, Nl, Sl, bl = _rq_fields(lo, True)
    lanes = lambda t: t.view(32, 8, 128, 4, 16).permute(0, 2, 1, 3, 4).reshape(32, 128, 32, 16)

    def nbytes(N):
        N = N.view(32, 128, 32, 2, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(32, 128, 32, 8)

    def sword(S, off):
        S = S.view(32, 128, 32, 4, 4).long()
        q = torch.arange(4, device=S.device).view(1, 1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(3, 4))
    Lh, Ll, Nh, Nl, Sh, Sl = lanes(Lh), lanes(Ll), lanes(Nh), lanes(Nl), lanes(Sh), lanes(Sl)
    unit = torch.stack([Lh, Ll, torch.cat([nbytes(Nh), nbytes(Nl)], dim=3)], dim=2).view(32, CS, WK, KU, 1536).to(torch.int32)
    sw = (sword(Sh, 0) | sword(Sl, 4)).view(32, CS, WK, KU, 32).permute(0, 1, 2, 4, 3)
    sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(32, CS, WK, KU * 128)
    blk = torch.cat([unit.reshape(32, CS, WK, KU * 1536), sbytes.to(torch.int32)], dim=3).to(torch.uint8)
    return blk.reshape(32 * CS * WK, KU * 1664).contiguous(), bh, bl


# rd MINI host side (code bit 35)


def pack_mini(w, compress_bf16):
    """w [N, K] bf16 (N % 18 == 0) -> main units [G][KB][1536], mini words [G][KB][8 lanes][6 words] (int32), base,
    main compression, row table (int32 [N]: CTA output position -> W row; 16 G + 2 c + g = CTA c's mini row g)."""
    N, K = w.shape
    assert N % 18 == 0 and K % 64 == 0
    G = N // 18
    NM = 2 * G
    NMAIN = N - NM
    full = compress_bf16(w.contiguous())
    esc_rows = set(full["rows"].tolist())
    free = [r for r in range(N) if r not in esc_rows]
    assert len(free) >= NM, f"MINI: only {len(free)} escape-free rows, {NM} needed"
    mini = free[-NM:]
    ms = set(mini)
    main = [r for r in range(N) if r not in ms]
    perm = torch.tensor(main + mini, dtype=torch.long)
    wp = w[perm.to(w.device)].contiguous()
    comp = compress_bf16(wp[:NMAIN].contiguous())
    base = comp["base"]
    u = wp[NMAIN:].view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e3 = (hb & 0x7F) - base
    assert bool(((e3 >= 0) & (e3 <= 7)).all()), "MINI: mini rows escape under the main base"
    code = ((hb >> 7) << 3) | e3                                   # [NM, K]
    KB = K // 64
    low = lb.view(G, 2, KB, 4, 16).permute(0, 2, 1, 3, 4).reshape(G, KB, 8, 16)   # lane g * 4 + cc: 16 low bytes
    c6 = code.view(G, 2, KB, 4, 4, 4)                                # [G][g][kb][cc][st][jj]
    byt = c6[:, :, :, :, 0::2, :] | (c6[:, :, :, :, 1::2, :] << 4)  # [G][g][kb][cc][q][jj]: steps 2q / 2q + 1
    cod = byt.permute(0, 2, 1, 3, 4, 5).reshape(G, KB, 8, 8)
    lane_bytes = torch.cat([low, cod], dim=3).to(torch.uint8).contiguous()      # [G][KB][8][24]
    words = lane_bytes.view(torch.int32) if lane_bytes.is_contiguous() else None   # [G][KB][8][6]
    return dict(units=comp["units"].view(G, KB, 1536), words=words, base=base, comp=comp, perm=perm.to(torch.int32), G=G, KB=KB)


def mini_blocks(words, G, KB, WK):
    """mini words [G][KB][8][6] -> per warp (c, wk) a 1536-byte block: word (unit n, lane l, j) in lane l + 8 (n % 4),
    register r = 6 (n // 4) + j at byte 512 (r // 4) + 16 L + 4 (r % 4) (rd MINI register layout)."""
    KU = KB // WK
    assert KU == 8
    wv = words.view(G, WK, KU, 8, 6)                                 # [c][wk][n][l][j]
    blk = torch.zeros((G, WK, 3, 32, 4), dtype=torch.int32, device=words.device)   # [c][wk][r // 4][L][r % 4]
    for n in range(KU):
        for j in range(6):
            r = 6 * (n // 4) + j
            L0 = 8 * (n % 4)
            blk[:, :, r // 4, L0:L0 + 8, r % 4] = wv[:, :, n, :, j]
    return blk.view(G, WK, 1536 // 4).view(torch.uint8).view(G, WK, 1536)


def stream_mini(units, words, G, KB, WK, rec=None):
    """main units [G][KB][1536] + mini words -> flat stream: step 0 = [G WK][unit 0 + mini block (+ rec 64 B)],
    steps n >= 1 = [G WK][unit n]"""
    KU = KB // WK
    st = units.view(G, 1, 1, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, G * WK, 1536)
    blk = mini_blocks(words, G, KB, WK).reshape(G * WK, 1536).to(st.device)
    s0 = [st[0], blk] + ([rec.to(st.device)] if rec is not None else [])
    return torch.cat([torch.cat(s0, dim=1).flatten(), st[1:].flatten()]).contiguous()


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
    ('qkv_gate', 1): [('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 101), ('rd', 1, 1, 4, 4, 549), ('rd', 1, 1, 16, 1, 8388837), ('rd', 1, 1, 16, 1, 8388709), ('rd', 1, 1, 16, 1, 8388725), ('rd', 1, 1, 16, 1, 8389349), ('rd', 1, 1, 16, 1, 8389221), ('rd', 1, 1, 16, 1, 2155872485), ('rd', 1, 1, 16, 1, 8598323429), ('rd', 1, 1, 16, 1, 25778192613), ('rd', 1, 1, 16, 1, 2155872357), ('rd', 1, 1, 16, 1, 8598323301), ('rd', 1, 1, 16, 1, 25778192485), ('rd', 1, 1, 16, 1, 2155872373), ('rd', 1, 1, 16, 1, 8598323317), ('rd', 1, 1, 16, 1, 25778192501), ('rd', 1, 1, 16, 1, 2155872997), ('rd', 1, 1, 16, 1, 8598323941), ('rd', 1, 1, 16, 1, 25778193125), ('rd', 1, 1, 16, 1, 2155872869), ('rd', 1, 1, 16, 1, 8598323813), ('rd', 1, 1, 16, 1, 25778192997)],
    ('qkv_gate', 8): [('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 101), ('rd', 1, 1, 4, 4, 37), ('rd', 1, 1, 16, 1, 8388837), ('rd', 1, 1, 16, 1, 8388709), ('rd', 1, 1, 16, 1, 8389349), ('rd', 1, 1, 16, 1, 8388725), ('rd', 1, 1, 16, 1, 2155872485), ('rd', 1, 1, 16, 1, 8598323429), ('rd', 1, 1, 16, 1, 25778192613), ('rd', 1, 1, 16, 1, 2155872357), ('rd', 1, 1, 16, 1, 8598323301), ('rd', 1, 1, 16, 1, 25778192485), ('rd', 1, 1, 16, 1, 2155872997), ('rd', 1, 1, 16, 1, 8598323941), ('rd', 1, 1, 16, 1, 25778193125), ('rd', 1, 1, 16, 1, 2155872373), ('rd', 1, 1, 16, 1, 8598323317), ('rd', 1, 1, 16, 1, 25778192501)],
    ('qkv_gate', 16): [('rd', 2, 1, 4, 4, 50275), ('rd', 2, 1, 4, 4, 50211), ('rd', 2, 2, 4, 4, 50275), ('rd', 2, 1, 4, 4, 8438883), ('rd', 2, 1, 4, 4, 2155922531), ('rd', 2, 1, 4, 4, 8598373475), ('rd', 2, 1, 4, 4, 25778242659)],
    ('qkv_gate', 32): [('wq', 32, 1, 11, 2, 4, 2, 1, 1), ('wq', 32, 1, 3, 16, 12, 1, 4, 1), ('wq', 32, 1, 11, 2, 3, 2, 1, 1), ('wq', 32, 1, 12, 2, 3, 2, 1, 1), ('wq', 32, 1, 11, 2, 4, 2, 1, 1, 0, 0, 1), ('wq', 32, 1, 3, 16, 12, 1, 4, 1, 0, 0, 1), ('wq', 32, 1, 11, 2, 3, 2, 1, 1, 0, 0, 1), ('wq', 32, 1, 12, 2, 3, 2, 1, 1, 0, 0, 1)],
    ('pooler', 1): [('rd', 1, 1, 16, 1, 37), ('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 8388837), ('rd', 1, 1, 16, 1, 8388645), ('rd', 1, 1, 16, 1, 8389349), ('rd', 1, 1, 16, 1, 2155872485), ('rd', 1, 1, 16, 1, 8598323429), ('rd', 1, 1, 16, 1, 25778192613), ('rd', 1, 1, 16, 1, 2155872293), ('rd', 1, 1, 16, 1, 8598323237), ('rd', 1, 1, 16, 1, 25778192421), ('rd', 1, 1, 16, 1, 2155872997), ('rd', 1, 1, 16, 1, 8598323941), ('rd', 1, 1, 16, 1, 25778193125)],
    ('pooler', 8): [('rd', 1, 1, 16, 1, 37), ('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 8388837), ('rd', 1, 1, 16, 1, 8388645), ('rd', 1, 1, 16, 1, 2155872485), ('rd', 1, 1, 16, 1, 8598323429), ('rd', 1, 1, 16, 1, 25778192613), ('rd', 1, 1, 16, 1, 2155872293), ('rd', 1, 1, 16, 1, 8598323237), ('rd', 1, 1, 16, 1, 25778192421)],
    ('pooler', 16): [('rd', 2, 2, 8, 1, 49), ('rd', 2, 2, 8, 1, 113), ('rx', 2, 2, 4, 2, 4), ('rd', 2, 2, 8, 1, 8388657), ('rd', 2, 2, 8, 1, 8388721), ('rd', 2, 2, 8, 1, 2155872305), ('rd', 2, 2, 8, 1, 8598323249), ('rd', 2, 2, 8, 1, 25778192433), ('rd', 2, 2, 8, 1, 2155872369), ('rd', 2, 2, 8, 1, 8598323313), ('rd', 2, 2, 8, 1, 25778192497), ('rx', 2, 2, 4, 2, 4, 1)],
    ('pooler', 32): [('wq', 32, 1, 2, 16, 8, 1, 4, 1), ('wq', 32, 1, 2, 12, 12, 1, 4, 1), ('wq', 32, 1, 2, 16, 8, 1, 4, 1, 1), ('rd', 4, 1, 8, 1, 1635), ('rd', 4, 1, 8, 1, 1059), ('wq', 32, 1, 2, 16, 8, 1, 4, 1, 0, 0, 1), ('wq', 32, 1, 2, 12, 12, 1, 4, 1, 0, 0, 1), ('wq', 32, 1, 2, 16, 8, 1, 4, 1, 1, 0, 1)],
    ('o', 1): [('rd', 1, 2, 8, 1, 101), ('rd', 1, 2, 8, 1, 2149), ('rd', 1, 2, 8, 1, 229), ('rd', 1, 1, 8, 1, 613), ('rd', 1, 2, 8, 1, 8388837), ('rd', 1, 2, 8, 1, 8388709), ('rd', 1, 2, 8, 1, 12583141), ('rd', 1, 2, 8, 1, 2155872485), ('rd', 1, 2, 8, 1, 8598323429), ('rd', 1, 2, 8, 1, 25778192613), ('rd', 1, 2, 8, 1, 2155872357), ('rd', 1, 2, 8, 1, 8598323301), ('rd', 1, 2, 8, 1, 25778192485)],
    ('o', 8): [('rd', 1, 2, 8, 1, 101), ('rd', 1, 2, 8, 1, 229), ('rx', 1, 1, 8, 1, 4), ('rd', 1, 1, 8, 1, 613), ('rd', 1, 2, 8, 1, 8388837), ('rd', 1, 2, 8, 1, 12583141), ('rd', 1, 2, 8, 1, 2155872485), ('rd', 1, 2, 8, 1, 8598323429), ('rd', 1, 2, 8, 1, 25778192613), ('rx', 1, 1, 8, 1, 4, 1)],
    ('o', 16): [('rd', 2, 1, 4, 1, 1123), ('rx', 2, 1, 8, 1, 4), ('rd', 2, 1, 4, 1, 131683), ('rd', 2, 1, 4, 1, 8389731), ('rd', 2, 1, 4, 1, 2155873379), ('rd', 2, 1, 4, 1, 8598324323), ('rd', 2, 1, 4, 1, 25778193507), ('rx', 2, 1, 8, 1, 4, 1)],
    ('o', 32): [('ol', 32), ('rx', 4, 1, 4, 1, 4), ('wq', 32, 1, 1, 16, 16, 1, 4, 1), ('wq', 32, 1, 1, 16, 16, 1, 4, 1, 0, 0, 1), ('rx', 4, 1, 4, 1, 4, 1)],
    ('unpooler', 1): [('rd', 1, 2, 8, 4, 101), ('r8', 32, 1), ('r8', 16, 1), ('r8', 16, 9), ('r8', 32, 9), ('r8', 16, 25), ('r8', 32, 25)],
    ('unpooler', 8): [('rd', 1, 2, 8, 4, 101), ('r8', 16, 1), ('r8', 32, 1), ('rd', 1, 2, 8, 4, 8388709), ('r8', 16, 9), ('r8', 32, 9), ('rd', 1, 2, 8, 4, 2155872357), ('rd', 1, 2, 8, 4, 8598323301), ('rd', 1, 2, 8, 4, 25778192485), ('r8', 16, 25), ('r8', 32, 25)],
    ('unpooler', 16): [('rd', 2, 2, 4, 1, 49), ('rd', 2, 2, 4, 1, 2097), ('rd', 2, 2, 4, 1, 113), ('rd', 2, 2, 4, 1, 8388657), ('rd', 2, 2, 4, 1, 2155872305), ('rd', 2, 2, 4, 1, 8598323249), ('rd', 2, 2, 4, 1, 25778192433)],
    ('unpooler', 32): [('sab', 4, 2, 8, 2, 1, 2081), ('wq', 32, 1, 1, 16, 8, 1, 4, 1), ('wq', 32, 1, 1, 16, 8, 1, 4, 1, 1), ('wq', 32, 1, 2, 4, 4, 2, 1, 1), ('wq', 32, 1, 1, 16, 8, 1, 4, 1, 0, 0, 1), ('wq', 32, 1, 1, 16, 8, 1, 4, 1, 1, 0, 1), ('wq', 32, 1, 2, 4, 4, 2, 1, 1, 0, 0, 1)],
    ('qkv_gate', 128): [('dg', 128, 80, 4, 107), ('wq', 128, 1, 3, 8, 8, 1, 4, 1), ('wq', 128, 1, 3, 8, 8, 1, 4, 1, 1), ('wq', 128, 1, 3, 8, 8, 1, 4, 1, 0, 0, 1), ('wq', 128, 1, 3, 8, 8, 1, 4, 1, 1, 0, 1)],
    ('pooler', 128): [('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ('wq', 128, 1, 2, 12, 8, 1, 4, 1), ('wq', 128, 1, 2, 12, 8, 1, 4, 1, 1), ('wq', 128, 1, 2, 12, 8, 1, 4, 1, 0, 0, 1), ('wq', 128, 1, 2, 12, 8, 1, 4, 1, 1, 0, 1)],
    ('unpooler', 128): [('lt', 3, (66, 18, 1, 0, 0, 4, 35, 0, 5)), ('wq', 128, 1, 1, 12, 8, 1, 4, 1), ('wq', 128, 1, 1, 12, 8, 1, 4, 1, 1), ('wq', 128, 1, 1, 12, 8, 1, 4, 1, 0, 0, 1), ('wq', 128, 1, 1, 12, 8, 1, 4, 1, 1, 0, 1)],
    ('o', 128): [('lt', 1, (66, 18, 1, 0, 0, 4, 35, 0, 2)), ('og', 128, 1, 1, 8, 1), ('og', 128, 1, 1, 8, 0), ('og', 128, 1, 1, 9, 1)],
    ('qkv_gate', 256): [('lt', 0, (66, 124, 1, 0, 0, 0, 35, 0, 2))],
    ('pooler', 256): [('lt', 1, (66, 18, 1, 0, 0, 0, 35, 0, 2)), ('lt', 3, (66, 18, 1, 0, 0, 0, 35, 0, 2))],
    ('unpooler', 256): [('lt', 1, (66, 20, 1, 0, 0, 0, 35, 0, 2)), ('lt', 0, (66, 20, 1, 0, 0, 5, 35, 0, 2))],
    ('o', 256): [('lt', 1, (66, 21, 1, 0, 0, 4, 35, 0, 2)), ('og', 256, 1, 1, 5, 1)],
    ('router', 1): [('rqf', 32, 1), ('rqf', 16, 2), ('rqz1', 16, 1), ('rt14',)],
    ('router', 8): [('rqzc', 1, 16, 8, 4, 4224, 1, 3), ('rqzc', 1, 8, 16, 4, 128, 1, 2), ('rqzc', 1, 16, 8, 4, 128, 1, 3), ('rrt', 16, 8, 1)],
    ('router', 16): [('rqzc', 2, 16, 8, 4, 136, 1, 3), ('rqzc', 2, 16, 8, 4, 2176, 1, 3), ('rrt', 16, 8, 2308), ('rrt', 16, 8, 2820)],
    ('router', 32): [('rqzc', 4, 16, 8, 8, 2432, 1, 3), ('rtc2', 32, 16, 4, 64), ('rrz', 4, 16, 8, 8, 425), ('rtc2', 32, 16, 8, 64)],
    ('router', 128): [('rtc2', 64, 8, 8, 64), ('rtc2', 64, 8, 8, 128), ('rtw', 128, 32, 16, 6), ('rtws', 128, 32, 8, 8), ('rtws', 128, 16, 8, 6), ('rtx', 128, 1, 8, 4, 128), ('rtx', 128, 1, 8, 5, 128), ('rtx', 128, 0, 4, 3, 128)],
    ('router', 256): [('rtw', 128, 32, 8, 6), ('rtwp', 128, 32, 8, 6), ('rtw', 128, 64, 16, 4), ('rtws', 64, 32, 4, 8), ('rtx', 256, 1, 8, 4, 128), ('rtx', 128, 0, 8, 4, 128), ('rtx', 128, 1, 16, 8, 128)],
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


def _time(graphs, reps=101):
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
    if ch[0] == "sab":    # ("sab", R, SG, WK, RG, S, OPT): swap-AB register-direct (src/sab.cu)
        u_, e_, b_ = st["plans"][(layer, ch)]
        ext.sab_run(u_, x, out, e_, b_, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6])
        return
    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP): m <= NT
        ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0, 1, 1)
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
    if ch[0] == "rtws":   # ("rtws", MT, NC, KSPL, STG)
        tk, rd = st["rtw_sync"][ch]
        ext.rtws_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rqf":    # ("rqf", NW, RPC): m = 1, FP32 W, CTA = RPC whole rows, no cluster (src/rq.cu f32k)
        ext.rq_f32_run(st[f"router_rqf_{ch[1]}_{ch[2]}"], x, out, ch[1], ch[2])
        return
    if ch[0] == "rqz1":   # ("rqz1", NW, HZC): m = 1, 13-bit hi / lo lane runs, FMA (z1k)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_z1_run(u_, x, out, ch[1], ch[2], bh_, bl_)
        return
    if ch[0] == "rqzc":   # ("rqzc", MT, CS, WK, P, OPT, WR, MINB): rrz with min blocks per SM (zck)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_zc_run(u_, x, out, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], bh_, bl_)
        return
    if ch[0] == "rqzs":   # ("rqzs", MT, MH, CS, WK, P, OPT, MINB): swapped operands, 8-row strips (zsk)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_zs_run(u_, x, out, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], bh_, bl_)
        return
    if ch[0] == "rrz":    # ("rrz", MT, CS, WK, P, OPT)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rrz_run(u_, x, out, ch[1], ch[2], ch[3], ch[4] | (ch[5] << 8), bh_, bl_, 1)
        return
    if ch[0] == "rtwp":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtx":    # ("rtx", NT, ES, KBC, STG, PROMO): W as A, x as B, K split + TMA reduce-add (src/rtx.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtx_run(st["router_pkx"] if ch[2] else st["router_pk64"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], 0)
        return
    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split
        ext.rtc2_run(st["router_pk64"], x, out, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtw":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st["router_hi"], st["router_lo"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "mkr":
        ext.mk_run(st["router_units"], x, out, st["plans"][("router", ch)], st["router_KB"], st["router_S"], st["router_base"],
                   ch[1], ch[2], ch[3], 3, st["router_baseb"], 1, 0, st["nodbg"])
        return
    if ch[0] == "rrc":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        hb_, lb_ = st["router_rrc_bases"]
        ext.rrc_run(st[f"router_rrcu_{ch[1]}_{ch[2]}"], x, out, st["plans"][("router", ch)], hb_, lb_, mt, ch[1], ch[2], ch[3])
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
        ri = ch[11] if len(ch) > 11 else 0
        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")]
        ext.wq_run(wsrc_, x, out, st["plans"][(layer, ch)], st[layer + "_KB"],
                   st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"],
                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32))
        return
    sliced = layer == "unpooler" and m <= 8
    if ch[0] == "r8":   # 8-row strips over the whole K: no cross-CTA reduction
        ext.r8_run(st[layer + "_r8u" + ("_s" if sliced else "")], x, out, st["plans"][(layer + ("_s" if sliced else ""), ch)],
                   st[layer + "_r8b" + ("_s" if sliced else "")], ch[1], ch[2])
        return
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
        if (d9 >> 21) & 1:   # 11-bit units (F11; code bit 30: shifted pairing)
            blk, rs = esc
            sx = "s" if (d9 >> 30) & 1 else ""
            ext.rd_run(st[f"{layer}_rdu11{sx}_{ch[3]}_{ch[4]}_{wr}"], x, out, blk, KB, st[layer + "_base11" + sx] | (rs << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        if (d9 >> 35) & 1:   # MINI (128 CTAs x 18 rows; VEI: + inline record words)
            mi_ = st[layer + "_mini"]
            vei_ = (d9 >> 33) & 1
            ext.rd_run(mi_["uvei"] if vei_ else mi_["u"], x, out, mi_["esc"], mi_["KB"], mi_["base"] | ((64 << 8) if vei_ else 0), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)
            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + "_vei"], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)
    elif ch[0] == "rx":   # rd units and records, x resident in shared memory
        rxi_ = len(ch) > 6 and ch[6]
        ext.rx_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{ch[5]}" + ("_s" if sliced else "") + ("_vei" if rxi_ else "")], x, out, esc, KB, base,
                   ch[1], ch[2], ch[3], ch[4], ch[5] | (256 if rxi_ else 0))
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


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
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
              try:
                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "sab":
                      assert not sliced
                      pkk = ("sabpk", name, ch[1], ch[3], ch[4], ch[5], bool(ch[6] & 128), bool(ch[6] & 256), bool(ch[6] & 1024), bool(ch[6] & 2048))
                      if pkk not in st:
                          st[pkk] = sab_pack(w, ch[1], ch[3], ch[4], ch[5], desc=bool(ch[6] & 128), xrot=bool(ch[6] & 256),
                                             uneven=bool(ch[6] & 1024), ein=bool(ch[6] & 2048))
                      pk_ = st[pkk]
                      st["plans"][key] = (pk_["units"], pk_["esc"], pk_["base"])
                      continue
                  if ch[0] == "og":
                      if ch[5] and name + "_ogpk" not in st:
                          st[name + "_ogpk"] = pack_w_og(w)
                      continue
                  if ch[0] == "lt":
                      if "lt_cfg" not in st:
                          st["lt_cfg"], st["lt_ws"] = {}, torch.empty(32 << 20, dtype=torch.uint8, device=dev)
                      st["lt_cfg"][ch] = torch.tensor(list(ch[2]) + [32 << 20], dtype=torch.int64)
                      if ch[1] & 1 and name + "_t" not in st:
                          st[name + "_t"] = w.t().contiguous()
                      continue
                  if ch[0] == "wq":
                      assert not sliced
                      # known-unsafe shapes of the wq kernel: ring sizes not a multiple of KQ (a fast K phase can pass a
                      # stale mbarrier parity -> launch failure), UB=2 with KQ=4 (wrong results)
                      assert not (ch[7] > 1 and (ch[4] % ch[7] or ch[5] % ch[7])), "wq: ring % KQ"
                      assert not ((ch[6] % 20) >= 10 and (ch[6] % 20) // 10 == 1 and ch[7] > 1), "wq: UB2 + KQ > 1"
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
                              if len(ch) > 11 and ch[11]:   # RI: [G][tile 0 + records], then k-blocks 1.. [KB - 1][G][WB]
                                  assert len(ch) > 8 and ch[8], "wq RI needs SO"
                                  so_ = st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                                  G_ = so_.shape[1]
                                  rec_ = st["plans"][key].contiguous().view(torch.uint8).view(G_, -1).to(so_.device)
                                  st[f"{name}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] = torch.cat(
                                      [torch.cat([so_[0], rec_], dim=1).flatten(), so_[1:].flatten()]).contiguous()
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
                  elif ch[0] == "r8":
                      sfx = "_s" if sliced else ""
                      if name + "_r8u" + sfx not in st:
                          c8 = compress_r8(w[:Sl * 16].contiguous(), _d9)
                          st[name + "_r8u" + sfx], st[name + "_r8b" + sfx] = c8["units"].to(dev), c8["base"]
                          st[name + "_r8c" + sfx] = c8
                      c8 = st[name + "_r8c" + sfx]
                      try:
                          if (ch[2] >> 3) & 1:   # VE records
                              st["plans"][key] = plan_r8_ve(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"], c8["lb"]).to(dev)
                          else:
                              st["plans"][key] = plan_r8(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"]).to(dev)
                      except AssertionError as e:
                          print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                  elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 21) & 1:   # 11-bit units (F11)
                      assert not sliced
                      WK_, CS_ = ch[3], ch[4]
                      WR_ = 1 << ((ch[5] >> 11) & 3)
                      KU_ = KB // CS_ // WK_
                      sh_ = bool((ch[5] >> 30) & 1)   # F11S: shifted exponent pairing
                      ck_ = name + ("_c11s" if sh_ else "_c11")
                      if ck_ not in st:
                          st[ck_] = compress11(w, shift=sh_)
                          st[name + ("_base11s" if sh_ else "_base11")] = st[ck_]["base"]
                      c11_ = st[ck_]
                      uk = f"{name}_rdu11{'s' if sh_ else ''}_{WK_}_{CS_}_{WR_}"
                      if uk not in st:
                          st[uk] = c11_["units"].view(S // WR_, WR_, CS_, WK_, KU_, 1408).permute(4, 0, 2, 3, 1, 5).reshape(KU_, S * CS_ * WK_, 1408).contiguous()
                      blk_, rs_ = plan_rd11(S, KB, WK_, CS_, WR_, c11_)
                      st["plans"][key] = (blk_.to(dev), rs_)
                  elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 35) & 1:   # MINI: 128 CTAs x (strip + 2 mini rows)
                      assert not sliced and w.shape[0] % 18 == 0 and ch[3] == 16 and ch[4] == 1, "MINI: N % 18, WK 16, CS 1"
                      if name + "_mini" not in st:
                          pk_ = pack_mini(w, compress_bf16)
                          cm_ = pk_["comp"]
                          pl_ = plan_rd_ve(pk_["G"], pk_["KB"], 16, 1, cm_["rows"].cpu(), cm_["cols"].cpu(), cm_["hb"].cpu(), cm_["lb"].cpu())
                          st[name + "_mini"] = dict(base=pk_["base"], KB=pk_["KB"],
                                                    esc=torch.cat([pl_.flatten(), pk_["perm"]]).contiguous().to(dev),
                                                    u=stream_mini(pk_["units"], pk_["words"], pk_["G"], pk_["KB"], 16).to(dev),
                                                    uvei=stream_mini(pk_["units"], pk_["words"], pk_["G"], pk_["KB"], 16,
                                                                     rec=pl_.contiguous().view(torch.uint8).view(pk_["G"] * 16, 64)).to(dev))
                      st["plans"][key] = st[name + "_mini"]["esc"]
                  elif ch[0] in ("rd", "rx"):
                      WK_, CS_ = ch[3], ch[4]
                      KU_ = KB // CS_ // WK_
                      assert KU_ * CS_ * WK_ == KB
                      WR_ = ch[5] if ch[0] == "rx" else 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)
                      assert Sl % WR_ == 0
                      uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "")
                      if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                          st[uk] = comp["units"][:Sl].view(Sl // WR_, WR_, CS_, WK_, KU_, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records
                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_).to(dev)
                          if (ch[5] >> 33) & 1 and uk + "_vei" not in st:   # VEI stream: [G][unit 0 + 64 record bytes], units 1..
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
                      else:
                          pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                          assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                          st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp
                          if ch[0] == "rx" and len(ch) > 6 and ch[6] and uk + "_vei" not in st:   # rx inline records
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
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
              except Exception as e_:   # this candidate cannot be prepared here: the tuner skips it
                  print(f"[tune] {name} {ch} skipped in preparation: {str(e_)[:80]}", flush=True)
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
            if ch[0] == "rqf" and f"router_rqf_{ch[1]}_{ch[2]}" not in st:
                st[f"router_rqf_{ch[1]}_{ch[2]}"] = pack_f32(r, ch[1], ch[2])
            if ch[0] in ("rqz1", "rqzc", "rqzs") and ("router", ch) not in st["plans"]:
                try:   # 13-bit window check fails -> the candidate is skipped (the tuner falls back to the others)
                    if ch[0] == "rqz1":
                        st["plans"][("router", ch)] = pack_z1(hi, lo, ch[1], bool(ch[2]))
                    elif ch[0] == "rqzc":
                        st["plans"][("router", ch)] = pack_z13(hi, lo, ch[2], ch[3], ch[6], True)
                    else:
                        st["plans"][("router", ch)] = pack_zs(hi, lo, ch[3], ch[4], bool(ch[6] & 8192))
                except (ValueError, AssertionError) as e:
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rrz" and ("router", ch) not in st["plans"]:
                try:
                    st["plans"][("router", ch)] = pack_z13(hi, lo, ch[2], ch[3], 1, bool(ch[5] & 128))
                except (ValueError, AssertionError) as e:   # these weights do not fit the 13-bit window: skip
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rtws" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] in ("rtw", "rtwp", "rtws") and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtwp" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] == "rtx" and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs (src/rtx.cu zeroing protocol)
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtx" and ch[2] and "router_pkx" not in st:
                # [8 expert tiles][128 k-blocks][4 groups][hi 8 rows | lo 8 rows][64 k]: rows 16 g + q / 16 g + 8 + q
                # are the hi / lo of expert 8 g + q (one thread holds both accumulators)
                st["router_pkx"] = torch.stack([hi.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4), lo.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4)], dim=3).contiguous().view(-1, 64).to(dev)
            if ((ch[0] == "rtc2") or (ch[0] == "rtx" and not ch[2])) and "router_pk64" not in st:
                st["router_pk64"] = torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
            if ch[0] == "rt2" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_rt2(4, 32, rows, cols, hb, lb, part).to(dev)
            if ch[0] == "sk18" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_sk18(S, 2 * KB, st["nsm"], rows, cols, hb, lb, part).to(dev)
            if ch[0] == "rrc" and ("router", ch) not in st["plans"]:
                try:   # 12-bit hi / lo units of the router (ch_ / cl_ above), per-warp records (16 slots)
                    CS_, WK_ = ch[1], ch[2]
                    KU_ = 128 // CS_ // WK_
                    st["router_rrc_bases"] = (ch_["base"], cl_["base"])
                    if f"router_rrcu_{CS_}_{WK_}" not in st:
                        u_ = torch.stack([ch_["units"].view(16, CS_, WK_, KU_, 1536), cl_["units"].view(16, CS_, WK_, KU_, 1536)], dim=4)
                        st[f"router_rrcu_{CS_}_{WK_}"] = u_.reshape(16 * CS_ * WK_, 2 * KU_, 1536).contiguous().to(dev)
                    rl_ = []
                    for part_, c_ in ((0, ch_), (1, cl_)):
                        rr_, cc_ = c_["rows"].cpu(), c_["cols"].cpu()
                        kb_ = cc_ // 64
                        rl_.append(((rr_ // 16) * CS_ + kb_ // (WK_ * KU_), (kb_ // KU_) % WK_, 2 * (kb_ % KU_) + part_, rr_, cc_, c_["hb"].cpu(), c_["lb"].cpu()))
                    tab_ = _records(*[torch.cat([r_[i_] for r_ in rl_]) for i_ in range(7)], 16 * CS_, WK_)[:, :, 0]
                    assert bool((tab_[:, 16:] == -1).all()), "rrc: more than 16 escape records in a warp"
                    st["plans"][("router", ch)] = tab_[:, :16].contiguous().to(dev)
                except AssertionError as e:
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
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
    _get_ext()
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
        if not ok:   # no candidate runs here: kernel_fn falls back to torch for this shape
            print(f"[tune] {layer} m={b}: no working candidate -> torch", flush=True)
            continue
        ts = _time(gs)
        top = sorted(range(len(ok)), key=lambda i: ts[i])[:3]
        if len(top) > 1:
            ts2 = _time([gs[i] for i in top], reps=301)
            best = ok[top[min(range(len(top)), key=lambda j: ts2[j])]]
            fin = " | 2nd: " + " ".join(f"{ts2[j] * 1e3:.2f}" for j in range(len(top)))
        else:
            best, fin = ok[top[0]], ""
        st["choice"][(layer, b)] = best
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}", flush=True)
        del gs, outs
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    b = _bucket(m)
    ch = st["choice"].get((layer, b)) if b is not None else None
    if ch is not None and ch[0] == "lt" and m != b:   # pinned cuBLASLt configs only at the m they were tuned for
        ch = None
    if ch is None:
        if layer == "router":
            acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
            return acc
        return x @ st[layer][:n].T
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _run(st, layer, ch, x, out)
    return out
