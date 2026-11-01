"""v345 = v338 + keell0renz's XMOE W-path patches (public, Apache-2.0: keell0renz/muse-open-kernel-challenge, built on
alygg77's kernel), each behind a knob so the H200 can A/B them in-layer:
  _XSC6  lossless 6-bit block scales in the WGS stages (OKC_SC6W; 35840 B stages instead of 36864; needs every local
         scale byte in 0x40..0x7F, else the 8-bit copy stays)
  _XFCI  deferred-flush commit group (OKC_WGSFCI 3 -> 4)
  _XCEPI per-unit stream-K cost (OKC_WGSU / OKC_WGSUB = 160 / 140; 0 / 0 = the old cost model exactly)
  _XPACE weight-ring pacing at M <= 64 (stage n issued once stage n - 2 landed)
  _XWPR  warp-parallel stage ranges (shuffle scan on the x-producer warp instead of lane 0)
usage: python dev/build_v345.py sub_v338.py sub_v345.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
i0 = s.index("_X_CUDA_SRC = r'''")
i1 = s.index("'''", i0 + 20)
cu = s[i0:i1]


def rep(src, old, new, cnt=1):
    if cnt is None:   # first occurrence only
        assert src.count(old) >= 1, old[:90]
        return src.replace(old, new, 1)
    assert src.count(old) == cnt, (old[:90], src.count(old))
    return src.replace(old, new)


# ---- constants / defines
cu = rep(cu, "constexpr int WGS_PIECE = 9216;\n",
         "#ifndef OKC_SC6W\n#define OKC_SC6W 0\n#endif\n#ifndef OKC_WGSU\n#define OKC_WGSU 0\n#endif\n"
         "#ifndef OKC_WGSUB\n#define OKC_WGSUB 0\n#endif\n#ifndef OKC_WPACE\n#define OKC_WPACE 0\n#endif\n"
         "#ifndef OKC_WGSWPR\n#define OKC_WGSWPR 0\n#endif\n"
         "constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;\nconstexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;\n")
cu = rep(cu, "#define OKC_WGSFCI 3\n", "#ifndef OKC_WGSFCI\n#define OKC_WGSFCI 3\n#endif\n")

# ---- weight producer: packed stage size + pacing
old_p = """if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");"""
new_p = """if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_WPACE
if (n >= 2 && p.M <= 64) { const int pn = n - 2; wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, 5000 + gs); }
#endif
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");"""
cu = rep(cu, old_p, new_p)

# ---- x producer: warp-parallel stage ranges
cu = rep(cu, "if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n",
         "#if OKC_WGSWPR\nwgs_ranges(p, S);\n#else\nif ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n#endif\n")

# ---- consumer: 6-bit scale decode
cu = rep(cu, "const uint32_t k16c = 16u + p.zero;\n", "const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;\n")
old_c = """const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
const uint2 scg = scs;
"""
new_c = """#if OKC_SC6W
uint32_t sgs[4];
{
const int tt = wp * 32 + lane;
const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
}
#else
const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
#if !OKC_SC6W
const uint2 scg = scs;
#endif
"""
cu = rep(cu, old_c, new_c)
old_d = """const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
"""
new_d = """#if OKC_SC6W
const uint32_t sgp = sgs[js];
#else
const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
"""
cu = rep(cu, old_d, new_d)

# ---- per-unit stream-K cost (cepi) + warp-parallel ranges
old_r = """__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
uint32_t acc = 0, accB = 0;
for (int j = 0; j < nj; ++j) {
S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
}
S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
const int* pre = pb ? S.wcpB : S.wcp;
int lo = 0, hi = nj;
while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
wgs_prefix(S, nj);
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
const int j = s >> (9 - pb);
const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
"""
new_r = """__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
uint32_t acc = 0, accB = 0;
for (int j = 0; j < nj; ++j) {
S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
#if OKC_WGSU || OKC_WGSUB
acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + OKC_WGSU) << 5;
accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + OKC_WGSUB) << 4;
#else
acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
#endif
}
S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
const int* pre = pb ? S.wcpB : S.wcp;
int lo = 0, hi = nj;
while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
#if OKC_WGSU || OKC_WGSUB
const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
return (lo << (9 - pb)) + (int)(un * 16u + st);
#else
const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
#endif
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
#if OKC_WGSWPR
const int lane = threadIdx.x & 31;
const int G = gridDim.x, c = blockIdx.x;
uint32_t carryA = 0, carryB = 0;
for (int j0 = 0; j0 < nj; j0 += 32) {
const int j = j0 + lane;
uint32_t ia = 0, ib = 0;
if (j < nj) {
#if OKC_WGSU || OKC_WGSUB
ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + OKC_WGSU) << 5;
ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + OKC_WGSUB) << 4;
#else
ia = (uint32_t)wgs_cost(0, S.jC[j]) << 9;
ib = (uint32_t)wgs_cost(1, S.jC[j]) << 8;
#endif
}
uint32_t sa = ia, sb = ib;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);
if (lane >= d) { sa += va; sb += vb; }
}
if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }
carryA += __shfl_sync(0xffffffffu, sa, 31);
carryB += __shfl_sync(0xffffffffu, sb, 31);
}
if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }
__syncwarp();
const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;
const uint32_t tot = pbl ? carryB : carryA;
int res;
if (kk == 1 && c == G - 1) res = nj << (9 - pbl);
else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
if (lane < 4) S.wgr[lane] = res;
__syncwarp();
#else
wgs_prefix(S, nj);
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#endif
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
const int j = s >> (9 - pb);
#if OKC_WGSU || OKC_WGSUB
const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = (uint32_t)wgs_unitc(pb);
const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
#else
const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
#endif
"""
cu = rep(cu, old_r, new_r)
s = s[:i0] + cu + s[i1:]

# ---- Python: SC6 WGS copies
old_w = """def _X__wgs_copy(codes, sf, rows):"""
new_w = """def _X__sc6_ok(*sfs):   # v345: every scale byte in 0x40..0x7F, so byte - 0x40 is a lossless 6-bit value
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True

def _X__sc6_wgs(s):   # v345 (keell0renz SC6): [..., 1024] piece scale bytes -> [..., 768] (plane W 4 B / plane H 2 B per thread)
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()

def _X__wgs_copy(codes, sf, rows, sc6=False):"""
s = rep(s, old_w, new_w)
old_w2 = """    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)"""
new_w2 = """    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    if sc6:
        s = _X__sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)"""
s = rep(s, old_w2, new_w2)
old_pp = """    if _X__wgs_on():
        state["w"].append(torch.cat([_X__wgs_copy(weights["w13"][e], weights["w13_sf"][e], _X__kperm_rows(rowsA)) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_X__wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))"""
new_pp = """    state["sc6"] = _X__sc6_ok(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])   # v345
    if _X__wgs_on():
        for six in ((False, True) if (state["sc6"] and _XSC6_BOTH) else ((True,) if (state["sc6"] and _XSC6) else (False,))):
            ww = list(state["w"][:12])
            ww.append(torch.cat([_X__wgs_copy(weights["w13"][e], weights["w13_sf"][e], _X__kperm_rows(rowsA), six) for e in range(lo, lo + cnt)]))
            ww.append(torch.cat([_X__wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, six) for e in range(lo, lo + cnt)]))
            state["w6" if six else "w8"] = ww
        state["w"] = state.get("w6", state.get("w8"))"""
s = rep(s, old_pp, new_pp)
# the probe-time builds come from _x_kdefs in prepare; _X_prepare's own build loop only builds the plain defines
# ---- knobs + defines per knob state (read at each call: probes switch them between variants)
old_k = """_XMOE = int(os.environ.get("MUSE_XMOE", "1"))"""
new_k = """_XSC6 = int(os.environ.get("MUSE_XSC6", "1"))   # v345: 6-bit WGS block scales (keell0renz SC6W) when the scale bytes allow
_XSC6_BOTH = int(os.environ.get("MUSE_XSC6_BOTH", "0"))   # v345 probes: keep both WGS copies (variants switch _XSC6)
_XFCI = int(os.environ.get("MUSE_XFCI", "4"))   # v345: deferred-flush commit group (3 = alygg77)
_XCEPI = int(os.environ.get("MUSE_XCEPI", "1"))   # v345: per-unit stream-K cost 160 / 140 (0 = alygg77's model)
_XPACE = int(os.environ.get("MUSE_XPACE", "1"))   # v345: weight-ring pacing at M <= 64
_XWPR = int(os.environ.get("MUSE_XWPR", "1"))   # v345: warp-parallel stage ranges


def _x_kdefs(xs):   # v345: the knob-dependent XMOE defines (and which WGS copy they need)
    six = bool(_XSC6 and xs.get("sc6") and ("w6" in xs))
    d = (("-DOKC_SC6W=1",) if six else ()) + (("-DOKC_WGSFCI=%d" % _XFCI,) if _XFCI != 3 else ())
    d += (("-DOKC_WGSU=160", "-DOKC_WGSUB=140") if _XCEPI else ()) + (("-DOKC_WPACE=1",) if _XPACE else ())
    d += (("-DOKC_WGSWPR=1",) if _XWPR else ())
    return d, (xs["w6"] if six else xs.get("w8", xs["w"]))


_XMOE = int(os.environ.get("MUSE_XMOE", "1"))"""
s = rep(s, old_k, new_k)
old_r2 = """    xsf = xsf + (("-DOKC_XTRIG=0",) if (not _X_XTRIG and xs["sfx"]) else ())   # v336
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)"""
new_r2 = """    xsf = xsf + (("-DOKC_XTRIG=0",) if (not _X_XTRIG and xs["sfx"]) else ())   # v336
    kd, xw = _x_kdefs(xs)   # v345
    xsf = xsf + kd
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)"""
s = rep(s, old_r2, new_r2)
s = rep(s, """        xe.okc_run(xs["w"], scr, pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])""",
        """        xe.okc_run(xw, scr, pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])""")
# prepare: compile the knob-state build in the background thread (sc6 decided from the weights there too)
old_b = """        def _xrun():
            try:
                _X__ext(tuple(_X__main_defines(_xs)) + _xs)"""
new_b = """        _x6 = _X__sc6_ok(weights["w13_sf"][:LOCAL_EXPERTS], weights["w2_sf"][:LOCAL_EXPERTS])   # v345 (local_start 0 here
        _xkd = _x_kdefs({"sc6": _x6, "w6": 1, "w": None})[0]                               #  as in _X_prepare)

        def _xrun():
            try:
                _X__ext(tuple(_X__main_defines(_xs + _xkd)) + _xs + _xkd)"""
s = rep(s, old_b, new_b)
s = rep(s, """    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]""",
        """    _kd = _x_kdefs(state)[0] if state["sfx"] else ()   # v345: the knob-state build (compiled by prepare's thread already)
    mods = [tuple(_X__main_defines(state["sfx"] + _kd)) + state["sfx"] + _kd]""")
s = rep(s, """    return d, (xs["w6"] if six else xs.get("w8", xs["w"]))""",
        """    assert six or "w8" in xs or xs.get("w") is None, "v345: 8-bit WGS copy missing (set _XSC6_BOTH for _XSC6 probes)"
    return d, (xs["w6"] if six else xs.get("w8", xs["w"]))""")
s = rep(s, """# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
""", """# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# v345: the W-path patches below (SC6W 6-bit block scales, WGSFCI 4, per-unit stream-K cost U 160 / 140, ring pacing at
# M <= 64, warp-parallel stage ranges) follow keell0renz/muse-open-kernel-challenge (Apache License 2.0),
# Copyright 2026 team keell0renz (Bohdan Agarkov); their file builds on the alygg77 kernel above.
""", cnt=None)
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
