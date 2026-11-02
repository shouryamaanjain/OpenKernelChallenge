"""v389 = v388 + VEW (knob _VEW, default 1): the T <= 32 pooler's 12-bit escapes corrected inside the MMA accumulators
(muse_bf16_proj's VE scheme ported to wgemmc): prepare packs, per (CTA, consumer warp), up to 32 records (row block | row in
the warp's 16-row slice | k ; bf16 pair (w_true, -v_decoded)); the consumer warps load them before the PDL wait, gather
each record's x column after it (into shared memory), and at every row-block segment end (after wgmma wait 0, before the
flush) run one mma.sync m16n8k16 per 8 records x n8 token tile into the same FP32 accumulators (adds w x - v x exactly).
Records beyond 32 per CTA-warp stay on the side warp's red.add path.
usage: python dev/build_v389.py SRC(v388) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("""const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + BBYTES;""", """const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig, const uint32_t* __restrict__ ver0, const uint32_t* __restrict__ ver1, const int* __restrict__ vecnt) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + BBYTES;""")
# consumer prologue: records pre-wait, x columns post-wait
_kc = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
_o = """PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];"""
_i = s.index(_o, _kc)
s = s[:_i] + """const bool ve = vecnt != nullptr;
int vcnt = 0, vcur = 0;
uint32_t vr0 = 0u, vr1 = 0u;
__nv_bfloat16* xg = (__nv_bfloat16*)(fl + fl_bytes<TN>());
if (ve) {
vcnt = __ldg(vecnt + blockIdx.x * 8 + warp);
if (lane < vcnt) { vr0 = __ldg(ver0 + (blockIdx.x * 8 + warp) * 32 + lane); vr1 = __ldg(ver1 + (blockIdx.x * 8 + warp) * 32 + lane); }
}
PDL_WAIT();
if (ve && lane < vcnt) {
const int kk = (int)(vr0 & 0xFFFFu);
__nv_bfloat16* xr = xg + (warp * 32 + lane) * TN;
#pragma unroll
for (int t = 0; t < TN; t++) xr[t] = t < T ? x[(size_t)t * K + kk] : __float2bfloat16(0.f);
}
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""" + s[_i + len(_o):]
_o2 = """int i = 0;
auto run = [&](int ua, int ub) {
for (int u = ua; u < ub;) {
const int rb = u / KC;"""
_i2 = s.index(_o2, _kc)
s = s[:_i2] + """auto ve_apply = [&](int rbv) {
if (!ve) return;
__syncwarp();
while (vcur < vcnt) {
if ((int)(__shfl_sync(0xffffffffu, vr0, vcur) >> 20) != rbv) break;
int n = 1;
while (n < 8 && vcur + n < vcnt && (int)(__shfl_sync(0xffffffffu, vr0, vcur + n) >> 20) == rbv) n++;
const int g = lane >> 2, t = lane & 3, ia = (vcur + t) & 31, ib = (vcur + t + 4) & 31;
const uint32_t ra0 = __shfl_sync(0xffffffffu, vr0, ia), ra1 = __shfl_sync(0xffffffffu, vr1, ia);
const uint32_t rb0 = __shfl_sync(0xffffffffu, vr0, ib), rb1 = __shfl_sync(0xffffffffu, vr1, ib);
const bool va = t < n, vb = t + 4 < n;
const int rowa = (int)((ra0 >> 16) & 15), rowb = (int)((rb0 >> 16) & 15);
uint4 a;
a.x = (va && rowa == g) ? ra1 : 0u; a.y = (va && rowa == g + 8) ? ra1 : 0u;
a.z = (vb && rowb == g) ? rb1 : 0u; a.w = (vb && rowb == g + 8) ? rb1 : 0u;
#pragma unroll
for (int j = 0; j < TN / 8; j++) {
uint32_t b0v = 0u, b1v = 0u;
if (va) { const uint32_t xv = *reinterpret_cast<const unsigned short*>(xg + (warp * 32 + ia) * TN + 8 * j + g); b0v = xv | (xv << 16); }
if (vb) { const uint32_t xv = *reinterpret_cast<const unsigned short*>(xg + (warp * 32 + ib) * TN + 8 * j + g); b1v = xv | (xv << 16); }
mma16816(&d[j * 4], a, b0v, b1v);
}
vcur += n;
}
};
""" + s[_i2:]
_o3 = """if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);"""
_i3 = s.index(_o3, _kc)
s = s[:_i3] + """if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
ve_apply(rb);
flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);""" + s[_i3 + len(_o3):]
# launcher + host
rep("""float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemmc_kernel<TN, S, MS>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}""", """float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs, const uint32_t* v0 = nullptr,
const uint32_t* v1 = nullptr, const int* vc = nullptr) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 8 * 32 * TN * 2 + 1024;
auto k = wgemmc_kernel<TN, S, MS>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, v0, v1, vc);
}""")
rep("""void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig) {
const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();""",
    """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor ver0, torch::Tensor ver1, torch::Tensor vecnt) {
const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
const uint32_t* v0 = vecnt.numel() ? (const uint32_t*)ver0.data_ptr<int>() : nullptr;
const uint32_t* v1 = vecnt.numel() ? (const uint32_t*)ver1.data_ptr<int>() : nullptr;
const int* vc = vecnt.numel() ? vecnt.data_ptr<int>() : nullptr;""")
_h = s.index("void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,\nint64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor ver0")
_e = s.index("\n}\n", _h)
body = s[_h:_e]
body2 = body.replace("eo, es, xr, rs);", "eo, es, xr, rs, v0, v1, vc);")
assert body2.count("v0, v1, vc);") == 9, body2.count("v0, v1, vc);")
s = s[:_h] + body2 + s[_e:]
rep("void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);",
    "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor ver0, torch::Tensor ver1, torch::Tensor vecnt);")
rep('_ext = load_inline("muse_layer_v384", ', '_ext = load_inline("muse_layer_v389", ')
# python: record builder, applied to pr_c
rep("def _ct_decompress(ct, N, K):", '''def _ve_records(ct, N, K, G=132):
    tiles, esc_off, esc = ct
    dev = tiles.device
    RB, KC = N // 128, K // 64
    U = RB * KC
    n = int(esc_off[-1].item())
    e = esc[:n]
    grow, gk = e[:, 0].long(), e[:, 1].long()
    unit = (grow // 128) * KC + gk // 64
    starts = torch.tensor([(U * b) // G for b in range(G + 1)], device=dev)
    cta = torch.searchsorted(starts, unit, right=True) - 1
    cw = cta * 8 + (grow % 128) // 16
    order = torch.argsort(cw * (U + 1) + unit, stable=True)
    e, grow, gk, unit, cw = e[order], grow[order], gk[order], unit[order], cw[order]
    cnt = torch.bincount(cw, minlength=G * 8)
    first = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(n, device=dev) - first[cw]
    keep = rank < 32
    wbf = e[:, 2].view(torch.float32).to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    vbf = (-e[:, 3].view(torch.float32)).to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    r0 = ((grow // 128) << 20) | ((grow % 16) << 16) | gk
    r1 = (vbf << 16) | wbf
    v0 = torch.zeros(G * 8, 32, dtype=torch.int64, device=dev)
    v1 = torch.zeros(G * 8, 32, dtype=torch.int64, device=dev)
    v0[cw[keep], rank[keep]] = r0[keep]
    v1[cw[keep], rank[keep]] = r1[keep]
    to32 = lambda t: torch.where(t >= 2**31, t - 2**32, t).to(torch.int32).contiguous()
    vc = torch.clamp(cnt, max=32).to(torch.int32).contiguous()
    left = e[~keep]
    lu = unit[~keep]
    lo = torch.argsort(lu, stable=True)
    left, lu = left[lo], lu[lo]
    lcnt = torch.bincount(lu, minlength=U)
    loff = torch.cat([torch.zeros(1, device=dev, dtype=torch.int64), torch.cumsum(lcnt, 0)]).to(torch.int32).contiguous()
    lesc = left.contiguous() if left.shape[0] else torch.zeros(1, 4, device=dev, dtype=torch.int32)
    return (tiles, loff, lesc), (to32(v0), to32(v1), vc)

def _ct_decompress(ct, N, K):''')
rep('        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),\n',
    '        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),\n')
rep("""    st["nozi"] = torch.zeros(0, device=dev, dtype=torch.int32)\n""",
    """    st["nozi"] = torch.zeros(0, device=dev, dtype=torch.int32)
    st["pr_c_ve"], st["pr_ve"] = _ve_records(st["pr_c"], D_EXPERT + 2 * N_EXPERTS, HIDDEN)
    st["no_ve"] = (st["nozi"], st["nozi"], st["nozi"])\n""")
# call sites
rep("""            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0],
                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"])""",
    """            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0],
                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"], *st["no_ve"])""")
rep("""            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])""",
    """            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"], *st["no_ve"])""")
rep("""        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])""",
    """        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"], *st["no_ve"])""")
_p = s.index("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
_pe = s.index("\n", s.index("rfl[:1] if ert else st[\"nozi\"])", _p))
call = s[_p:_pe]
assert call.endswith('rfl[:1] if ert else st["nozi"])'), call[-60:]
call2 = call.replace('ext.wgemmc(*st["pr_c"],', 'ext.wgemmc(*(st["pr_c_ve"] if (_VEW and not ert) else st["pr_c"]),')
call2 = call2[:-1] + ', *(st["pr_ve"] if (_VEW and not ert) else st["no_ve"]))'
s = s[:_p] + call2 + s[_pe:]
rep("_QWQ = int(os.environ.get(\"MUSE_QWQ\", \"17\"))   # v388: 16 < T <= 32 qkv on wq (3-CTA K-split clusters) from this T\n",
    "_QWQ = int(os.environ.get(\"MUSE_QWQ\", \"17\"))   # v388: 16 < T <= 32 qkv on wq (3-CTA K-split clusters) from this T\n"
    "_VEW = int(os.environ.get(\"MUSE_VEW\", \"1\"))   # v389: pooler escapes corrected in the MMA accumulators (VE)\n")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
