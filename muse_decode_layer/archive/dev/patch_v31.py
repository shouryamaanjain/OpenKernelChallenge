"""sub_v31 = sub_v30 + 1 KB-aligned tile stride + escapes without a per-tile patch loop: an escaped value decodes to the
power of two 2^(2 base - 127) (code 0, low byte 0) and the exact correction (w - v) x is added with fp32 red.add by
the consumer threads right after the dependency wait (overlapping the first tiles' DRAM latency)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v30.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v31.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:120])
    s = s.replace(old, new)


s = s.replace('"muse_layer_v30"', '"muse_layer_v31"').replace('"muse_layer_v30_attn"', '"muse_layer_v31_attn"').replace('"muse_layer_v30_moe"', '"muse_layer_v31_moe"')
sub1("constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312;",
     "constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;")
sub1("wpk + (size_t)(u0 + i) * CT_BYTES", "wpk + (size_t)(u0 + i) * CT_GSTRIDE", 2)
sub1("wpk + (size_t)u * CT_BYTES", "wpk + (size_t)u * CT_GSTRIDE")
# decode: no patch loop
i0 = s.index("    const uint32_t me = (uint32_t)(w | (lane << 3));\n    for (int r = 0; r < hd.y; r++) {")
i1 = s.index("template <int TN, int S>\n__global__ void __launch_bounds__(288, 1)\nwgemmc_kernel(")
s = s[:i0] + "}\n" + s[i1:]
sub1("    const int2 hd = *(const int2*)(tile + CT_DATA);\n    const uint32_t b4 = (uint32_t)hd.x * 0x01010101u;",
     "    const uint32_t b4 = *(const uint32_t*)(tile + CT_DATA) * 0x01010101u;")
# kernel params: escape list + raw x
sub1("""wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {""",
     """wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x) {""")
sub1("""    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    uint32_t A0[4][4], A1[4][4];""", """    const int e0 = esc_off[u0], e1 = esc_off[u1];
    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    // escapes of this CTA's tiles: out[t][row] += (w - v) x[t][k] (v = the decoded stand-in), exact products
    for (int e = e0 + tid; e < e1; e += 256) {
        const int4 r = esc[e];
        const int row = r.x, k = r.y;
        const float wv = __int_as_float(r.z), vv = __int_as_float(r.w);
        float* o; int ld, r2;
        if (row < N0) { o = out0; ld = N0; r2 = row; } else { o = out1; ld = N1; r2 = (row - N0) % N1; }
        const float dv = wv - vv;
        float xv[TN];
        #pragma unroll
        for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;
        #pragma unroll
        for (int t = 0; t < TN; t++)
            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    }
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    uint32_t A0[4][4], A1[4][4];""")
sub1("""static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew) {""", """static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {""")
sub1("""    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
}
void wgemmc(""", """    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);
}
void wgemmc(""")
sub1("""void wgemmc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
            int64_t prew) {""", """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    const __nv_bfloat16* xr = (const __nv_bfloat16*)x.data_ptr();""")
for tn in (8, 16, 24, 32):
    old = f"wgemmc_launch<{tn}, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"
    sub1(old, old.replace("(int)prew);", "(int)prew, eo, es, xr);"))
sub1("void wgemmc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n",
     "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n")

# ---- python compressor: escapes -> code 0, low byte 0; separate escape list; tiles padded to 13312 B
i0 = s.index("# 12-bit lossless weight tiles for wgemmc")
i1 = s.index("\n\ndef _residual_coefficients(gate):")
s = s[:i0] + r'''# 12-bit lossless weight tiles for wgemmc. Tile = 128 rows x 64 k (wgemm unit order). Warp w (8) owns rows 16 w ..;
# lane (g = lane >> 2, t = lane & 3) holds per k-step s the wgmma A fragment: reg j, half h -> row 16 w + g + 8 (j & 1),
# k = 16 s + 2 t + 8 (j >> 1) + h. Per value: low byte verbatim + 4-bit code (sign << 3 | exp[7:1] - base), per-tile
# base. Layout [warp 8][chunk 3][lane 32][16 B] (chunks: low bytes of k-steps 0-1, 2-3, code words of k-steps 0-3;
# code byte b = code(j = b >> 1, h = b & 1) | code(j = 2 + (b >> 1), h = b & 1) << 4), then a 128 B header (base),
# padded to 13312 B. Escapes (exp[7:1] outside [base, base + 7]): code 0 + low byte 0, i.e. the stand-in
# v = 2^(2 base - 127); the kernel adds (w - v) x from the escape list (row, k, w, v as fp32 bits), grouped by tile.
CT_DATA = 12288
CT_BYTES = CT_DATA + 128
CT_GSTRIDE = 13312


def _ct_lane_index(dev):
    w = torch.arange(8, device=dev).view(8, 1, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 32, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 1, 2)
    g, t = lane // 4, lane % 4
    row = 16 * w + g + 8 * (j % 2) + 0 * s + 0 * h
    col = 16 * s + 2 * t + 8 * (j // 2) + h + 0 * w
    return row.expand(8, 32, 4, 4, 2), col.expand(8, 32, 4, 4, 2)


def _ct_compress(w):
    """W [N, K] bf16 -> (tiles uint8 [N/128 * K/64, CT_GSTRIDE], esc_off int32 [ntiles + 1], esc int32 [n, 4])."""
    N, K = w.shape
    assert N % 128 == 0 and K % 64 == 0
    dev = w.device
    RB, KC = N // 128, K // 64
    nt = RB * KC
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(RB, 128, KC, 64).permute(0, 2, 1, 3).reshape(nt, 128, 64)
    hb, lb = u >> 8, u & 0xFF
    e7, sg = hb & 0x7F, hb >> 7
    hist = torch.zeros(nt, 136, device=dev, dtype=torch.int32)
    hist.scatter_add_(1, e7.view(nt, -1).long(), torch.ones_like(e7.view(nt, -1)))
    csum = torch.cat([torch.zeros(nt, 1, device=dev, dtype=torch.int32), hist.cumsum(1)], 1)
    win = csum[:, 8:129] - csum[:, 0:121]
    base = win.argmax(1).to(torch.int32)
    off = e7 - base.view(nt, 1, 1)
    ok = (off >= 0) & (off <= 7)
    code = torch.where(ok, (sg << 3) | off, torch.zeros_like(off))
    lbs = torch.where(ok, lb, torch.zeros_like(lb))
    row, col = _ct_lane_index(dev)
    low = lbs[:, row, col].reshape(nt, 8, 32, 32)
    cdt = code[:, row, col]
    cw = (cdt[:, :, :, :, 0:2, :] | (cdt[:, :, :, :, 2:4, :] << 4)).reshape(nt, 8, 32, 16)
    data = torch.stack([low[..., :16], low[..., 16:], cw], dim=2).to(torch.uint8).reshape(nt, CT_DATA)
    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
    # escapes, grouped by tile (wgemm unit order)
    bad = (~ok).nonzero()                                      # [m, 3]: tile, r, c (tile-local)
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]
    grow = (tile // KC) * 128 + r
    gk = (tile % KC) * 64 + c
    wv = w.float()[grow, gk]
    vv = torch.exp2((2 * base[tile] - 127).float())
    esc = torch.stack([grow.to(torch.int32), gk.to(torch.int32), wv.view(torch.int32), vv.view(torch.int32)], 1).contiguous()
    cnt = torch.bincount(tile, minlength=nt)
    esc_off = torch.cat([torch.zeros(1, device=dev, dtype=torch.int64), torch.cumsum(cnt, 0)]).to(torch.int32).contiguous()
    # check: decoded stand-ins + corrections reproduce W exactly
    dec = _ct_decompress(tiles, N, K).to(torch.int32) & 0xFFFF
    ref = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    assert torch.equal(dec[ok.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K)], ref[ok.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K)]), "12-bit tiles"
    assert torch.equal((dec.to(torch.int16).view(torch.bfloat16).float()[grow, gk]), vv), "escape stand-ins"
    return tiles, esc_off, (esc if esc.shape[0] else torch.zeros(1, 4, device=dev, dtype=torch.int32))


def _ct_decompress(ct, N, K):
    """Reference decoder (torch): tiles -> int16 view of the decoded W [N, K] (escapes give their stand-ins)."""
    dev = ct.device
    RB, KC = N // 128, K // 64
    nt = RB * KC
    data = ct[:, :CT_DATA].reshape(nt, 8, 3, 32, 16).to(torch.int32)
    base = ct[:, CT_DATA:CT_DATA + 4].contiguous().view(torch.int32).view(nt)
    low = torch.cat([data[:, :, 0], data[:, :, 1]], dim=-1).reshape(nt, 8, 32, 4, 4, 2)
    cw = data[:, :, 2].reshape(nt, 8, 32, 4, 2, 2)
    code = torch.cat([cw & 15, cw >> 4], dim=4)
    hb = ((code >> 3) << 7) | ((code & 7) + base.view(nt, 1, 1, 1, 1, 1))
    val = (hb << 8) | low
    row, col = _ct_lane_index(dev)
    out = torch.zeros(nt, 128, 64, device=dev, dtype=torch.int32)
    out[:, row, col] = val
    return out.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K).to(torch.int16)''' + s[i1:]
sub1('''        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),
        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "unpooler_c": _ct_compress(weights["unpooler"].contiguous()),''', '''        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),
        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "unpooler_c": _ct_compress(weights["unpooler"].contiguous()),''')
sub1('''        ext.wgemmc(st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 8)''',
     '''        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 8)''')
sub1('''        ext.wgemmc(st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 8)''',
     '''        ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 8)''')
sub1('''        ext.wgemmc(st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)''',
     '''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)''')
sub1('''        ext.wgemmc(st["unpooler_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''',
     '''        ext.wgemmc(*st["unpooler_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''')
open(OUT, "w").write(s)
print("wrote", OUT)
