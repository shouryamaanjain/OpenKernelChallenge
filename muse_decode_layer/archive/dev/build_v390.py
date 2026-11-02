"""v390 = v388 + VE2 (knob _VE2, default 1): 12-bit CT tile escapes corrected per stage inside the MMA without any global
load: each tile's 128-B header carries base | 8 x 4-bit per-warp record counts | up to 15 records (2 words: row in the
warp's 16-row slice + k column ; bf16 pair (w_true, -v_decoded)), grouped by warp. A warp with records in the stage
(warp-uniform test) runs one mma.sync m16n8k16 per 8 records and n8 token tile into a side FP32 accumulator, A from the
header, B = the record's x read from the stage's own swizzled x tile; the side accumulator joins d at the segment end
(after wgmma wait 0, before the flush). Overflow escapes (> 15 per warp or per tile) stay on the side warp's red.add path.
usage: python dev/build_v390.py SRC(v388) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


_kc = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
# side accumulator next to d
_o = """float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
int nf = 0;"""
_i = s.index(_o, _kc)
s = s[:_i] + """float d[TN / 2], dc[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) { d[j] = 0.f; dc[j] = 0.f; }
int nf = 0;""" + s[_i + len(_o):]
# per-stage correction right after ct_decode (B tile of this stage is resident)
_o2 = """ct_decode(tp, warp, lane, A);
const uint32_t b0 = smem_u32(tp + CT_SLOT);"""
_i2 = s.index(_o2, _kc)
s = s[:_i2] + """ct_decode(tp, warp, lane, A);
const uint32_t b0 = smem_u32(tp + CT_SLOT);
if (_VE2_ON) {
const uint32_t cw = *(const uint32_t*)(tp + CT_DATA + 4);
const int nm = (int)((cw >> (4 * warp)) & 15u);
if (nm) {
int pre = 0;
#pragma unroll
for (int w2 = 0; w2 < 8; w2++) pre += w2 < warp ? (int)((cw >> (4 * w2)) & 15u) : 0;
const int g = lane >> 2, t = lane & 3;
const unsigned char* xt = tp + CT_SLOT;
for (int r0 = 0; r0 < nm; r0 += 8) {
const int ia = r0 + t, ib = r0 + t + 4;
const bool va = ia < nm, vb = ib < nm;
const uint32_t wa0 = va ? *(const uint32_t*)(tp + CT_DATA + 8 + 8 * (pre + ia)) : 0u, wa1 = va ? *(const uint32_t*)(tp + CT_DATA + 12 + 8 * (pre + ia)) : 0u;
const uint32_t wb0 = vb ? *(const uint32_t*)(tp + CT_DATA + 8 + 8 * (pre + ib)) : 0u, wb1 = vb ? *(const uint32_t*)(tp + CT_DATA + 12 + 8 * (pre + ib)) : 0u;
const int rowa = (int)((wa0 >> 8) & 15u), rowb = (int)((wb0 >> 8) & 15u), ca = (int)(wa0 & 63u), cb = (int)(wb0 & 63u);
uint4 a;
a.x = (va && rowa == g) ? wa1 : 0u; a.y = (va && rowa == g + 8) ? wa1 : 0u;
a.z = (vb && rowb == g) ? wb1 : 0u; a.w = (vb && rowb == g + 8) ? wb1 : 0u;
#pragma unroll
for (int j = 0; j < TN / 8; j++) {
const int tok = 8 * j + g;
uint32_t bx = 0u, by = 0u;
if (va) { const uint32_t xv = *(const unsigned short*)(xt + tok * 128 + ((((ca >> 3) ^ (tok & 7)) << 4) | ((ca & 7) << 1))); bx = xv | (xv << 16); }
if (vb) { const uint32_t xv = *(const unsigned short*)(xt + tok * 128 + ((((cb >> 3) ^ (tok & 7)) << 4) | ((cb & 7) << 1))); by = xv | (xv << 16); }
mma16816(&dc[j * 4], a, bx, by);
}
}
}
}""" + s[_i2 + len(_o2):]
# segment end: fold the side accumulator in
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
if (_VE2_ON) {
#pragma unroll
for (int j = 0; j < TN / 2; j++) { d[j] += dc[j]; dc[j] = 0.f; }
}
flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);""" + s[_i3 + len(_o3):]
rep("constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;",
    "constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;\n#ifndef VE2\n#define VE2 1\n#endif\nconstexpr bool _VE2_ON = VE2;")
# python packer: per-warp header records (max 15 per warp, 15 per tile), overflow to the global escape list
old_py = """    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
    bad = (~ok).nonzero()
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]"""
new_py = """    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    bad = (~ok).nonzero()
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    wp_ = r // 16
    order = torch.argsort(tile * 8 + wp_, stable=True)
    tile, r, c, wp_ = tile[order], r[order], c[order], wp_[order]
    if _VE2:
        key = tile * 8 + wp_
        kcnt = torch.bincount(key, minlength=nt * 8)
        kfirst = torch.cumsum(kcnt, 0) - kcnt
        krank = torch.arange(tile.numel(), device=dev) - kfirst[key]
        sel = krank < 15
        wc = torch.clamp(kcnt, max=15).view(nt, 8)
        tot = torch.zeros(nt, device=dev, dtype=torch.int64)
        wc2 = torch.zeros_like(wc)
        for w8 in range(8):
            room = torch.clamp(15 - tot, min=0)
            wc2[:, w8] = torch.minimum(wc[:, w8], room)
            tot = tot + wc2[:, w8]
        sel = sel & (krank < wc2.view(-1)[key])
        pre = torch.cumsum(wc2, 1) - wc2
        slot = pre.view(-1)[key] + krank
        cnt4 = (wc2 << (4 * torch.arange(8, device=dev))).sum(1)
        hdr[:, 1] = torch.where(cnt4 >= 2**31, cnt4 - 2**32, cnt4).to(torch.int32)
        wbits = u[tile, r, c].to(torch.int64)
        vbits = (-torch.exp2((2 * base[tile] - 127).float())).to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
        w0 = ((r % 16) << 8) | c
        w1 = (vbits << 16) | wbits
        w1 = torch.where(w1 >= 2**31, w1 - 2**32, w1)
        hdr[tile[sel], 2 + 2 * slot[sel]] = w0[sel].to(torch.int32)
        hdr[tile[sel], 3 + 2 * slot[sel]] = w1[sel].to(torch.int32)
        keep2 = ~sel
        tile, r, c = tile[keep2], r[keep2], c[keep2]
        o2 = torch.argsort(tile, stable=True)
        tile, r, c = tile[o2], r[o2], c[o2]
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()"""
rep(old_py, new_py)
rep("def _ct_compress(w):", "_VE2 = 1\n\ndef _ct_compress(w):")
rep('_ext = load_inline("muse_layer_v384", ', '_ext = load_inline("muse_layer_v390", ')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
