"""v387 = v384 + CTP (in-register escape patching for the 12-bit CT tiles, used by the T <= 32 pooler wgemmc):
each tile's 128-B header carries base | nrec | 8 per-warp lane masks | up to 22 records (warp, lane, s, j, half, exact bf16);
ct_decode checks its lane bit (one shared load) and patches the decoded A-fragment half on the rare hit, so the side
warp's per-token red.add escape corrections (0.6 / 1.1 / 2.1 us at T 8 / 16 / 32) only remain for overflow records.
usage: python dev/build_v387.py SRC(v384) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("""A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
}
}""", """A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
}
const uint32_t mw = *(const uint32_t*)(tile + CT_DATA + 8 + w * 4);
if ((mw >> lane) & 1u) {
const int nr = *(const int*)(tile + CT_DATA + 4);
for (int i = 0; i < nr; i++) {
const uint32_t rc = *(const uint32_t*)(tile + CT_DATA + 40 + 4 * i);
if ((rc >> 21) != (uint32_t)(w * 32 + lane)) continue;
const int sj = (int)((rc >> 17) & 15), hs = (int)((rc >> 16) & 1) * 16;
const uint32_t keep = hs ? 0x0000FFFFu : 0xFFFF0000u, put = (rc & 0xFFFFu) << hs;
#pragma unroll
for (int q = 0; q < 16; q++)
if (q == sj) A[q >> 2][q & 3] = (A[q >> 2][q & 3] & keep) | put;
}
}
}""")
old_py = """    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
    bad = (~ok).nonzero()
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]
    grow = (tile // KC) * 128 + r
    gk = (tile % KC) * 64 + c
    wv = w.float()[grow, gk]
    vv = torch.exp2((2 * base[tile] - 127).float())
    esc = torch.stack([grow.to(torch.int32), gk.to(torch.int32), wv.view(torch.int32), vv.view(torch.int32)], 1).contiguous()
    cnt = torch.bincount(tile, minlength=nt)"""
new_py = """    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    bad = (~ok).nonzero()
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]
    # v387: up to 22 escapes per tile patched in registers (record: warp 3 | lane 5 | s 2 | j 2 | half 1 | bf16 16)
    cnt0 = torch.bincount(tile, minlength=nt)
    first = torch.cumsum(cnt0, 0) - cnt0
    rank = torch.arange(tile.numel(), device=dev) - first[tile]
    pat = rank < 22
    wq_, rr_ = r // 16, r % 16
    g_, jr_ = rr_ % 8, rr_ // 8
    s_, cc_ = c // 16, c % 16
    jc_, t_, h_ = cc_ // 8, (cc_ % 8) // 2, cc_ % 2
    lane_, j_ = 4 * g_ + t_, 2 * jc_ + jr_
    bits = u[tile, r, c].to(torch.int64)
    rec = (wq_.to(torch.int64) << 26) | (lane_.to(torch.int64) << 21) | (s_.to(torch.int64) << 19) | (j_.to(torch.int64) << 17) | (h_.to(torch.int64) << 16) | bits
    rec = torch.where(rec >= 2**31, rec - 2**32, rec).to(torch.int32)
    pt, pr = tile[pat], rank[pat]
    hdr[pt, 10 + pr] = rec[pat]
    hdr[:, 1] = torch.clamp(cnt0, max=22).to(torch.int32)
    mask = torch.zeros(nt, 8, device=dev, dtype=torch.int64)
    for li in range(32):
        hit = (torch.zeros(nt, 8, device=dev, dtype=torch.int64).index_put_((pt, wq_[pat]), ((lane_[pat] == li).to(torch.int64)), accumulate=True) > 0)
        mask |= hit.to(torch.int64) << li
    hdr[:, 2:10] = torch.where(mask >= 2**31, mask - 2**32, mask).to(torch.int32)
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
    keep_ = ~pat
    tile, r, c = tile[keep_], r[keep_], c[keep_]
    grow = (tile // KC) * 128 + r
    gk = (tile % KC) * 64 + c
    wv = w.float()[grow, gk]
    vv = torch.exp2((2 * base[tile] - 127).float())
    esc = torch.stack([grow.to(torch.int32), gk.to(torch.int32), wv.view(torch.int32), vv.view(torch.int32)], 1).contiguous()
    cnt = torch.bincount(tile, minlength=nt)"""
rep(old_py, new_py)
rep('_ext = load_inline("muse_layer_v384", ', '_ext = load_inline("muse_layer_v387", ')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
