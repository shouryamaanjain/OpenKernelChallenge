"""v367 = v363 + IESC: the 12-bit tiles' escapes go inline into the tile header (word 1: per consumer warp 4-bit counts,
words 2 + 3 w .. : up to 3 escapes of warp w's rows, packed bf16 | col << 16 | row << 22); the consumers patch the exact
bf16 into their decoded A registers before the MMA, so the side warp's escape loop (T scalar red.adds per escape) only
handles overflow (normally none). Kernel change is format-compatible (word 1 = 0 -> no patch). Knob _IESC (1 = pooler +
router tiles inline; MUSE_IESC_AB=1 also keeps a plain copy for an in-job A/B).
usage: python3 dev/build_v367.py sub_v363.py sub_v367.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


# kernel: consumer patch after ct_decode
rp("""        ct_decode(tp, warp, lane, A);
""", """        ct_decode(tp, warp, lane, A);
        {   // v367: inline escapes of this warp's rows (header word 1: 4-bit count per warp, slots 2 + 3 w ..)
            const uint32_t hc = (*(const uint32_t*)(tp + CT_DATA + 4) >> (4 * warp)) & 15u;
            if (hc) {
                const uint32_t* ev = (const uint32_t*)(tp + CT_DATA + 8) + 3 * warp;
                for (uint32_t q = 0; q < hc; q++) {
                    const uint32_t e = ev[q];
                    const int row = (e >> 22) & 127, col = (e >> 16) & 63;
                    const int rr = row & 15, cc = col & 15;
                    if (lane == 4 * (rr & 7) + ((cc & 7) >> 1)) {
                        const int sj = col >> 4, jj = 2 * (cc >> 3) + (rr >> 3);
                        const uint32_t bf = e & 0xFFFFu;
                        #pragma unroll
                        for (int s2 = 0; s2 < 4; s2++)
                            #pragma unroll
                            for (int j2 = 0; j2 < 4; j2++)
                                if (s2 == sj && j2 == jj) A[s2][j2] = (cc & 1) ? ((A[s2][j2] & 0xFFFFu) | (bf << 16)) : ((A[s2][j2] & 0xFFFF0000u) | bf);
                    }
                }
            }
        }
""")
# host: inline packing option in _ct_compress
rp('''def _ct_compress(w):
    """W [N, K] bf16 -> (tiles uint8 [N/128 * K/64, CT_GSTRIDE], esc_off int32 [ntiles + 1], esc int32 [n, 4])."""''',
   '''def _ct_compress(w, inline=False):
    """W [N, K] bf16 -> (tiles uint8 [N/128 * K/64, CT_GSTRIDE], esc_off int32 [ntiles + 1], esc int32 [n, 4]).
    v367 inline: up to 3 escapes per (tile, consumer warp) live in the tile header (consumers patch them); esc keeps the rest."""''')
rp("""    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
    bad = (~ok).nonzero()                                      # [m, 3]: tile, r, c (tile-local)
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]
""", """    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    bad = (~ok).nonzero()                                      # [m, 3]: tile, r, c (tile-local)
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]
    if inline and tile.numel():   # v367: rank within (tile, warp = r // 16) -> slots 2 + 3 w + rank for rank < 3
        key = tile * 8 + (r // 16)
        ko = torch.argsort(key, stable=True)
        tile, r, c, key = tile[ko], r[ko], c[ko], key[ko]
        first = torch.ones_like(key, dtype=torch.bool)
        first[1:] = key[1:] != key[:-1]
        idx = torch.arange(key.numel(), device=dev)
        start = torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), 0).values
        rank = idx - start
        keep = rank < 3
        bits = u[tile, r, c].to(torch.int64)
        ev = (bits | (c.to(torch.int64) << 16) | (r.to(torch.int64) << 22)).to(torch.int32)
        kt, kw, kr = tile[keep], (r[keep] // 16), rank[keep]
        hdr[kt, 2 + 3 * kw + kr] = ev[keep]
        cntw = torch.zeros(nt, 8, device=dev, dtype=torch.int64)
        cntw.index_put_((kt, kw), torch.ones_like(kt, dtype=torch.int64), accumulate=True)
        hdr[:, 1] = (cntw << (4 * torch.arange(8, device=dev, dtype=torch.int64))).sum(1).to(torch.int32)
        tile, r, c = tile[~keep], r[~keep], c[~keep]
        order = torch.argsort(tile, stable=True)
        tile, r, c = tile[order], r[order], c[order]
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
""")
rp("""        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),""",
   """        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous(), inline=bool(_IESC)),
        "pr_c0": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()) if os.environ.get("MUSE_IESC_AB") else None,""")
rp("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
   """        ext.wgemmc(*(st["pr_c"] if (_IESC or st.get("pr_c0") is None) else st["pr_c0"]), h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))', '_IESC = int(os.environ.get("MUSE_IESC", "1"))   # v367: inline escapes in the pooler + router 12-bit tiles\n_YTOK = int(os.environ.get("MUSE_YTOK", "1"))')
open(out, "w").write(s)
print("wrote", out, len(s))
