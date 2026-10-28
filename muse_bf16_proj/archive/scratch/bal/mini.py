# host side of rd MINI (code bit 35): 128 CTAs x (16-row strip + 2 escape-free mini rows) for N = 18 x CTAs (qkv 2304)
import torch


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


def pack_mw(w, compress_bf16, WK=16, rec=None):
    """rd MW (code bit 36): main units of the permuted main rows (standard stream [KU][G WK][1536], + VE records after
    unit 0 when rec is given (VEI)) followed by the mini units [G][2][K / 1024][1536]: lane l of unit u holds row k
    1024 u + 32 l + j, j < 32 as [low bytes j 0..15][low bytes j 16..31][32 nibbles, byte i = nib(2i) | nib(2i+1) << 4]."""
    pk = pack_mini(w, compress_bf16)
    G, KB = pk["G"], pk["KB"]
    N, K = w.shape
    KU = KB // WK
    st = pk["units"].view(G, 1, 1, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, G * WK, 1536)
    if rec is not None:
        main = torch.cat([torch.cat([st[0], rec.to(st.device)], dim=1).flatten(), st[1:].flatten()])
    else:
        main = st.flatten()
    perm = pk["perm"].long()
    wm = w[perm[N - 2 * G:].to(w.device)].contiguous()                  # [2 G][K] mini rows, escape-free
    u = wm.view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    code = ((hb >> 7) << 3) | ((hb & 0x7F) - pk["base"])
    NU = K // 1024
    lbv = lb.view(2 * G, NU, 32, 32)                                     # [row][unit][lane][j]
    cdv = code.view(2 * G, NU, 32, 16, 2)
    nib = (cdv[..., 0] | (cdv[..., 1] << 4))                             # [row][unit][lane][16 bytes]
    parts = torch.stack([lbv[..., :16], lbv[..., 16:], nib], dim=2)      # [row][unit][3][lane][16]
    mini = parts.to(torch.uint8).contiguous().flatten()
    return dict(stream=torch.cat([main, mini.to(main.device)]).contiguous(), pk=pk, G=G, KB=KB)
