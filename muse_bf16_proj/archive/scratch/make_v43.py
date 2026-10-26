# v43 = v40 (src/sub40d9_tmpl.py) + "mke" candidates: mk with linked per-lane escape records (A-register patch, no
# warp-wide escape loop) for m = 16 / 32. Usage: python3 scratch/make_v43.py; python3 src/mk.py src/sub43_tmpl.py sub_v43.py
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out_name = sys.argv[1] if len(sys.argv) > 1 else 'src/sub43_tmpl.py'
s = open(root + 'src/sub40d9_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v40"', 'load_inline("muse_proj_v43"').replace('(v40).', '(v43).')
# _run: "mke" = mk kernel with linked escape records (abl bit 1024)
old = '    else:\n        ext.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4] if len(ch) > 4 else 3, base, 0, 0, st["nodbg"])\n'
assert s.count(old) == 1
s = s.replace(old, '    elif ch[0] == "mke":\n'
              '        ext.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 1024, st["nodbg"])\n' + old)
old = '                elif ch[0] == "mk":\n'
assert s.count(old) == 1
s = s.replace(old, '                elif ch[0] == "mke":\n'
              '                    try:\n'
              '                        st["plans"][key] = plan_mk_linked(Sl, KB, ch[2], ch[3], r_, c_, h_).to(dev)\n'
              '                    except AssertionError as e:\n'
              '                        print(f"[tune] {name} {ch} skipped: {e}", flush=True)\n' + old)
PLAN = '''def records_linked(cta, w, n, rows, cols, hb, G, NW, lane_elem):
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


'''
anchor = 'def plan_cg(S, KB, CL, rows, cols, hb, lb):'
assert s.count(anchor) == 1
s = s.replace(anchor, PLAN + anchor)
MKE = {
    ("qkv_gate", 16): [(16, 4, 3, 3), (16, 4, 3, 4)],
    ("qkv_gate", 32): [(32, 4, 3, 3), (32, 4, 3, 4)],
    ("pooler", 16): [(16, 4, 2, 3)],
    ("pooler", 32): [(32, 4, 2, 3), (32, 4, 2, 4)],
    ("unpooler", 16): [(16, 4, 1, 3), (16, 4, 1, 4)],
    ("unpooler", 32): [(32, 4, 1, 3), (32, 4, 1, 4)],
    ("o", 16): [(16, 4, 1, 3), (16, 4, 1, 4)],
    ("o", 32): [(32, 4, 1, 3), (32, 4, 1, 4)],
}
for (layer, b), lst in MKE.items():
    key = f'    ("{layer}", {b}): ['
    assert s.count(key) == 1, key
    i = s.index(key) + len(key)
    s = s[:i] + ", ".join(f'("mke", {a}, {c}, {d}, {e})' for a, c, d, e in lst) + ", " + s[i:]
open(root + out_name, 'w').write(s)
print("wrote", out_name)
