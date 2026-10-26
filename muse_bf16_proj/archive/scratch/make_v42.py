# v42 = v40 (src/sub40d9_tmpl.py) + wq candidates (linked per-lane escapes, decode-ahead pipeline) for m = 16, 32, 128, 256.
# Usage: python3 scratch/make_v42.py [out_tmpl]   then   python3 src/mk.py src/sub42_tmpl.py sub_v42.py
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out_name = sys.argv[1] if len(sys.argv) > 1 else 'src/sub42_tmpl.py'
s = open(root + 'src/sub40d9_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v40"', 'load_inline("muse_proj_v42"').replace('(v40).', '(v42).')
assert s.count('@@RD_CU@@\n') == 1
s = s.replace('@@RD_CU@@\n', '@@RD_CU@@\n@@WQ_CU@@\n')
old = 'void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);\n'
assert s.count(old) == 1
s = s.replace(old, old + 'void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,\n'
              '            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);\n'
              'int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);\n')
old = '"rd_run", "rr_run", "rrb_run"],'
assert s.count(old) == 1
s = s.replace(old, '"rd_run", "rr_run", "rrb_run", "wq_run", "wq_maxclusters"],')
old = 'extra_ldflags=["-lcublasLt"]'
assert s.count(old) == 1
s = s.replace(old, 'extra_ldflags=["-lcublasLt", "-lcuda"]')
# _run: ("wq", NT, NWG, CL, WS, XS, DP)
old = '    sliced = layer == "unpooler" and m <= 8\n    esc = st["plans"]'
assert s.count(old) == 1
s = s.replace(old, '    if ch[0] == "wq":\n'
              '        ext.wq_run(st[f"{layer}_wqu{ch[2]}"], x, out, st["plans"][(layer, ch)], st[layer + "_KB"], st[layer + "_base"],\n'
              '                   ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], ch[6] << 16)\n'
              '        return\n' + old)
old = '                if key in st["plans"] or ch[0] in ("cublas", "dg"):\n                    continue\n'
assert s.count(old) == 1
s = s.replace(old, '                if ch[0] == "wq":\n'
              '                    assert not sliced\n'
              '                    if key not in st["plans"]:\n'
              '                        if name + "_nunits" not in st:\n'
              '                            cn = compress_nat(w)\n'
              '                            assert cn["base"] == comp["base"]\n'
              '                            st[name + "_nunits"] = cn["units"]\n'
              '                        if f"{name}_wqu{ch[2]}" not in st:\n'
              '                            st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])\n'
              '                        try:\n'
              '                            st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_).to(dev)\n'
              '                        except AssertionError as e:   # too many escapes for a warp: the tuner skips it\n'
              '                            print(f"[tune] {name} {ch} skipped: {e}", flush=True)\n'
              '                    continue\n' + old)
PLAN = '''def plan_wq(S, KB, NWG, CL, rows, cols, hb):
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
    G = (S // NCW) * CL
    gid = (rg * CL + ks) * NCW + w
    order = torch.argsort(gid * 4096 + n * 32 + lane)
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


'''
anchor = 'def plan_wg(S, KB, NWG, SPL, rows, cols, hb):'
assert s.count(anchor) == 1
s = s.replace(anchor, PLAN + anchor)
WQ = {
    ("qkv_gate", 16): [(16, 1, 3, 20, 8, 2)],
    ("qkv_gate", 32): [(32, 1, 3, 20, 8, 2)],
    ("pooler", 16): [(16, 1, 2, 16, 8, 2)],
    ("pooler", 32): [(32, 1, 2, 16, 8, 2), (32, 1, 2, 24, 8, 2)],
    ("unpooler", 16): [(16, 1, 1, 16, 8, 2)],
    ("unpooler", 32): [(32, 1, 1, 16, 8, 2)],
    ("o", 16): [(16, 1, 1, 16, 8, 2)],
    ("o", 32): [(32, 1, 1, 16, 8, 2)],
    ("qkv_gate", 128): [(128, 1, 3, 12, 7, 2)],
    ("pooler", 128): [(128, 1, 2, 8, 8, 2), (128, 1, 2, 12, 8, 2), (128, 2, 4, 6, 5, 2)],
    ("unpooler", 128): [(128, 2, 2, 9, 5, 2), (128, 2, 2, 7, 6, 2), (128, 1, 1, 16, 6, 2)],
    ("o", 128): [(128, 1, 1, 16, 6, 2), (128, 2, 2, 9, 5, 2)],
    ("qkv_gate", 256): [(128, 2, 3, 7, 5, 2)],
    ("pooler", 256): [(128, 2, 2, 9, 5, 2), (128, 2, 2, 7, 6, 2)],
    ("unpooler", 256): [(128, 2, 1, 8, 6, 2)],
    ("o", 256): [(128, 2, 1, 8, 6, 2)],
}
for (layer, b), lst in WQ.items():
    key = f'    ("{layer}", {b}): ['
    assert s.count(key) == 1, key
    i = s.index(key) + len(key)
    s = s[:i] + ", ".join(f'("wq", {a}, {c}, {d}, {e}, {f}, {g})' for a, c, d, e, f, g in lst) + ", " + s[i:]
open(root + out_name, 'w').write(s)
print("wrote", out_name)
