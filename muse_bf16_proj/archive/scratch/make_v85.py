# v85 = v84 + r8 VE (OB bit 3: post-loop exact escape correction for the swapped-operand r8 kernel; plan_r8_ve)
# usage: python3 scratch/make_v85.py <out_tmpl> <cands_file>
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v84.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('''    ehb = hb[rows, cols].long()
    return dict(units=d9(units), base=base, rows=rows, cols=cols, hb=ehb, S8=S8, KH=KH)''',
'''    ehb = hb[rows, cols].long()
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
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()''')
rep('''                          st["plans"][key] = plan_r8(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"]).to(dev)''',
'''                          if (ch[2] >> 3) & 1:   # VE records
                              st["plans"][key] = plan_r8_ve(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"], c8["lb"]).to(dev)
                          else:
                              st["plans"][key] = plan_r8(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"]).to(dev)''')
s = s.replace('Dense projections with losslessly compressed weights (v84)', 'Dense projections with losslessly compressed weights (v85)')
open(root + out, 'w').write(s)
print("v85: r8 VE")
