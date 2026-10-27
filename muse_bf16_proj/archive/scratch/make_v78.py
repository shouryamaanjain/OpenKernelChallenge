# v78 = v77 + VE escape handling for 12-bit rd (code bit 23: no escape code in the steps; after the loop one mma.sync per
# 8 escapes adds x (w - v) from per-warp records rho | k << 4 | hb << 14 | low << 22, see src/rd.cu VE).
# usage: python3 scratch/make_v78.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v78.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v77.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
VE_PY = '''

def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):
    """VE escape records for rd (code bit 23): per (CTA, warp) as plan_rd, record = row % 16 | k << 4 | hb << 14 |
    low << 22 with k within the warp's k range; [G * NW, ESR] int32, -1 sentinels."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "VE: warp k range above 1024"
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, "VE: too many escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()

'''
rep('\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):', VE_PY + '\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):')
rep('''                      pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                      assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                      st["plans"][key] = pr_[:, :16].contiguous().to(dev)''',
'''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records
                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_).to(dev)
                      else:
                          pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                          assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                          st["plans"][key] = pr_[:, :16].contiguous().to(dev)''')
s = s.replace('Dense projections with losslessly compressed weights (v77)', 'Dense projections with losslessly compressed weights (v78)')
open(root + out, 'w').write(s)
print("v78: VE rd candidates")
