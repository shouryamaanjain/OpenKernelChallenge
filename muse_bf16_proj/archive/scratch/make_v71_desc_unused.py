# v71 = v70 + rd deferred escapes (code bit 28: the loop multiplies the window-clamped value of an escaped weight and
# the owning lanes add x w - x d after the loop; records [warp][16][2]: n | row << 8 | k << 12, d << 16 | w).
# usage: python3 scratch/make_v71.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v71.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v70.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):', '''def plan_rd_def(S, KB, WK, CS, rows, cols, hb, lb, base, WR=1):
    """rd deferred escapes (code bit 28): [G * NW, 16, 2] int32 per warp, sorted by unit: word0 = n | row in strip << 8 |
    k in unit << 12, word1 = d bits << 16 | w bits (d: the decoded value, w: the true one; both share the low byte)."""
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
    w0 = n | ((rows % 16) << 8) | ((cols % 64) << 12)
    w1 = (((((hb & 0x80) | base) << 8) | lb) << 16) | ((hb << 8) | lb)
    order = torch.argsort(gid * 4096 + n)
    gid, w0, w1 = gid[order], w0[order], w1[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 16, f"rd deferred escapes: {int(counts.max())} records in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    tab = torch.zeros((G * NW, 16, 2), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = w0
    tab[gid, pos, 1] = w1
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):''')
rep('''                    pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                    st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp''',
'''                    if ((ch[5] if len(ch) > 5 else 0) >> 28) & 1:   # deferred escapes
                        try:
                            st["plans"][key] = plan_rd_def(Sl, KB, WK_, CS_, r_, c_, h_, l_, comp["base"], WR_).to(dev)
                        except AssertionError as e:
                            print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                        continue
                    pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                    st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp''')
s = s.replace('Dense projections with losslessly compressed weights (v70)', 'Dense projections with losslessly compressed weights (v71)')
open(root + out, 'w').write(s)
print("v71: rd deferred escapes")
