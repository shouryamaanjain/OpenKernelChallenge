# v53s candidate = v52 + the smallm rd options (src/rd.cu code bits 6-16, built with -DRD_SMALLM) as tuner candidates
# for o m=1/8/16/32, unpooler m=1/8 and qkv m=1/8/16. Template wiring: WR-aware rd units / escape plans (code bits
# 11-12: WR strips per CTA on separate warps), RD_SMALLM instantiations. Writes scratch/smallm_cmp/sub53_smallm_tmpl.py
# and scratch/smallm_cmp/sub_v53_smallm.py (nothing outside scratch/smallm_cmp changes).
# usage: python3 scratch/smallm_cmp/make_v53_smallm.py [cands file (default scratch/smallm_cmp/v53_smallm_cands.txt)]
import re, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
here = root + 'scratch/smallm_cmp/'
cands_file = sys.argv[1] if len(sys.argv) > 1 else here + 'v53_smallm_cands.txt'
s = open(root + 'src/sub52_tmpl.py').read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


rep('load_inline("muse_proj_v52"', 'load_inline("muse_proj_v53s"')
rep('"-DRD_ER4", "-DRD_KUC"]', '"-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM"]')
# WR-aware escape plan next to plan_rd
rep('''def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):''', '''def plan_rd_wr(S, KB, WK, CS, WR, rows, cols, hb, lb):
    """rd with WR strips per CTA on separate warps (rd_run code bits 11-12): CTA (strip // WR) * CS + rank,
    warp wk * WR + strip % WR (wk: the warp's k-range of the rank). WR = 1 is plan_rd."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    wk = torch.zeros_like(loc)
    for q in range(1, WK):
        wk += (loc >= (q * KBc) // WK).long()
    n = loc - (wk * KBc) // WK
    return _records((strip // WR) * CS + rank, wk * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)


def _rd_wr(ch):
    """WR of an rd candidate ("rd", MT, ST, WK, CS, code): 1 << ((code >> 11) & 3)."""
    return 1 << ((ch[5] >> 11) & 3) if len(ch) > 5 else 1


def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):''')
# rd units / plans keyed by WR too; dispatch uses the same key
rep('''                elif ch[0] == "rd":
                    WK_, CS_ = ch[3], ch[4]
                    KU_ = KB // CS_ // WK_
                    assert KU_ * CS_ * WK_ == KB
                    uk = f"{name}_rdu_{WK_}_{CS_}" + ("_s" if sliced else "")
                    if uk not in st:
                        st[uk] = comp["units"][:Sl].view(Sl, CS_, WK_, KU_, 1536).permute(3, 0, 1, 2, 4).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                    if len(ch) > 5 and ch[5] and uk + "_d9" not in st:
                        st[uk + "_d9"] = units_d9(st[uk])
                    st["plans"][key] = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only''',
    '''                elif ch[0] == "rd":
                    WK_, CS_, WR_ = ch[3], ch[4], _rd_wr(ch)
                    KU_ = KB // CS_ // WK_
                    assert KU_ * CS_ * WK_ == KB and Sl % WR_ == 0
                    uk = f"{name}_rdu_{WK_}_{CS_}" + (f"_w{WR_}" if WR_ > 1 else "") + ("_s" if sliced else "")
                    if uk not in st:   # stream order [KU][CTA (strip // WR) CS + rank][warp wk WR + wr][1536]
                        st[uk] = comp["units"][:Sl].view(Sl // WR_, WR_, CS_, WK_, KU_, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                    if len(ch) > 5 and ch[5] and uk + "_d9" not in st:
                        st[uk + "_d9"] = units_d9(st[uk])
                    st["plans"][key] = plan_rd_wr(Sl, KB, WK_, CS_, WR_, r_, c_, h_, l_)[:, :, 0].contiguous().to(dev)   # RD_ER4: word0 only''')
rep('''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}" + ("_s" if sliced else "") + ("_d9" if d9 else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
    '''        wr_ = _rd_wr(ch)
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}" + (f"_w{wr_}" if wr_ > 1 else "") + ("_s" if sliced else "") + ("_d9" if d9 else "")],
                   x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')
PIN = open(cands_file).read()
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + PIN + s[j:]
open(here + 'sub53_smallm_tmpl.py', 'w').write(s)
for name in re.findall(r'@@([A-Z0-9_]+)_CU@@', s):
    s = s.replace(f'@@{name}_CU@@', open(root + f'src/{name.lower()}.cu').read())
assert s.startswith('# okc: problem=muse_bf16_proj\n')
open(here + 'sub_v53_smallm.py', 'w').write(s)
print('wrote scratch/smallm_cmp/sub53_smallm_tmpl.py and sub_v53_smallm.py', len(s))
