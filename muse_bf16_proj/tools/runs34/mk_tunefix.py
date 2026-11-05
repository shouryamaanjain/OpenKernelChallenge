# tuner fix: the judge-best incumbent always reaches the final rounds (round 2 = top 5 + incumbent, round 3 = round-2
# top 3 + incumbent), so the TUNE_MARGIN rule always compares it in the same final round. Before, an incumbent that
# ranked 6th+ in round 1 by noise was dropped (v172: unpooler m=1 incumbent 7.4 vs 7.3 in round 1 -> replaced by a
# route judged 3.81 vs 3.57 us).   python3 scratch/runs34/mk_tunefix.py <src.py> <dst.py> [module]
import re, sys
SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()
old1 = "        top = sorted(range(len(ok)), key=lambda i: ts[i])[:5]   # 2nd round: the 5 fastest (many near-tied twins)\n"
assert s.count(old1) == 1
s = s.replace(old1, old1 + "        inc0_ = INCUMBENT.get((layer, b))\n"
              "        if inc0_ in ok and ok.index(inc0_) not in top: top.append(ok.index(inc0_))   # incumbent always in the final rounds (mk_tunefix.py)\n")
old2 = "                t3i = [top[j] for j in o2[:3]]\n"
assert s.count(old2) == 1
s = s.replace(old2, old2 + "                if inc0_ in ok and ok.index(inc0_) not in t3i: t3i.append(ok.index(inc0_))\n")
if len(sys.argv) > 3:
    mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
    assert len(set(mods)) == 1
    s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{sys.argv[3]}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:j] + "; tuner fix: incumbent always in the final rounds (mk_tunefix.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()))
