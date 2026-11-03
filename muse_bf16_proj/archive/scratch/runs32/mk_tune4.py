# Tuner incumbent margin (on a build that already has mk_tune3's round 3): per bucket the historically most frequent H200
# pick (scratch/runs32/incumbents.py, from the v14x runs' [tune] lines) is kept unless the tuner's choice beats it by at
# least MARGIN us in the last round that timed both (new twins must win clearly; near-ties go to the judge-proven route).
# The [tune] line gets " | inc" when the incumbent was kept over a faster-by-noise pick.
#   python3 scratch/runs32/mk_tune4.py <src.py> <dst.py> <module> [margin_us]
import re, sys
SRC, DST, MOD = sys.argv[1:4]
MARGIN = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10
s = open(SRC).read()
inc = open('scratch/runs32/incumbents.py').read().strip()
old = '''                fin += " | 3rd: " + " ".join(f"{ts3[j] * 1e3:.2f}" for j in range(len(t3i)))   # times of the round-2 order
        else:'''
new = '''                fin += " | 3rd: " + " ".join(f"{ts3[j] * 1e3:.2f}" for j in range(len(t3i)))   # times of the round-2 order
                tfin = {ok[i]: t for i, t in zip(t3i, ts3)}
            else:
                tfin = {ok[top[j]]: ts2[j] for j in range(len(top))}
            inc_ = INCUMBENT.get((layer, b))
            if inc_ is not None and inc_ != best and inc_ in tfin and best in tfin and (tfin[inc_] - tfin[best]) * 1e3 < TUNE_MARGIN:
                best, fin = inc_, fin + " | inc"   # near-tie: keep the judge-proven route
        else:'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
anchor = '\ndef prepare('
i = s.index(anchor)
s = s[:i] + '\n\n# tuner incumbent margin (scratch/runs32/mk_tune4.py): bucket -> most frequent H200 pick of the v14x runs\n' + inc + f'\nTUNE_MARGIN = {MARGIN}\n' + s[i:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; incumbent margin', MARGIN, 'us')
