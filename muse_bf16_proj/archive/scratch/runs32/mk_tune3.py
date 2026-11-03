# Tuner round 3: when round 2's two best candidates are within CLOSE us, re-time the round-2 top 3 at 1001 interleaved
# reps and pick from that (prepare() uses ~80 of its 300 s on the H200; near-tied twins are common, so the pick is often
# decided by noise of the 301-rep round). The [tune] line gets a " | 3rd: ..." field.
#   python3 scratch/runs32/mk_tune3.py <src.py> <dst.py> <module>
import re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
old = '''        if len(top) > 1:
            ts2 = _time([gs[i] for i in top], reps=301)
            best = ok[top[min(range(len(top)), key=lambda j: ts2[j])]]
            fin = " | 2nd: " + " ".join(f"{ts2[j] * 1e3:.2f}" for j in range(len(top)))
        else:'''
new = '''        if len(top) > 1:
            ts2 = _time([gs[i] for i in top], reps=301)
            best = ok[top[min(range(len(top)), key=lambda j: ts2[j])]]
            fin = " | 2nd: " + " ".join(f"{ts2[j] * 1e3:.2f}" for j in range(len(top)))
            o2 = sorted(range(len(top)), key=lambda j: ts2[j])
            if len(o2) > 1 and (ts2[o2[1]] - ts2[o2[0]]) * 1e3 < 0.15:   # close call: round 3 on the round-2 top 3
                t3i = [top[j] for j in o2[:3]]
                ts3 = _time([gs[i] for i in t3i], reps=1001)
                best = ok[t3i[min(range(len(t3i)), key=lambda j: ts3[j])]]
                fin += " | 3rd: " + " ".join(f"{ts3[j] * 1e3:.2f}" for j in range(len(t3i)))   # times of the round-2 order
        else:'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
