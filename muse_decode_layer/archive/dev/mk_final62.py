"""final62 builder: sub_f62br.py (= final61b + UZP + OFK non-ring strip + M8LF + M8BR knobs) with chosen defaults and the
timing-only M8NR switch removed. usage: python3 dev/mk_final62.py OUT UZP=0|1 M8LF=0|1 M8BR=0|1"""
import sys
out = sys.argv[1]
kv = dict(a.split("=", 1) for a in sys.argv[2:])
s = open("sub_f62br.py").read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


# drop the timing-only no-reduction switch
rep("""int bred;
int nored;
""", """int bred;
""")
rep("""p.nored = (int)((grid >> 59) & 0x1);
""", "")
rep("""if ((lane & 15) == 0 && !dry && !p.nored) {""", """if ((lane & 15) == 0 && !dry) {""")
rep("""} else if (!p.nored) {
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {""", """} else {
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {""")
rep(""" | (_M8NR << 59)""", "")
rep("""_M8NR = int(os.environ.get("MUSE_M8NR", "0"))   # TIMING-ONLY bound: skip moe8's z reductions (wrong results)
""", "")
assert "nored" not in s and "_M8NR" not in s
for k, pre in (("UZP", '_UZP = int(os.environ.get("MUSE_UZP", "'), ("M8LF", '_M8LF = int(os.environ.get("MUSE_M8LF", "'),
               ("M8BR", '_M8BR = int(os.environ.get("MUSE_M8BR", "')):
    v = kv[k]
    i = s.index(pre) + len(pre); j = s.index('"', i)
    s = s[:i] + v + s[j:]
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes", kv)
