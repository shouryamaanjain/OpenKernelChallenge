# Build <dst> = <src: sub_v129.py> + PEEL (rd code bit 57 -> OPT bit 26; KUC > 0, CP == 0): the KUC unit loop runs the
# first KUC - ST units with unconditional next-unit loads (step(s, n, true): the n + ST < nu predicate folds away) and
# the last ST units after it (no loads). The predicated prefetch made ptxas copy the NE / slot registers every unit
# (24-31 IMAD.MOV + 2 ISETP per 2 units in the qkv m=1 LEAN+UN2 loop); unconditional loads let it rename instead.
# Twins: PEEL of the recent H200 rd picks and PEEL of their ALN+ROT twins. To stay under 1 MB (and the compile budget),
# never-picked UN2 / LEAN twins (seen >= 2 times by the H200 tuner, never chosen) leave CANDS and unreferenced RDX
# entries leave RD_XLIST.
#   python3 scratch/runs31/mk_sub_v130.py scratch/runs31/sub_v129.py scratch/runs31/sub_v130.py muse_proj_v130 <prune.json>
import re, sys, ast, json
SRC, DST, MOD, PRUNE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
src = open(SRC).read()
PL, AL, RO = 1 << 57, 1 << 55, 1 << 56


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


a = src.index('namespace rd {')
b = src.index('}  // namespace rd', a)
rd = src[a:b]


def rsub(old, new, cnt=1):
    global rd
    assert rd.count(old) == cnt, (rd.count(old), old[:120])
    rd = rd.replace(old, new)


rsub('''  constexpr bool ROT = ALN && (OPT & 134217728);''',
     '''  constexpr bool ROT = ALN && (OPT & 134217728);
  // code bit 57 (OPT 67108864, PEEL): unconditional next-unit loads in the KUC loop, the last ST units peeled after it
  constexpr bool PEEL = (OPT & 67108864) && KUC > 0 && CP == 0 && KUC >= ST;''')
rsub('''  auto step = [&](const int s, const int n) {''', '''  auto step = [&](const int s, const int n, const bool full = false) {''')
rsub('''      if (n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }''',
     '''      if (full || n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }''', 2)
rsub('''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (UN2) {''',
     '''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (PEEL) {
      if (!mw) {
#pragma unroll 2
        for (int n0 = 0; n0 < KUC - ST; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s, true); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
#pragma unroll
        for (int s = 0; s < ST; s++) { step(s, KUC - ST + s); if constexpr (VEE) { if (KUC - ST + s == 0) ve_pass(); } }
        if constexpr (KUC == ST) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
      }
    } else if constexpr (UN2) {''')
src = src[:a] + rd + src[b:]
sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 56) & 1) << 27) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 57) & 1) << 26) | (int)(((c >> 56) & 1) << 27) |')

# CANDS: prune, then PEEL twins
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
pr = {tuple([k.split('|')[0], int(k.split('|')[1])]): [tuple(c) for c in v] for k, v in json.load(open(PRUNE)).items()}
npr = 0
for key, pl in pr.items():
    keep = [c for c in cd[key] if c not in pl]
    npr += len(cd[key]) - len(keep)
    cd[key] = keep


def peelable(code):
    return ((code >> 5) & 1) and ((code >> 3) & 3) == 0 and (code & 1) and not (code >> 21) & 1


twins = {}
for key, cands in cd.items():
    for c in cands:
        if c[0] != 'rd' or len(c) < 6 or c[5] & PL:
            continue
        if (c[5] & AL) and (c[5] & RO) and peelable(c[5]):      # ALN+ROT twin -> + PEEL
            twins.setdefault(key, []).append(c)
            base = c[:5] + (c[5] & ~(AL | RO),)                 # its plain pick -> + PEEL
            if base in cands and peelable(base[5]):
                twins[key].append(base)
newc = 0
for key, bl in twins.items():
    for c in bl:
        tw = c[:5] + (c[5] | PL,)
        if tw not in cd[key]:
            cd[key] = list(cd[key]) + [tw]
            newc += 1
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]

# RD_XLIST: drop entries no remaining rd candidate uses (any kuc), add the PEEL twins' entries
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
need = {(c[1], c[2], c[3], c[4], c[5]) for v in cd.values() for c in v if c[0] == 'rd' and len(c) > 5}
kept, dropped, seen = [], 0, set()
for e in ents:
    t = tuple(int(v) for v in e)
    if (t[0], t[1], t[2], t[3], t[5]) in need:
        if t not in seen:
            kept.append(t); seen.add(t)
    else:
        dropped += 1
have = {(t[0], t[1], t[2], t[3], t[5]): t for t in kept}
for v in cd.values():
    for c in v:
        if c[0] == 'rd' and len(c) > 5 and c[5] & PL:
            bt = have.get((c[1], c[2], c[3], c[4], c[5] & ~PL))
            assert bt, ('no RDX for the PEEL twin base', c)
            t = bt[:5] + (c[5],)
            if t not in seen:
                kept.append(t); seen.add(t)
missing = [n for n in need if n not in {(t[0], t[1], t[2], t[3], t[5]) for t in kept}]
src = src.replace(xl.group(0), '#define RD_XLIST ' + ' '.join(f'RDX({t[0]}, {t[1]}, {t[2]}, {t[3]}, {t[4]}, {t[5]})' for t in kept), 1)
print('pruned cands', npr, 'PEEL twins', newc, 'RDX kept', len(kept), 'dropped', dropped, 'needed-but-not-in-XLIST (other lists)', len(missing))

mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes')
