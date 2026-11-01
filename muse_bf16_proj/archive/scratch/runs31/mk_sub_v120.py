# Build scratch/runs31/sub_v120.py (scored candidate) = sub_v119d + UN2 (rd code bit 52 -> OPT 25: the KUC unit loop unrolled by 2) +
# LEAN (code bit 53 -> OPT 30: the loop's next-unit W / x loads use running pointers advanced by one step stride per
# unit instead of 64-bit n * sstride index math). The H200 small-m rd loops are issue / ALU-sensitive (stress probes):
# fewer instructions per unit should pay. [diag] lines: base vs UN2 / LEAN / UN2+LEAN twins (exact, same plans), the
# twins stay out of CANDS.
#   python3 scratch/runs31/mk_probe_lean.py
import re
SRC, DST, MOD = 'scratch/runs31/sub_v119d.py', 'scratch/runs31/sub_v120.py', 'muse_proj_v120'
src = open(SRC).read()
U2, LN = 1 << 52, 1 << 53


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 43) & 1) << 29) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 53) & 1) << 30) | (int)(((c >> 52) & 1) << 25) | (int)(((c >> 43) & 1) << 29) |')
sub1('''  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)''',
     '''  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)
  // code bit 52 (OPT 33554432, UN2): the KUC unit loop unrolled by 2 (main warps)
  constexpr bool UN2 = (OPT & 33554432) && KUC > 0 && (KUC / ST) % 2 == 0;
  // code bit 53 (OPT 1073741824, LEAN): the loop's next-unit loads from running pointers (d9 units, XJ == 0)
  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !AB_NOX;''')
# running pointers (after the x base pointer) and the loop-only load lambdas (after issue_w / load)
sub1('''  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;''',
     '''  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  // LEAN: the next unit the loop loads (W: CP > 0 ? CP : ST ahead, x: ST ahead), advanced one step stride per unit
  const uint8_t* wrn = wl + (size_t)(CP > 0 ? CP : ST) * sstride;
  const __nv_bfloat16* xrn = xl + (size_t)ST * 64;''')
sub1('''    if (!XJ) loadx(slot, n);
  };''',
     '''    if (!XJ) loadx(slot, n);
  };
  auto issue_wn = [&](int n) {   // LEAN: the loop's next cp.async unit (n >= CP) from the running pointer
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = wrn + r * UB;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * SLB + lane * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
    }
    wrn += sstride;
  };
  auto load_n = [&](int slot) {   // LEAN: the loop's next register unit (CP == 0) and x fragments from running pointers
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = wrn + r * UB;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);
      }
      wrn += sstride;
    }
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = xrn + trow[i];
      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
    }
    xrn += 64;
  };''')
sub1('''      if (n + CP < nu) issue_w(n + CP);      // the slot was read into registers above''',
     '''      if (n + CP < nu) { if constexpr (LEAN) issue_wn(n + CP); else issue_w(n + CP); }   // the slot was read into registers above''')
src = src.replace('''      if (n + ST < nu) load(s, n + ST);''', '''      if (n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }''')
assert src.count('if constexpr (LEAN) load_n(s); else load(s, n + ST);') == 2
# UN2 loop
sub1('''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
    for (int n0 = 0; n0 < (mw ? 0 : KUC); n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
  } else {''',
     '''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (UN2) {
      if (!mw) {
#pragma unroll 2
        for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
      }
    } else {
#pragma unroll 1
    for (int n0 = 0; n0 < (mw ? 0 : KUC); n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
    }
  } else {''')

BASES = {('pooler', 1): ('rd', 1, 1, 16, 1, 274886296293), ('pooler', 8): ('rd', 1, 1, 16, 1, 274886297829),
         ('qkv_gate', 1): ('rd', 1, 1, 16, 1, 274890489973), ('qkv_gate', 8): ('rd', 1, 1, 16, 1, 8389349),
         ('o', 1): ('rd', 1, 2, 8, 1, 274890490085), ('o', 8): ('rd', 1, 2, 8, 1, 274890490085),
         ('unpooler', 1): ('rd', 1, 2, 8, 4, 274890489957), ('unpooler', 8): ('rd', 1, 2, 8, 4, 274890489957),
         ('pooler', 16): ('rd', 2, 2, 8, 1, 8804691345521), ('qkv_gate', 16): ('rd', 2, 1, 4, 4, 274886345827),
         ('o', 16): ('rd', 2, 4, 4, 1, 274886299745)}
TW = (U2, LN, U2 | LN)
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe = []
for c in sorted(set(BASES.values())):
    b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
    assert b, ('no RDX for', c)
    for bit in TW:
        e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | bit})'
        if e_ not in newe:
            newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)

import ast
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
n_add = 0
for (layer, m), base in BASES.items():
    assert base in cd[(layer, m)], (layer, m, base)
    for bit in TW:
        tw = base[:5] + (base[5] | bit,)
        if tw not in cd[(layer, m)]:
            cd[(layer, m)] = list(cd[(layer, m)]) + [tw]
            n_add += 1
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
print('twins in CANDS', n_add)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX', len(newe))
