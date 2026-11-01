# Build <dst> = <src: sub_v120.py> + PP (rd code bit 54 -> OPT 26): for ST == 1 the x fragments ping-pong between two
# register slots across an explicitly 2-unit unrolled KUC loop (compile-time parity): the MMAs read the current slot, the
# next unit's x lands in the other one, so take_x's 8 register copies per unit disappear; with the 2-deep cp.async ring
# (CP == 2) the ring slot of the current / next unit is the same compile-time parity (no n % CP address math).
# probe mode (default): [diag] lines base vs PP / PP+LEAN twins (exact, same plans, out of CANDS);
# --cands: the twins go into CANDS instead (scored build, no hook).
#   python3 scratch/runs31/mk_probe_pp.py scratch/runs31/sub_v120.py scratch/runs31/probe_pp.py muse_proj_pp
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
CANDS_MODE = '--cands' in sys.argv
src = open(SRC).read()
PPB, LN = 1 << 54, 1 << 53
a = src.index('namespace rd {')
b = src.index('}  // namespace rd', a)
rd = src[a:b]


def sub1(old, new, cnt=1):
    global rd
    assert rd.count(old) == cnt, (rd.count(old), old[:120])
    rd = rd.replace(old, new)


sub1('''  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !AB_NOX;''',
     '''  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !AB_NOX;
  // code bit 54 (OPT 67108864, PP): x fragments ping-pong between two register slots over a 2-unit unrolled loop
  constexpr bool PP = (OPT & 67108864) && ST == 1 && XJ == 0 && !NE && KUC > 0 && KUC % 2 == 0 && (CP == 0 || CP == 2) &&
                      !F11 && !EH && !MINI && !MWX && !AB_NOX;''')
sub1('''  uint4 xv[XJ ? 1 : ST][MT][2];''', '''  uint4 xv[XJ ? 1 : (PP ? 2 : ST)][MT][2];''')
sub1('''  auto load = [&](int slot, int n) {''', '''  auto load = [&](int slot, int n, int xslot = -1) {''')
sub1('''    if (!XJ) loadx(slot, n);
  };''', '''    if (!XJ) loadx(xslot >= 0 ? xslot : slot, n);
  };''')
sub1('''  auto load_n = [&](int slot) {''', '''  auto load_n = [&](int slot, int xslot = -1) {''')
# load_n's x loads (the second occurrence of the line; the first is loadx's)
old_x = '''      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);'''
assert rd.count(old_x) == 2
i_ = rd.rindex(old_x)
rd = rd[:i_] + '''      xv[xslot >= 0 ? xslot : slot][i][0] = ldx(q); xv[xslot >= 0 ? xslot : slot][i][1] = ldx(q + 8);''' + rd[i_ + len(old_x):]
# issue_w / issue_wn: optional compile-time ring slot
sub1('''  auto issue_w = [&](int n) {''', '''  auto issue_w = [&](int n, int dslot = -1) {''')
sub1('''  auto issue_wn = [&](int n) {''', '''  auto issue_wn = [&](int n, int dslot = -1) {''')
old_d = '''      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * SLB + lane * 16;'''
assert rd.count(old_d) == 2
rd = rd.replace(old_d, '''      const uint32_t d = ring + ((dslot >= 0 ? dslot : n % (CP > 0 ? CP : 1)) * RT + r) * SLB + lane * 16;''')
sub1('''  auto step = [&](const int s, const int n) {''', '''  auto step = [&](const int s, const int n, const int xp = 0) {''')
sub1('''        const int xs_ = XS_ * s;''', '''        const int xs_ = PP ? xp : XS_ * s;''')
sub1('''        const uint32_t sb = ring + ((n % CP) * RT + r) * SLB + lane * 16;''',
     '''        const uint32_t sb = ring + (((PP && CP == 2) ? xp : n % CP) * RT + r) * SLB + lane * 16;''')
sub1('''      if (n + CP < nu) { if constexpr (LEAN) issue_wn(n + CP); else issue_w(n + CP); }''',
     '''      if (n + CP < nu) { if constexpr (LEAN) issue_wn(n + CP, PP ? xp : -1); else issue_w(n + CP, PP ? xp : -1); }''')
old_l = '''      if (n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }'''
assert rd.count(old_l) == 2
rd = rd.replace(old_l, '''      if (n + ST < nu) { if constexpr (LEAN) load_n(s, PP ? (xp ^ 1) : -1); else load(s, n + ST, PP ? (xp ^ 1) : -1); }''')
sub1('''    if constexpr (UN2) {
      if (!mw) {''', '''    if constexpr (PP) {
      if (!mw) {
#pragma unroll 1
        for (int n0 = 0; n0 < KUC; n0 += 2) {
          step(0, n0, 0); if constexpr (VEE) { if (n0 == 0) ve_pass(); }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
          step(0, n0 + 1, 1);
        }
      }
    } else if constexpr (UN2) {
      if (!mw) {''')
src = src[:a] + rd + src[b:]
src = src.replace('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 53) & 1) << 30) |',
                  '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 54) & 1) << 26) | (int)(((c >> 53) & 1) << 30) |', 1)
assert '((c >> 54) & 1) << 26' in src

BASES = {('pooler', 1): ('rd', 1, 1, 16, 1, 274886296293), ('pooler', 8): ('rd', 1, 1, 16, 1, 274886297829),
         ('qkv_gate', 1): ('rd', 1, 1, 16, 1, 274890489973), ('qkv_gate', 8): ('rd', 1, 1, 16, 1, 8389349),
         ('o', 1): ('rd', 1, 2, 8, 1, 274890490085), ('o', 8): ('rd', 1, 2, 8, 1, 274890490085),
         ('unpooler', 1): ('rd', 1, 2, 8, 4, 274890489957), ('unpooler', 8): ('rd', 1, 2, 8, 4, 274890489957),
         ('pooler', 16): ('rd', 2, 2, 8, 1, 8804691345521), ('qkv_gate', 16): ('rd', 2, 1, 4, 4, 274886345827),
         ('o', 16): ('rd', 2, 4, 4, 1, 274886299745)}
TW = (PPB, PPB | LN)
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe = []
for c in sorted(set(BASES.values())):
    b_ = have.get((tuple(str(v) for v in c[1:5]), c[5]))
    assert b_, ('no RDX for', c)
    for bit in TW:
        e_ = f'RDX({b_[0]}, {b_[1]}, {b_[2]}, {b_[3]}, {b_[4]}, {c[5] | bit})'
        if e_ not in newe:
            newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)

if CANDS_MODE:
    k = src.index("\nCANDS = {")
    e = src.index("\n}\n", k)
    cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
    for (layer, m), base in BASES.items():
        for bit in TW:
            tw = base[:5] + (base[5] | bit,)
            if tw not in cd[(layer, m)]:
                cd[(layer, m)] = list(cd[(layer, m)]) + [tw]
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
else:
    HOOK = r'''
PP_DIAG = ''' + repr(sorted((k[0], k[1], v) for k, v in BASES.items())) + r'''


def _pp_diag(st, weights):
    """[diag] H200: same-run time of an rd candidate vs its LEAN / PP / PP+LEAN twins."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in PP_DIAG:
        try:
            N, K = weights[layer].shape
            sliced = layer == "unpooler" and m <= 8
            n = 1024 if sliced else N
            lk = layer + ("_s" if sliced else "")
            chs = [base] + [base[:5] + (base[5] | b,) for b in (''' + str(LN) + ''', ''' + str(PPB) + ''', ''' + str(PPB | LN) + r''')]
            for c in chs[1:]:
                st["plans"][(lk, c)] = st["plans"][(lk, base)]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in chs]
            for c, o in zip(chs, outs):
                _run(st, layer, c, x, o)
            torch.cuda.synchronize()
            ex = all(torch.equal(outs[0], o) for o in outs[1:])
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=401)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | LEAN {(ts[1] - ts[0]) * 1e3:+.2f} | PP {(ts[2] - ts[0]) * 1e3:+.2f} | "
                  f"PP+LEAN {(ts[3] - ts[0]) * 1e3:+.2f} | exact {ex} | pick {pk}", flush=True)
            del gs
        except Exception as e_:
            print(f"[diag] {layer} m={m} failed: {str(e_)[:160]}", flush=True)

'''
    i = src.index('\ndef prepare(')
    src = src[:i] + '\n' + HOOK + src[i:]
    old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
    assert src.count(old) == 1
    src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _pp_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX', len(newe), 'cands mode' if CANDS_MODE else 'probe mode')
