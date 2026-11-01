# Build scratch/runs31/probe_fun.py = sub_v119d + FUN (rd code bit 51 -> OPT bit 28): the KUC unit loop fully unrolled
# (compile-time unit indices: the per-unit prefetch predicates, address math, x-fragment register copies and the loop
# control fold away; ~86 -> fewer instructions per unit). The stress probe (H200 c3c3c36023234141) showed the small-m rd
# loops are ALU / latency-sensitive (+1 op per weight costs up to 1.4 us), so removing work may pay. [diag] lines: base vs
# FUN twin (same plans, exactness checked) for the current rd picks; the twins stay out of CANDS.
#   python3 scratch/runs31/mk_probe_fun.py
import re
SRC, DST, MOD = 'scratch/runs31/sub_v119d.py', 'scratch/runs31/probe_fun.py', 'muse_proj_fun2'
src = open(SRC).read()
FB = 1 << 51
U2 = 1 << 52


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 43) & 1) << 29) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 52) & 1) << 25) | (int)(((c >> 51) & 1) << 28) | (int)(((c >> 43) & 1) << 29) |')
sub1('''  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)''',
     '''  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)
  // code bit 51 (OPT 268435456, FUN): the KUC unit loop fully unrolled (main warps), compile-time unit indices
  constexpr bool FUN = (OPT & 268435456) && KUC > 0;
  // code bit 52 (OPT 33554432, UN2): the KUC unit loop unrolled by 2 (main warps)
  constexpr bool UN2 = (OPT & 33554432) && KUC > 0 && !FUN && (KUC / ST) % 2 == 0;''')
sub1('''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
    for (int n0 = 0; n0 < (mw ? 0 : KUC); n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
  } else {''',
     '''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (FUN) {
      if (!mw) {
#pragma unroll
        for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
      }
    } else if constexpr (UN2) {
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
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe = []
for c in sorted(set(BASES.values())):
    b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
    assert b, ('no RDX for', c)
    for bit in (FB, U2):
        e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | bit})'
        if e_ not in newe:
            newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)

HOOK = r'''
FUN_DIAG = ''' + repr(sorted((k[0], k[1], v) for k, v in BASES.items())) + r'''


def _fun_diag(st, weights):
    """[diag] H200: same-run time of an rd candidate vs its FUN twin (fully unrolled unit loop)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in FUN_DIAG:
        try:
            N, K = weights[layer].shape
            sliced = layer == "unpooler" and m <= 8
            n = 1024 if sliced else N
            lk = layer + ("_s" if sliced else "")
            chs = [base, base[:5] + (base[5] | ''' + str(FB) + r''',), base[:5] + (base[5] | ''' + str(U2) + r''',)]
            for c in chs[1:]:
                st["plans"][(lk, c)] = st["plans"][(lk, base)]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in chs]
            for c, o in zip(chs, outs):
                _run(st, layer, c, x, o)
            torch.cuda.synchronize()
            ex = torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=401)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | FUN {ts[1] * 1e3:.2f} ({(ts[1] - ts[0]) * 1e3:+.2f}) | UN2 {ts[2] * 1e3:.2f} ({(ts[2] - ts[0]) * 1e3:+.2f}) | exact {ex} | pick {pk}", flush=True)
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
        _fun_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX', len(newe))
