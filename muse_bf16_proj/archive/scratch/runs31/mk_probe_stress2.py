# Build scratch/runs31/probe_stress.py = sub_v119d + an ALU-headroom probe for a denser weight format: rd code bits 49 / 50
# (-> OPT bits 26 / 27, diagnostic) add STRESS = 8 / 16 / 24 extra ALU ops (SHF, LOP3, IADD, PRMT chains of the unit's
# own words, folded into the decoded high byte through a runtime zero) per 8 decoded weights, i.e. +1 / +2 / +3 ops per
# weight on top of d9's ~1.1. A mixed 11/12-bit format (~11.3 bits, -6% bytes) needs ~+1.5..2.5 ops per weight; the
# [diag] lines say how much of that the H200 small-m rd picks can absorb at their stream rate. The twins are exact (same
# output) but stay out of CANDS: the hook times the base candidate and its twins (same plans) after the tuner.
#   python3 scratch/runs31/mk_probe_stress.py
import re
SRC, DST, MOD = 'scratch/runs31/sub_v119d.py', 'scratch/runs31/probe_stress2.py', 'muse_proj_stress2'
src = open(SRC).read()
S1, S2 = 1 << 49, 1 << 50


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


# 1. code bits 49 / 50 -> OPT bits 26 / 27
sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 43) & 1) << 29) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 49) & 1) << 26) | (int)(((c >> 50) & 1) << 27) | (int)(((c >> 43) & 1) << 29) |')
# 2. STRESS constant and the extra ALU chain in the d9 decode
sub1('''  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)''',
     '''  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)
  // code bits 49 / 50 (OPT 67108864 / 134217728, diagnostic): STRESS extra ALU ops per 8 decoded weights (result unchanged)
  // mode (OPT 26 / 27): 1 = 16 dependent ALU ops, 2 = 16 dependent IMAD (FMA pipe), 3 = 16 ALU ops in 4 independent chains
  constexpr int STRESS = ((OPT >> 26) & 1) + ((OPT >> 27) & 1) * 2;''')
sub1('''          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        } else {''',
     '''          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
          if constexpr (STRESS > 0) {   // 16 extra ops per 8 weights on this step's words, folded in through a runtime zero
            const uint32_t zm_ = base4 >> 31, c5_ = 0x5A5A5A5Au, sel_ = 0x3120u;   // base bytes < 128: zm_ == 0
            if constexpr (STRESS == 1) {   // one dependent ALU chain (SHF / LOP3 / PRMT)
              uint32_t t_ = cw[st];
#pragma unroll
              for (int i_ = 0; i_ < 16 / 4; i_++) {
                asm("shf.r.wrap.b32 %0, %0, %1, %2;" : "+r"(t_) : "r"(lg[st]), "r"(3u + (uint32_t)i_));
                asm("lop3.b32 %0, %0, %1, %2, 0x6A;" : "+r"(t_) : "r"(lg8[st]), "r"(c5_));
                asm("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(t_) : "r"(cw[st]), "r"(lg[st]));
                asm("prmt.b32 %0, %0, %1, %2;" : "+r"(t_) : "r"(lg[st]), "r"(sel_));
              }
              hg ^= t_ & zm_;
            } else if constexpr (STRESS == 2) {   // one dependent IMAD chain (FMA pipe)
              uint32_t t_ = cw[st];
#pragma unroll
              for (int i_ = 0; i_ < 16; i_++)
                asm("mad.lo.u32 %0, %0, %1, %2;" : "+r"(t_) : "r"(lg[st] | 1u), "r"(lg8[st]));
              hg ^= t_ & zm_;
            } else {   // four independent ALU chains of 4
              uint32_t t0_ = cw[st], t1_ = lg[st], t2_ = lg8[st], t3_ = cw[st] ^ lg[st];
#pragma unroll
              for (int i_ = 0; i_ < 4; i_++) {
                asm("shf.r.wrap.b32 %0, %0, %1, %2;" : "+r"(t0_) : "r"(lg[st]), "r"(3u + (uint32_t)i_));
                asm("lop3.b32 %0, %0, %1, %2, 0x6A;" : "+r"(t1_) : "r"(lg8[st]), "r"(c5_));
                asm("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(t2_) : "r"(cw[st]), "r"(lg[st]));
                asm("prmt.b32 %0, %0, %1, %2;" : "+r"(t3_) : "r"(lg[st]), "r"(sel_));
              }
              hg ^= ((t0_ ^ t1_) ^ (t2_ ^ t3_)) & zm_;
            }
          }
        } else {''')

# 3. instantiations of the twins (same KUC as the base entry)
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
    for bit in (S1, S2, S1 | S2):
        e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | bit})'
        if e_ not in newe:
            newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)

# 4. [diag] hook after the tuner: base vs +8 / +16 / +24 ALU ops per 8 weights, exactness of the twins
HOOK = r'''
STRESS_DIAG = ''' + repr(sorted((k[0], k[1], v) for k, v in BASES.items())) + r'''


def _stress_diag(st, weights):
    """[diag] H200: same-run time of an rd candidate vs its STRESS twins (+8 / +16 / +24 ALU ops per 8 weights)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in STRESS_DIAG:
        try:
            N, K = weights[layer].shape
            sliced = layer == "unpooler" and m <= 8
            n = 1024 if sliced else N
            lk = layer + ("_s" if sliced else "")
            chs = [base] + [base[:5] + (base[5] | b,) for b in (''' + str(S1) + ''', ''' + str(S2) + ''', ''' + str(S1 | S2) + r''')]
            for c in chs[1:]:
                st["plans"][(lk, c)] = st["plans"][(lk, base)]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in chs]
            for c, o in zip(chs, outs):
                _run(st, layer, c, x, o)
            torch.cuda.synchronize()
            ex = all(torch.equal(outs[0], o) for o in outs[1:])
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=301)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | depALU16 {ts[1] * 1e3:.2f} ({(ts[1] - ts[0]) * 1e3:+.2f}) | depIMAD16 "
                  f"{ts[2] * 1e3:.2f} ({(ts[2] - ts[0]) * 1e3:+.2f}) | indALU16 {ts[3] * 1e3:.2f} ({(ts[3] - ts[0]) * 1e3:+.2f}) | exact {ex} | pick {pk}", flush=True)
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
        _stress_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX', len(newe))
