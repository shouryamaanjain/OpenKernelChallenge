# Build <dst> = <src: sub_v126.py> + ALN + ROT twins (v129). ROT (rd code bit 56 -> OPT bit 27, with ALN): the nibble
# rotate of the d9 decode (SHF, ALU pipe) becomes IMAD + IMAD.HI on the FMA pipe (rot(c, 4) = hi(c 2^28) + lo(c 2^28)
# with 2^28 from a kernel parameter, so ptxas cannot turn it back into shifts): ALU ops per 8 weights 7 -> 6 (the H200
# small-m rd loops are ALU-pipe bound). Twins in CANDS are ALN + ROT only.
# ALN (rd code bit 55 -> OPT bit 28): the d9 decode's base add becomes an OR that
# folds into the mask LOP3 (hg = (cw & 0x87878787) | base4: 7 instead of 9 instructions per 8 weights, the two removed
# ones are the IMAD.IADD base adds). Valid when the 8-value exponent window starts at a multiple of 8: the host encodes
# W 2^k (k even, exact) so the window lands there, and the kernel multiplies its FP32 outputs by 2^-k (exact; bitwise
# the same result as the unscaled kernel). ALN twins of the recent H200 rd picks go into CANDS (the tuner chooses).
#   python3 scratch/runs31/mk_sub_v128.py scratch/runs31/sub_v126.py scratch/runs31/sub_v128.py muse_proj_v128
import re, sys, ast, glob
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
AL = 1 << 55
RO = 1 << 56


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


# 1. code bit 55 -> OPT bit 28
sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 53) & 1) << 30) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 56) & 1) << 27) | (int)(((c >> 55) & 1) << 28) | (int)(((c >> 53) & 1) << 30) |')
# 2. ALN flag (after LEAN)
sub1('''  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && (XJ == 0 || XJ == 2) && !AB_NOX;''',
     '''  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && (XJ == 0 || XJ == 2) && !AB_NOX;
  // code bit 55 (OPT 268435456, ALN): units of W 2^k whose exponent window starts at a multiple of 8 (host), so the d9
  // base add is an OR (one LOP3 with the mask); the FP32 outputs are multiplied by osc = 2^-k (exact)
  constexpr bool ALN = (OPT & 268435456) && D9;
  static_assert(!(OPT & 268435456) || (D9 && !F11 && !MINI && !MWX), "ALN: d9 units, plain output rows");
  // code bit 56 (OPT 134217728, ROT, with ALN): the decode's nibble rotate on the FMA pipe (IMAD + IMAD.HI by m28 = 2^28)
  constexpr bool ROT = ALN && (OPT & 134217728);''')
# 3. output scale argument
sub1('''                                                int m, int N, int K, int KB, uint32_t base4, int rs = 0) {''',
     '''                                                int m, int N, int K, int KB, uint32_t base4, int rs = 0, float osc = 1.0f, uint32_t m28 = 0x10000000u) {''')
# 4. decode
sub1('''        if (D9) {
          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        } else {''',
     '''        if constexpr (ALN) {   // base4 bytes have bits 0-2 and 7 clear: + == |
          hg = (cw[st] & 0x87878787u) | base4;
          if constexpr (ROT) {   // rot(c, 4) = hi(c m28) + lo(c m28), m28 = 2^28 (a parameter: stays IMAD)
            uint32_t lo_, ro_;
            asm("mul.lo.u32 %0, %1, %2;" : "=r"(lo_) : "r"(cw[st]), "r"(m28));
            asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(ro_) : "r"(cw[st]), "r"(m28), "r"(lo_));
            hg8 = (ro_ & 0x87878787u) | base4;
          } else {
            hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) | base4;
          }
        } else if (D9) {
          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        } else {''')
# 5. output scale at the store
sub1('''    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
''',
     '''    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if constexpr (ALN) { v.x *= osc; v.y *= osc; v.z *= osc; v.w *= osc; }   // 2^-k: exact
''')
# 6. rd_run: k in base bits 40-44, rs masked, osc passed at every launch
sub1('''  const int rs = (int)(base >> 8);   // F11: bytes per warp record block''',
     '''  const int rs = (int)((base >> 8) & 0xFFFFFF);   // F11: bytes per warp record block
  const float osc = ldexpf(1.0f, -(int)((base >> 40) & 31));   // ALN: output scale 2^-k (k in base bits 40-44)''')
sub1('''(wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; }''', '''(wp, xp, op, ep, m, N, K, (int)KB, b4, 0, 1.0f, 0x10000000u); return; }''')
sub1('''    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0);''',
     '''    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0, 1.0f, 0x10000000u);''')
sub1('''(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }''', '''(wp, xp, op, ep, m, N, K, (int)KB, b4, rs, osc, 0x10000000u); return; }''')
sub1('''    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs);''',
     '''    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs, osc, 0x10000000u);''')

# 7. host: aligned encoding (W 2^k), units / records for ALN candidates, dispatch
sub1('''def decode_units(units, base, N, K):''',
     '''def compress_bf16_al(w: torch.Tensor):
    """ALN: compress_bf16 of W 2^k, k even so that the 8-value exponent window starts at a multiple of 8 (exact)."""
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    cnt = torch.bincount(((u >> 8) & 0x7F).flatten(), minlength=128).cpu()
    base = int(torch.stack([cnt[b:b + 8].sum() for b in range(121)]).argmax())
    k = 2 * ((8 - base % 8) % 8)
    ws = (w.float() * (2.0 ** k)).to(torch.bfloat16)
    assert torch.equal(ws.float() * (2.0 ** -k), w.float()), "ALN: scaling not exact"
    c = compress_bf16(ws)
    assert c["base"] % 8 == 0, ("ALN: window not aligned", base, k, c["base"])
    c["k"] = k
    return c


def decode_units(units, base, N, K):''')
sub1('''                  elif ch[0] in ("rd", "rx"):
                      WK_, CS_ = ch[3], ch[4]''',
     '''                  elif ch[0] in ("rd", "rx"):
                      al_ = ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 55) & 1
                      comp_, sfa_, rv_ = comp, "", (r_, c_, h_, l_)
                      if al_:   # ALN: units and records of the aligned W 2^k encoding
                          if name + "_alc" not in st:
                              st[name + "_alc"] = compress_bf16_al(w)
                          comp_, sfa_ = st[name + "_alc"], "_al"
                          ka_ = comp_["rows"].cpu() < Sl * 16
                          rv_ = (comp_["rows"].cpu()[ka_], comp_["cols"].cpu()[ka_], comp_["hb"].cpu()[ka_], comp_["lb"].cpu()[ka_])
                      WK_, CS_ = ch[3], ch[4]''')
sub1('''                      uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "")
                      if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                          st[uk] = comp["units"][:Sl]''',
     '''                      uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "") + sfa_
                      if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                          st[uk] = comp_["units"][:Sl]''')
# restore the layer's own records after an ALN candidate (the next candidates use the plain encoding)
old_tail = '''                          if ch[0] == "rx" and len(ch) > 6 and ch[6] and uk + "_vei" not in st:   # rx inline records
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
'''
sub1('''plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_, by_unit''', '''plan_rd_ve(Sl, KB, WK_, CS_, *rv_, WR_, by_unit''')
sub1('''pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)''', '''pr_ = plan_rd(Sl, KB, WK_, CS_, *rv_, WR_)''')
sub1('''        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)
            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + ("_veis" if (d9 >> 43) & 1 else "_vei")], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
     '''        sfa = ""
        if (d9 >> 55) & 1:   # ALN: aligned W 2^k units, k in base bits 40-44
            sfa, ca = "_al", st[layer + "_alc"]
            base = ca["base"] | (ca["k"] << 40)
        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)
            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + sfa + ("_veis" if (d9 >> 43) & 1 else "_vei")], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + sfa], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')

# 8. twins: ALN of the recent H200 picks (v122 .. v127 / probes), per shape
picks = {}
for f in sorted(glob.glob('scratch/runs31/profiles/*.log')):
    if not re.search(r'(sub_v12[2-7]|probe_smtl2|probe_pltl2|probe_escdiag)', f):
        continue
    for line in open(f, errors='replace'):
        mm = re.match(r"^\[tune\] ([a-z_]+) m=(\d+):.*-> (\('rd'.*\))\s*$", line)
        if mm:
            picks.setdefault((mm.group(1), int(mm.group(2))), set()).add(ast.literal_eval(mm.group(3)))
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe, twins = [], {}
MINI_MWX = (1 << 35) | (1 << 36)
for key in sorted(picks):
    for c in sorted(picks[key]):
        if c not in cd.get(key, []):
            continue
        code = c[5]
        if not (code & 1) or (code >> 21) & 1 or code & MINI_MWX:
            continue
        b_ = have.get((tuple(str(v) for v in c[1:5]), code))
        assert b_, ('no RDX for', c)
        e_ = f'RDX({b_[0]}, {b_[1]}, {b_[2]}, {b_[3]}, {b_[4]}, {code | AL | RO})'
        if e_ not in newe:
            newe.append(e_)
        twins.setdefault(key, []).append(c)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
print('twins:', {k: len(v) for k, v in twins.items()}, 'RDX +', len(newe))

if True:   # twins into CANDS (the per-node tuner chooses; its lines show twin vs base)
    k0 = src.index("\nCANDS = {")   # offsets after the RD_XLIST edit
    e0 = src.index("\n}\n", k0)
    for key, bl in twins.items():
        for c in bl:
            tw = c[:5] + (c[5] | AL | RO,)
            if tw not in cd[key]:
                cd[key] = list(cd[key]) + [tw]
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes', 'cands mode')
