# Build scratch/runs31/sub_v117vs.py = sub_v114b + rd VS (code bit 43 -> OPT 536870912, with VE + VEI): in-step escape
# correction. The warp's VE records (row % 16 | kloc << 4 | hb << 14 | lb << 22, sorted by unit) ride inline after
# unit 0 (VEI); after each unit's main mma a warp-uniform loop takes the records of that unit: lane L (the escape's
# lane in the perm layout) puts the pair (true w, -decoded v) in A register j, the lanes of the escape's k column put
# their own x value of that step, duplicated, in the matching B register, and one mma adds w x - v x (two exact
# products, fused, as VE). No x gather, no post-loop pass, no extra CTAs.
import ast
src = open('scratch/runs31/sub_v114b.py').read()
src = src.replace('load_inline("muse_proj_v114b"', 'load_inline("muse_proj_v117vs"', 1)
assert 'muse_proj_v117vs' in src
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:100])
    src = src.replace(old, new)
rep('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 38) & 1) << 24) |',
    '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 43) & 1) << 29) | (int)(((c >> 38) & 1) << 24) |')
rep('  constexpr bool VEE = VE && !SWE && (OPT & 16777216);\n',
    '  constexpr bool VEE = VE && !SWE && (OPT & 16777216);\n'
    '  // code bit 43 (OPT 536870912, VS, with VE + VEI): the VE records of a unit are applied right after its main mma with\n'
    '  // that step\'s own x fragments (pair (w, -v) in lane L\'s A register, x duplicated by the lanes of its k column)\n'
    '  constexpr bool VS = VEI && (OPT & 536870912);\n'
    '  static_assert(!VS || (!VEE && !SWE && !RS && RT == 1 && !(OPT & 2097152) && !(OPT & 4194304) && !(OPT & 1048576)), "VS: plain VE + VEI");\n')
rep('  if constexpr (VE && !SWE && !VEE) {', '  if constexpr (VE && !SWE && !VEE && !VS) {')
rep('''          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }
        }
''', '''          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }
        }
#ifdef RD_ER4
    if constexpr (VS) {   // this unit's escape records (sorted by unit; -1 ends the list)
      const uint32_t b7s = base4 & 0x7Fu;
      while (eidx < RD_ESR) {
        const uint32_t rec = __shfl_sync(0xffffffffu, er.x, eidx);
        if (rec == 0xFFFFFFFFu || (int)((rec >> 10) & 15u) != n) break;
        const int row16 = (int)(rec & 15u), col64 = (int)((rec >> 4) & 63u);
        const uint32_t hbv = (rec >> 14) & 0xFFu, lbv = (rec >> 22) & 0xFFu;
        const int L = (row16 & 7) * 4 + (col64 >> 4), s_ = (col64 & 15) >> 2, bb = col64 & 3, kh = bb >> 1, hf = bb & 1;
        const int jr = (row16 >> 3) + 2 * kh;
        const uint32_t wv = (hbv << 8) | lbv, nv = ((((hbv & 0x80u) | b7s) << 8) | lbv) ^ 0x8000u;
        const uint32_t pr = wv | (nv << 16);
        uint32_t A[4];
#pragma unroll
        for (int q = 0; q < 4; q++) A[q] = (lane == L && q == jr) ? pr : 0u;
        const bool bl = (lane & 3) == (col64 >> 4);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          uint32_t bx = 0u;
#pragma unroll
          for (int q = 0; q < 8; q++) bx = (q == 2 * s_ + kh) ? b[i][q] : bx;
          const uint32_t xh = hf ? (bx >> 16) : (bx & 0xFFFFu);
          const uint32_t bd = bl ? (xh | (xh << 16)) : 0u;
          mma16816(acc[0][i], A, kh ? 0u : bd, kh ? bd : 0u);
        }
        eidx++;
      }
    }
#endif
''')
# host: VS plans sort each warp's records by unit (VE does not care about the order)
rep('def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):', 'def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16, by_unit=False):')
rep('''    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]''', '''    order = torch.argsort(gid * 1024 + kloc) if by_unit else torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]''')
rep('''                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_).to(dev)''',
    '''                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_, by_unit=bool((ch[5] >> 43) & 1)).to(dev)''')
# VS plans (records sorted by unit) get their own inline-record stream: the VEI stream is cached per weight layout, and a
# VEI + VEE twin built first would leave its unsorted records in it
rep('''                          if (ch[5] >> 33) & 1 and uk + "_vei" not in st:   # VEI stream: [G][unit 0 + 64 record bytes], units 1..
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()''',
    '''                          vk_ = "_veis" if (ch[5] >> 43) & 1 else "_vei"
                          if (ch[5] >> 33) & 1 and uk + vk_ not in st:   # VEI stream: [G][unit 0 + 64 record bytes], units 1..
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + vk_] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()''')
rep('''            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + "_vei"], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)''',
    '''            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + ("_veis" if (d9 >> 43) & 1 else "_vei")], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)''')
# candidates: VS twins (VE + VEI + VS on the base code without VEE / VEP / VEG / SWE)
ESCB = (1 << 38) | (1 << 22) | (1 << 34) | (1 << 37)
VSB = (1 << 23) | (1 << 33) | (1 << 43)
targets = {('pooler', 1): ((1, 1, 16, 1), 8, 274886296293), ('pooler', 8): ((1, 1, 16, 1), 8, 274886297829),
           ('qkv_gate', 1): ((1, 1, 16, 1), 8, 274886296165), ('qkv_gate', 8): ((1, 1, 16, 1), 8, 274886296293),
           ('o', 1): ((1, 2, 8, 1), 2, 274890490085), ('o', 8): ((1, 2, 8, 1), 2, 274890490085),
           ('unpooler', 1): ((1, 2, 8, 4), 2, 274890489957), ('unpooler', 8): ((1, 2, 8, 4), 2, 274890489957),
           ('qkv_gate', 16): ((2, 1, 4, 4), 8, 274886345827), ('pooler', 16): ((2, 2, 8, 1), 16, 8388721)}
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
rdx = set()
for key, (geo, kuc, code) in targets.items():
    c = (code & ~ESCB) | VSB
    ch = ('rd',) + geo + (c,)
    if ch not in cd[key]:
        cd[key] = list(cd[key]) + [ch]
    rdx.add(f'RDX({geo[0]}, {geo[1]}, {geo[2]}, {geo[3]}, {kuc}, {c})')
rep('#define RD_XLIST ', '#define RD_XLIST ' + ' '.join(sorted(rdx)) + ' ')
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
open('scratch/runs31/sub_v117vs.py', 'w').write(src)
print(len(src), sorted(rdx))
