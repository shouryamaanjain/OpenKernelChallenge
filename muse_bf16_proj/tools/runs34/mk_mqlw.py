# mq LW (Nov 3 evening): the weights by LDG straight into each consumer warp's registers (a D-deep register ring, D = 2,
# or 3 with ABL 32768) instead of the producer's TMA W ring; the producer only copies x tiles (+ the escape records).
# Rationale (RESEARCH.md Session 37/38): the m=32 kernels sit ~1.3-1.5 us above a pure LDG stream of the same bytes
# (TMA-ring first data + a slower ring stream), while rd's LDG streams run within ~0.5 us of it at m <= 16; mq is
# mma.sync-based, so register loads do not hit the wgmma.fence drain that killed W-by-LDG in the wgmma kernels.
# LW = mq ABL 16384 (D 2), + 32768 (D 3). Same packed stream / escape records as the base candidate (plans keyed by
# NRG / Q / ILV and NRG / P / S / Q), so the twins cost no memory.
#   python3 scratch/runs34/mk_mqlw.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
w0 = s.index("\nnamespace mq {"); w1 = s.index("}  // namespace mq\n", w0)
ns = s[w0:w1]
def subn(old, new, where='ns', cnt=1):
    global ns, s
    if where == 'ns':
        assert ns.count(old) == cnt, ('ns', ns.count(old), old[:90]); ns = ns.replace(old, new)
    else:
        assert s.count(old) == cnt, ('s', s.count(old), old[:90]); s = s.replace(old, new)

subn("  static constexpr bool MINI = ABL & 512;                      // CTA = 18 rows (NRG must be 1)\n",
     "  static constexpr bool MINI = ABL & 512;                      // CTA = 18 rows (NRG must be 1)\n"
     "  static constexpr bool LW = ABL & 16384;                      // W by LDG into consumer registers (mk_mqlw.py)\n"
     "  static constexpr int LWD = (ABL & 32768) ? 3 : 2;            // LW register ring depth (k-blocks per warp)\n")
subn("  static_assert(!MINI || (NRG == 1 && S == 1), \"MINI: NRG 1, S 1\");\n",
     "  static_assert(!MINI || (NRG == 1 && S == 1), \"MINI: NRG 1, S 1\");\n"
     "  static_assert(!(LW && MINI), \"LW: not with MINI\");\n")
subn("DEV uint4 lds128(uint32_t a) {",
     "DEV uint4 ldg_ef(const void* p, uint64_t pol) {\n"
     "  uint4 v; asm volatile(\"ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\" : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w) : \"l\"(p), \"l\"(pol));\n"
     "  return v;\n}\n"
     "DEV uint4 lds128(uint32_t a) {")
# producer: x tiles only under LW
subn("      constexpr uint32_t BYTES = ((ABL & 8) ? 0 : CF::WDATA) + ((ABL & 2) ? 0 : CF::XSLOT);\n",
     "      constexpr uint32_t BYTES = (((ABL & 8) || CF::LW) ? 0 : CF::WDATA) + ((ABL & 2) ? 0 : CF::XSLOT);\n")
subn("        if (!(ABL & 8)) bulk_g2s(dst, src, CF::WDATA, bar_full + slot * 8, pol);\n",
     "        if (!(ABL & 8) && !CF::LW) bulk_g2s(dst, src, CF::WDATA, bar_full + slot * 8, pol);\n")
# consumer loop: rewritten with a (D = 1 unless LW) unrolled ring step; body semantics unchanged for the base modes
a0 = ns.index("  for (int kb = kb_begin + ph; kb < kb_end; kb += P, it++) {\n")
a1 = ns.index("  const long long tloop = (ABL & 64) ? gtime() : 0;\n")
old_loop = ns[a0:a1]
assert old_loop.count("mma16816(acc[r][i], a[st][r], b0, b1);") == 1
new_loop = r'''  // k-block step (mk_mqlw.py): the LW ring (W by LDG, CF::LWD k-blocks per warp in flight) or the TMA W slot (D = 1)
  constexpr int D = CF::LW ? CF::LWD : 1;
  uint64_t wpol = 0;
  if constexpr (CF::LW) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
  uint4 wr[D][2][3];
  auto wsrc = [&](const int kb) -> const uint8_t* {
    const int sg = kb / Q, qp = kb - sg * Q;
    const size_t sl = ILV ? ((size_t)sg * p.G + blk) : ((size_t)blk * NSQ + sg);
    return p.w + sl * CF::WDATA + (size_t)qp * CF::WKB + woff0;
  };
  auto wfetch = [&](uint4 (&dst)[2][3], const int kb) {
    const uint8_t* src = wsrc(kb);
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int q = 0; q < 3; q++) dst[r][q] = ldg_ef(src + r * 1536 + q * 512, wpol);
  };
  auto decode = [&](const uint4 (&wv)[2][3], uint32_t (&a)[4][2][4]) {
#pragma unroll
    for (int st = 0; st < 4; st++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const uint32_t lg = (&wv[r][0].x)[st], lg8 = (&wv[r][1].x)[st], cw = (&wv[r][2].x)[st];
        const uint32_t hg = (cw & 0x87878787u) + p.base4;
        const uint32_t hg8 = (__funnelshift_r(cw, cw, 4) & 0x87878787u) + p.base4;
        a[st][r][0] = prmt(lg, hg, 0x5140); a[st][r][1] = prmt(lg8, hg8, 0x5140);
        a[st][r][2] = prmt(lg, hg, 0x7362); a[st][r][3] = prmt(lg8, hg8, 0x7362);
      }
    }
  };
  if constexpr (CF::LW) {
#pragma unroll
    for (int d = 0; d < D; d++)
      if (kb_begin + ph + d * P < kb_end) wfetch(wr[d], kb_begin + ph + d * P);
  }
  for (int kb0 = kb_begin + ph; kb0 < kb_end; kb0 += D * P) {
#pragma unroll
  for (int d = 0; d < D; d++) {
    const int kb = kb0 + d * P;
    if (kb >= kb_end) break;
    const int s = (kb - kb_begin) / Q, u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG;
    const int qpos = (kb - kb_begin) % Q;
    const bool first_in_slot = CF::KPW == 1 || qpos < P, last_in_slot = CF::KPW == 1 || qpos + P >= Q || kb + P >= kb_end;
    uint32_t a[4][2][4];   // [st][strip][reg]
    uint4 xv[MT][2];
    if constexpr (CF::LW) {
      decode(wr[d], a);                                   // waits for this k-block's LDGs (issued D steps earlier)
      if (kb + D * P < kb_end) wfetch(wr[d], kb + D * P);  // refill the ring slot just consumed
      if (first_in_slot) mbar_wait(bar_full + slot * 8, (u / CF::NSG) & 1);
      const uint32_t xq = qpos * CF::XT;
      if ((ABL & 64) && kb == kb_begin + ph) tfirst = gtime();
      const uint32_t base = sb + slot * CF::SLOT;
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) xv[i][j] = lds128(base + xq + xoff[i][j]);
      if (last_in_slot) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_empty + slot * 8);
      }
    } else {
    if (first_in_slot) mbar_wait(bar_full + slot * 8, (u / CF::NSG) & 1);
    const uint32_t woff = woff0 + qpos * CF::WKB;
    const uint32_t xq = qpos * CF::XT;
    if ((ABL & 64) && kb == kb_begin + ph) tfirst = gtime();
    const uint32_t base = sb + slot * CF::SLOT;
    uint4 wv[2][3];
    if (CF::MINI) {
#pragma unroll
      for (int q = 0; q < 3; q++) wv[0][q] = lds128(base + woff + q * 512);
      const uint32_t mo = base + (woff - lane * 16) + 1536 + (lane & 3) * 16;
#pragma unroll
      for (int q = 0; q < 3; q++) wv[1][q] = lane < 4 ? lds128(mo + q * 64) : make_uint4(0u, 0u, 0u, 0u);
    } else {
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int q = 0; q < 3; q++) wv[r][q] = lds128(base + woff + r * 1536 + q * 512);
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) xv[i][j] = lds128(base + xq + xoff[i][j]);
    if (last_in_slot) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + slot * 8);
    }
    decode(wv, a);
    }
'''
# keep the original escape patch + mma part verbatim (from "    if (CF::ESC) {" to the end of the loop)
e0 = old_loop.index("    if (CF::ESC) {\n")
tail = old_loop[e0:]
assert tail.rstrip().endswith("}"), tail[-80:]
# the original loop's closing brace closes the per-k-block body; add it++ and close the unrolled d loop + kb0 loop
tail_body = tail.rstrip()[:-1]   # drop the final "}" of the old for-loop
new_loop += tail_body + "    it++;\n  }\n  }\n"
ns = ns[:a0] + new_loop + ns[a1:]
s = s[:w0] + ns + s[w1:]
# instantiations: LW (16384) and LW D3 (16384 + 32768) twins of the m=16 / m=32 picks and near-picks
LWI = [(4, 1, 8, 2, 8, 1, 256, 1), (4, 2, 4, 2, 4, 1, 256, 1), (4, 2, 6, 2, 6, 1, 256, 1), (4, 2, 4, 2, 4, 1, 256, 3),
       (2, 2, 6, 2, 6, 1, 256, 1), (2, 1, 8, 2, 8, 1, 256, 1)]
# deeper base rings (the H200 favours wq's 72-96 KB of W in flight over mq's 48 KB) and LW with 10 consumer warps
EXTRA_INST = ["X(4, 2, 4, 2, 8, 1, 256, 3)", "X(4, 1, 8, 2, 12, 1, 256, 1)", "X(4, 1, 10, 2, 10, 1, 16640, 1)"]
add_inst = []
for (mt, nrg, pp, qq, nss, ilv, ab, ss) in LWI:
    for lw in (16384, 16384 + 32768):
        add_inst.append(f"X({mt}, {nrg}, {pp}, {qq}, {nss}, {ilv}, {ab + lw}, {ss})")
m_ = re.search(r"#define MQ_LIST\(X\) (X\(.*\))\n", s)
assert m_ and s.count("#define MQ_LIST(X) X(1, 1, 8, 2, 8, 1, 256, 1)") == 1
s = s.replace(m_.group(0), "#define MQ_LIST(X) " + m_.group(1) + " " + " ".join(add_inst + EXTRA_INST) + "\n", 1)
# candidates
k0 = s.index("\nCANDS = {"); e0c = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0c + 2])
add = {   # no-spill twins only (D 3 at MT 4 and the 416-thread C = 12 configs spill: STACK 80-248)
    ('pooler', 32): [('mq', 4, 1, 8, 2, 8, 1, 256 + 16384), ('mq', 4, 1, 8, 2, 12, 1, 256), ('mq', 4, 1, 10, 2, 10, 1, 256 + 16384)],
    ('unpooler', 32): [('mq', 4, 2, 4, 2, 4, 1, 256 + 16384), ('mq', 4, 2, 4, 2, 8, 1, 256)],
    ('qkv_gate', 32): [('mq', 4, 2, 4, 2, 4, 1, 256 + 16384, 3), ('mq', 4, 2, 4, 2, 8, 1, 256, 3)],
    ('o', 32): [('mq', 4, 2, 4, 2, 4, 1, 256 + 16384), ('mq', 4, 2, 4, 2, 4, 1, 256)],
    # deeper base rings / 10-warp LW (EXTRA_INST)
    ('unpooler', 16): [('mq', 2, 2, 6, 2, 6, 1, 256 + 16384)],
    ('pooler', 16): [('mq', 2, 1, 8, 2, 8, 1, 256 + 16384), ('mq', 2, 1, 8, 2, 8, 1, 256 + 16384 + 32768)],
}
if '--no-cands' not in sys.argv:
    for key, cs in add.items():
        for c in cs:
            if c not in cd[key]: cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0c + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; LW instantiations', len(add_inst), 'cands', sum(len(v) for v in add.values()))
