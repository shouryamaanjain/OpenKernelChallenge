# Build scratch/runs31/sub_v119ow.py = sub_v118u + OW (wqx ABL 1024, S = 2): one-way skewed pair exchange. Rank 1
# takes SKEW fewer k-blocks (wqg_starts(KB, 2, CL = 1, skew): rank 0 is the only owner) and, right after its loop,
# ships its whole FP32 tile (both 64-token halves, 32 KB per warpgroup) into rank 0's receive area by st.async; rank 0
# finishes its extra k-blocks meanwhile, then adds both halves and stores the whole 128-token tile (one BF16 rounding of
# the same two-term FP32 sum as before). Replaces the symmetric exchange (both ranks wait ~1.5-1.8 us at the end).
# Candidates: unpooler m = 128 ('wqx', 4, 3, 2, pick ABL | OW | FCS, skew) for skews 1 / 2 / 3.
import re, sys
SRC = sys.argv[1] if len(sys.argv) > 1 else 'scratch/runs31/sub_v118u.py'
DST = sys.argv[2] if len(sys.argv) > 2 else 'scratch/runs31/sub_v119ow.py'
MOD = sys.argv[3] if len(sys.argv) > 3 else 'muse_proj_v119ow'
src = open(SRC).read()
n0 = len(src)

def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)

def subk(old, new):   # inside namespace wqx { ... }  // namespace wqx only
    global src
    a = src.index('\nnamespace wqx {\n'); b = src.index('}  // namespace wqx\n', a)
    body = src[a:b]
    assert body.count(old) == 1, (body.count(old), old[:120])
    src = src[:a] + body.replace(old, new) + src[b:]

# 1. option + receive area (rank 0 receives 32 KB per warpgroup)
subk('''  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  using GG = Geo<WS, XS, CH, NORECV, S >= 3 ? 16384 : 32768>;
  // WATCH (ABL 1048576, diagnostic)''',
'''  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  // OW (ABL 1024, S = 2): one-way exchange: rank 1 (fewer k-blocks) ships its whole tile to rank 0, which adds and
  // stores all 128 tokens; needs the final cluster sync (FCS) so rank 1 does not exit with st.async in flight
  constexpr bool OW = (ABL & 1024) && S == 2;
  static_assert(!OW || ((ABL & 268435456) && !(ABL & (16 | 65536 | 1073741824))), "OW: FCS, exchange on, no DS / PR");
  using GG = Geo<WS, XS, CH, NORECV, S >= 3 ? 16384 : (OW ? 65536 : 32768)>;
  // WATCH (ABL 1048576, diagnostic)''')

# 2. receive barriers: OW rank 0 expects both halves (2 HALF per warpgroup), rank 1 nothing
subk('''      } else {
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S == 2 && !(ABL & 16)) ? HALF : 0);
      }''',
'''      } else {
        uint32_t cr_ = 0;
        if constexpr (OW) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr_));
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S == 2 && !(ABL & 16)) ? (OW ? (cr_ == 0 ? 2 * HALF : 0) : HALF) : 0);
      }''')

# 3. epilogue: OW branch ahead of the symmetric exchange
subk('''  } else if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {''',
'''  } else if constexpr (OW) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // rank 0's receive barriers are initialized
    if (c == 1) {
      ECK(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), 0u), bar = mapa(s2u(&rbar[8 * h]), 0u);
#pragma unroll
      for (int k = 0; k < 16; k++) st_async4(dst + k * 2048, acc[4 * k], acc[4 * k + 1], acc[4 * k + 2], acc[4 * k + 3], bar);
      ECK(9)
      if (tid == 0) WQX_TS(3)
    } else {
      if (tid == 0) WQX_TS(3)
      mbar_wait_cl(s2u(&rbar[8 * h]), 0);
      ECK(10)
      if (tid == 0) WQX_TS(4)
#pragma unroll
      for (int k = 0; k < 16; k++) {
        const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
        acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
      }
      ECK(11)
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread read its slots: they become the store tiles
      store_half(0, myrecv);
      store_half(1, myrecv + 8192);
    }
  } else if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {''')

# 3b. host launch geometry must match the kernel's receive size
sub1("""    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), (s) >= 3 ? 16384 : 32768>;""",
     """    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), (s) >= 3 ? 16384 : (((ab) & 1024) && (s) == 2 ? 65536 : 32768)>;""")

# 4. instantiations
OWB, FCS = 1024, 268435456
PICK = 134615040
OWA = PICK | OWB | FCS
xl = re.search(r'^#define WQX_LIST\(X\) (.*)$', src, re.M)
assert xl and 'X(4, 3, 2, 134615040)' in xl.group(1)
OW1 = (PICK & ~262144) | OWB | FCS           # CH = 1 variant
P1 = PICK & ~262144
src = src.replace(xl.group(0), xl.group(0) + f' X(4, 2, 2, {OWA}) X(3, 2, 2, {OWA}) X(5, 6, 2, {OW1}) X(4, 2, 2, {PICK}) X(3, 2, 2, {PICK}) X(5, 6, 2, {P1})', 1)

# 5. plan: OW -> rank 0 the only owner, `skew` k-blocks moved to it (tuple field 5)
sub1('''                          else:
                              starts_ = wqg_starts(KB, ch[3], 2, 0)''',
'''                          elif ch[3] == 2 and ch[4] & 1024:   # OW: rank 0 owns, rank 1 gives up ch[5] k-blocks
                              starts_ = wqg_starts(KB, 2, 1, ch[5] if len(ch) > 5 else 0)
                          else:
                              starts_ = wqg_starts(KB, ch[3], 2, 0)''')

# 6. candidates
old_c = "    ('unpooler', 128): [('wqx', 4, 3, 2, 134615040)],"
sub1(old_c, f"    ('unpooler', 128): [('wqx', 4, 3, 2, 134615040), ('wqx', 4, 2, 2, {PICK}), ('wqx', 4, 2, 2, {OWA}, 0), ('wqx', 4, 2, 2, {OWA}, 2), ('wqx', 4, 2, 2, {OWA}, 4), ('wqx', 3, 2, 2, {OWA}, 2), ('wqx', 5, 6, 2, {P1}), ('wqx', 5, 6, 2, {OW1}, 2)],")

mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), 'module', mods[0], '->', MOD, 'OW ABL', OWA)
