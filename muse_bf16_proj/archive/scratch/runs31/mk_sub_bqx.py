# Build <dst> = <src: a generated BQ submission (mk_sub_bq.py, counted-atomic combine)> with BQX: the extra-strip piece of
# a CTA is no longer one extra unit per MAIN warp (that gave 12 of 16 warps a 9th unit: on the H200 the qkv loop is
# per-warp-latency bound, so v133bq's BQ only tied the 144-CTA base) but is streamed by BQX dedicated extra warps
# (units j, j + BQX, ... of the piece, double-buffered loads, <= ceil(12 / BQX) units each < the main warps' 8), which
# hand their partials to the combine warp. Main warps run exactly the base loop; no SM holds two CTAs.
#   python3 scratch/runs31/mk_sub_bqx.py <src.py> <dst.py> <module> [BQX]
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
NX = int(sys.argv[4]) if len(sys.argv) > 4 else 3
src = open(SRC).read()


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('''namespace rd {''', f'''#ifndef BQX
#define BQX {NX}   // BQ extra warps per CTA (mk_sub_bqx.py)
#endif
namespace rd {{''')
sub1('''+ ((OPT & 128) ? 32 : 0), OB) kern(''', '''+ ((OPT & 128) ? 32 * (1 + BQX) : 0), OB) kern(''')
sub1('''+ ((opt_ & 128) ? 32 : 0), smem, st>>>''', '''+ ((opt_ & 128) ? 32 * (1 + BQX) : 0), smem, st>>>''')
sub1('''(BQ && warp == NW + (SWE ? 1 : 0));''', '''(BQ && warp >= NW + (SWE ? 1 : 0));''')
# BQX: the main warps no longer load an extra unit (the piece is streamed by the extra warps)
a0 = src.index('''  const bool bq_has = BQ && !mw && warp < bq_len;''')
b0 = src.index('''  if constexpr (XF) {''', a0)
src = src[:a0] + src[b0:]
# the per-main-warp extra step -> the extra warps' streaming loop
a = src.index('''  if constexpr (BQ) {
    if (!mw) {
      float accx[MT][4];''')
b = src.index('''      asm volatile("bar.arrive 7, %0;" :: "n"((NW + 1) * 32) : "memory");
    }
  }''', a) + len('''      asm volatile("bar.arrive 7, %0;" :: "n"((NW + 1) * 32) : "memory");
    }
  }''')
src = src[:a] + '''  if constexpr (BQ) {
    const int bqx_j = warp - NW - (SWE ? 1 : 0) - 1;   // BQX extra warp j (after the main, SWE and combine warps)
    if (bqx_j >= 0) {
      constexpr int BQXU = (12 + BQX - 1) / BQX;     // units per extra warp at most (pieces <= 12 k-blocks)
      float accx[MT][4];
#pragma unroll
      for (int i = 0; i < MT; i++) accx[i][0] = accx[i][1] = accx[i][2] = accx[i][3] = 0.f;
      const uint8_t* pw = w + (size_t)KUC * sstride + (size_t)blockIdx.x * NW * UB + lane * 16;   // piece units [16][UB]
      uint4 cw_[2][3], cx_[2][MT][2];
      auto ldu = [&](const int bb, const int u) {
        const uint8_t* p = pw + (size_t)u * UB;
        cw_[bb][0] = ldw(p); cw_[bb][1] = ldw(p + 512); cw_[bb][2] = ldw(p + 1024);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const __nv_bfloat16* q = x + (size_t)(bq_kb + u) * 64 + cc * 16 + trow[i];
          cx_[bb][i][0] = ldx(q); cx_[bb][i][1] = ldx(q + 8);
        }
      };
      if (bqx_j < bq_len) ldu(0, bqx_j);
#pragma unroll
      for (int t = 0; t < BQXU; t++) {
        const int u = bqx_j + t * BQX;
        if (u + BQX < bq_len) ldu((t + 1) & 1, u + BQX);
        if (u < bq_len) {
          const uint32_t lg[4] = {cw_[t & 1][0].x, cw_[t & 1][0].y, cw_[t & 1][0].z, cw_[t & 1][0].w};
          const uint32_t lg8[4] = {cw_[t & 1][1].x, cw_[t & 1][1].y, cw_[t & 1][1].z, cw_[t & 1][1].w};
          const uint32_t cw[4] = {cw_[t & 1][2].x, cw_[t & 1][2].y, cw_[t & 1][2].z, cw_[t & 1][2].w};
#pragma unroll
          for (int st = 0; st < 4; st++) {
            const uint32_t hg = (cw[st] & 0x87878787u) + base4, hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
            const uint32_t ax[4] = {prmt(lg[st], hg, 0x5140), prmt(lg8[st], hg8, 0x5140), prmt(lg[st], hg, 0x7362), prmt(lg8[st], hg8, 0x7362)};
#pragma unroll
            for (int i = 0; i < MT; i++) {
              const uint32_t xb[8] = {cx_[t & 1][i][0].x, cx_[t & 1][i][0].y, cx_[t & 1][i][0].z, cx_[t & 1][i][0].w,
                                      cx_[t & 1][i][1].x, cx_[t & 1][i][1].y, cx_[t & 1][i][1].z, cx_[t & 1][i][1].w};
              mma16816(accx[i], ax, xb[2 * st], xb[2 * st + 1]);
            }
          }
        }
      }
      float4* bqs = (float4*)((char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT));
#pragma unroll
      for (int i = 0; i < MT; i++) bqs[(bqx_j * MT + i) * 32 + lane] = make_float4(accx[i][0], accx[i][1], accx[i][2], accx[i][3]);
      asm volatile("bar.arrive 7, %0;" :: "n"((BQX + 1) * 32) : "memory");
    }
  }''' + src[b:]
sub1('''        asm volatile("bar.sync 7, %0;" :: "n"((NW + 1) * 32) : "memory");''',
     '''        asm volatile("bar.sync 7, %0;" :: "n"((BQX + 1) * 32) : "memory");''')
sub1('''          for (int q = 0; q < bq_len; q++) { const float4 u = bqs[(q * MT + i) * 32 + lane];''',
     '''          for (int q = 0; q < BQX; q++) { const float4 u = bqs[(q * MT + i) * 32 + lane];''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; BQX', NX)
