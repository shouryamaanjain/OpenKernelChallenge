# BQM (rd code bit 62 -> MX template bit 4, with BQ = code bit 24): qkv on 132 CTAs of 32 MAIN warps (1024 threads, 4
# main units per warp = half BQ's per-warp chain at 2x the warps per SM) and NO extra / combine / SWE warps: main warps
# 0..11 first stream unit w of the CTA's extra-strip piece (strip 132 + c % 12, k-block bq_kb + w; zero partial when
# w >= bq_len) into the BQ partial slots and arrive on named barrier 7; main warp 31, which has one unit less of work
# than warps 0..11, runs the unchanged BQ combine (piece escapes + counted fixed-point u64 atomics, 11th contributor
# stores) after its own main loop, i.e. while warps 0..11 still stream their last unit. Host: BQ packing with WK 32.
#   python3 scratch/runs31/mk_bqm.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]   (cand: ('rd', 1, 1, 32, 1, code))
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 62) & 1) << 4)); }   // MX & 1: MX, MX & 16: BQM')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
# launch bounds: BQM has no extra threads
sub1('''((OPT & 128) ? 32 * (1 + ((OPT & 512) ? 4 : BQX)) : 0), OB) kern(''', '''(((OPT & 128) && !(MX & 16)) ? 32 * (1 + ((OPT & 512) ? 4 : BQX)) : 0), OB) kern(''')
sub1('''  constexpr int BQXN = (OPT & 512) ? 4 : BQX;        // BQ extra warps (code bit 26 with BQ: 4)''',
     '''  constexpr int BQXN = (MX & 16) ? 12 : (OPT & 512) ? 4 : BQX;   // BQ extra warps (code bit 26 with BQ: 4); BQM: 12 main-warp slots''')
sub1('''  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  // MX: CTAs 132..143''', '''  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  // BQM (MX & 16, with BQ): 32 main warps, warps 0..11 also stream the extra-strip piece, warp 31 combines it
  constexpr bool BQM = (MX & 16) != 0;
  static_assert(!BQM || ((OPT & 128) && WK == 32 && WR == 1 && MT == 1 && !(OPT & 8388608) && !(MX & 1)), "BQM: BQ, WK 32, MT 1, no SWE / MX");
  // MX: CTAs 132..143''')
# the piece units on main warps 0..11, right after the BQ extra-warp block
sub1('''      asm volatile("bar.arrive 7, %0;" :: "n"((BQXN + 1) * 32) : "memory");
    }
  }
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);''', '''      asm volatile("bar.arrive 7, %0;" :: "n"((BQXN + 1) * 32) : "memory");
    }
  }
  if constexpr (BQM) {
    if (warp < 12) {   // BQM: main warp w < 12 streams piece unit w first (zero partial past the piece), then its main units
      float accx[MT][4];
#pragma unroll
      for (int i = 0; i < MT; i++) accx[i][0] = accx[i][1] = accx[i][2] = accx[i][3] = 0.f;
      if (warp < bq_len) {
        const uint8_t* p = w + (size_t)KUC * sstride + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16;
        const uint4 c0 = ldw(p), c1 = ldw(p + 512), c2 = ldw(p + 1024);
        uint4 cxm[MT][2];
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const __nv_bfloat16* q = x + (size_t)(bq_kb + warp) * 64 + cc * 16 + trow[i];
          cxm[i][0] = ldx(q); cxm[i][1] = ldx(q + 8);
        }
        const uint32_t lg[4] = {c0.x, c0.y, c0.z, c0.w};
        const uint32_t lg8[4] = {c1.x, c1.y, c1.z, c1.w};
        const uint32_t cw[4] = {c2.x, c2.y, c2.z, c2.w};
#pragma unroll
        for (int st = 0; st < 4; st++) {
          const uint32_t hg = (cw[st] & 0x87878787u) + base4, hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
          const uint32_t ax[4] = {prmt(lg[st], hg, 0x5140), prmt(lg8[st], hg8, 0x5140), prmt(lg[st], hg, 0x7362), prmt(lg8[st], hg8, 0x7362)};
#pragma unroll
          for (int i = 0; i < MT; i++) {
            const uint32_t xb[8] = {cxm[i][0].x, cxm[i][0].y, cxm[i][0].z, cxm[i][0].w, cxm[i][1].x, cxm[i][1].y, cxm[i][1].z, cxm[i][1].w};
            mma16816(accx[i], ax, xb[2 * st], xb[2 * st + 1]);
          }
        }
      }
      float4* bqs = (float4*)((char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT));
#pragma unroll
      for (int i = 0; i < MT; i++) bqs[(warp * MT + i) * 32 + lane] = make_float4(accx[i][0], accx[i][1], accx[i][2], accx[i][3]);
      asm volatile("bar.arrive 7, %0;" :: "n"((BQXN + 1) * 32) : "memory");
    }
  }
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);''')
# combine on main warp 31 for BQM
sub1('''    if (warp == NW + (SWE ? 1 : 0)) {   // BQ warp: combine of the CTA's extra-strip piece (in parallel with the SWE side warp)''',
     '''    if (warp == (BQM ? NW - 1 : NW + (SWE ? 1 : 0))) {   // BQ warp: combine of the CTA's extra-strip piece (in parallel with the SWE side warp); BQM: main warp 31 after its loop''')
# host launch: no extra threads for BQM
sub1('''((opt_ & 128) ? 32 * (1 + ((opt_ & 512) ? 4 : BQX)) : 0), smem, st>>>''', '''(((opt_ & 128) && !(rd::code_mx(code) & 16)) ? 32 * (1 + ((opt_ & 512) ? 4 : BQX)) : 0), smem, st>>>''')
# host packing: allow WK 32 for BQ
sub1('''                          assert name == "qkv_gate" and not sliced and WK_ == 16 and CS_ == 1 and WR_ == 1 and S == 144''',
     '''                          assert name == "qkv_gate" and not sliced and WK_ in (16, 32) and CS_ == 1 and WR_ == 1 and S == 144''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and (c[5] >> 62) & 1 and (c[5] >> 24) & 1 and c[3] == 32 and c[4] == 1, c
    key = (layer, int(m))
    if c not in cd[key]: cd[key] = list(cd[key]) + [c]; added.append((key, c))
    e = (c[1], c[2], c[3], c[4], 128 // 32, c[5])
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; BQM cands', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
