# Build scratch/runs31/sub_v115ext3.py from sub_v115ext2.py: EXT v3 = escape work by row (one thread per escaped row
# sums its escapes' exact products for all tokens in registers and stores them: no atomics, rows without escapes stay
# zero, consumers no longer re-zero) + the buffer offset passed in rs (base >> 8), so no main warp loads the header.
# Control block: [flag, consumed, rows, escape CTAs, mpad, buffer offset, 0, 0], row table (rows + 1 words: row | start
# << 13), escapes (col, w | v << 16) 8-byte aligned, FP32 buffer [N][mpad] 16-byte aligned.
import ast
src = open('scratch/runs31/sub_v115ext2.py').read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:100])
    src = src.replace(old, new)
rep('load_inline("muse_proj_v115ext2"', 'load_inline("muse_proj_v115ext3"')
a = src.index('// EXT escape CTAs: thread i takes escape i')
b = src.index('template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n__global__')
src = src[:a] + r'''// EXT escape CTAs: thread j takes escaped row j: for each of its escapes (col, true w, decoded v) the m x values are
// loaded at once and the exact products w x, -v x accumulate in registers; the row's mpad corrections are stored with
// plain vector stores (rows without escapes stay zero); each escape CTA then counts itself done on the flag (ctl[0]).
template <int MAXT>
DEV void ext_escapes(uint32_t* ctl, const __nv_bfloat16* __restrict__ x, int m, int K, int E, int boff) {
  const int nr = (int)__ldcg(ctl + 2);
  const uint32_t* rinfo = ctl + 8;
  const uint2* rec = (const uint2*)(ctl + ((8 + nr + 1 + 1) & ~1));
  float* buf = (float*)(ctl + boff);
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nr; j += E * blockDim.x) {
    const uint32_t r0 = __ldg(rinfo + j), r1 = __ldg(rinfo + j + 1);
    const int row = (int)(r0 & 8191u), s0 = (int)(r0 >> 13), s1 = (int)(r1 >> 13);
    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[t] = 0.f;
    for (int i = s0; i < s1; i++) {
      const uint2 ab = __ldg(rec + i);
      const int col = (int)ab.x;
      const float wv = __uint_as_float((ab.y & 0xFFFFu) << 16), vv = __uint_as_float(ab.y & 0xFFFF0000u);
      float xf[MAXT];
#pragma unroll
      for (int t = 0; t < MAXT; t++) xf[t] = t < m ? __bfloat162float(x[(size_t)t * K + col]) : 0.f;
#pragma unroll
      for (int t = 0; t < MAXT; t++) acc[t] = fmaf(-vv, xf[t], fmaf(wv, xf[t], acc[t]));
    }
    float4* d4 = (float4*)(buf + (size_t)row * MAXT);
#pragma unroll
    for (int q = 0; q < MAXT / 4; q++) __stcg(d4 + q, make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
  }
  __syncthreads();
  if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctl, 1u); }
}
''' + src[b:]
rep('ext_escapes<8 * MT>(ctl_, x, m, K, EXT_E);', 'ext_escapes<8 * MT>(ctl_, x, m, K, EXT_E, rs);')
# main side: buffer from rs, no re-zeroing
rep('''    const int ne_ = (int)__ldcg(ctl_ + 2), mpad_ = 8 * MT;
    float* buf_ = (float*)(ctl_ + ((8 + 2 * ne_ + 3) & ~3));''', '''    constexpr int mpad_ = 8 * MT;
    float* buf_ = (float*)(ctl_ + rs);''')
rep('''    asm volatile("cp.async.wait_all;" ::: "memory");
    for (int idx = lane; idx < NI; idx += 32) {
      float *pa, *pb; ext_slice(idx, pa, pb);
      __stcg((float2*)pa, make_float2(0.f, 0.f)); __stcg((float2*)pb, make_float2(0.f, 0.f));
    }
    __syncwarp();''', '''    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();''')
# host: row-based control block + offset; dispatch passes it in base >> 8
a = src.index('\ndef ext_ctl(rows, cols, hb, lb, base, N, MT, CS):')
b = src.index('\ndef plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):')
src = src[:a] + '''
def ext_ctl(rows, cols, hb, lb, base, N, MT, CS):
    """rd EXT control block (v3): [flag, consumed, escaped rows, escape CTAs, mpad, buffer offset, 0, 0], row table
    (row | start << 13, rows + 1 words), escapes sorted by row (col, true bf16 | decoded bf16 << 16; decoded = sign |
    window base, true low byte), then the zeroed FP32 buffer [N][8 MT] (16-byte aligned). Returns (block, offset)."""
    order = torch.argsort(rows.long() * 8192 + cols.long())
    rows, cols, hb, lb = rows[order].long(), cols[order].long(), hb[order].long(), lb[order].long()
    ne = int(rows.numel())
    urow, cnt = torch.unique_consecutive(rows, return_counts=True)
    nr = int(urow.numel())
    start = torch.zeros(nr + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    rinfo = torch.cat([urow, torch.zeros(1, dtype=torch.long)]) | (start << 13)
    w_ = (hb << 8) | lb
    v_ = (((hb & 0x80) | (int(base) & 0x7F)) << 8) | lb
    roff = (8 + nr + 1 + 1) & ~1
    boff = (roff + 2 * ne + 3) & ~3
    blk = torch.zeros(boff + N * 8 * MT, dtype=torch.int64)
    blk[:6] = torch.tensor([0, 0, nr, 8 * CS, 8 * MT, boff])
    blk[8:8 + nr + 1] = rinfo
    blk[roff:roff + 2 * ne] = torch.stack([cols, w_ | (v_ << 16)], dim=1).flatten()
    return torch.where(blk >= 2**31, blk - 2**32, blk).to(torch.int32).contiguous(), boff
''' + src[b:]
rep('''                          st["plans"][key] = ext_ctl(r_, c_, h_, l_, comp["base"], Sl * 16, ch[1], ch[4]).to(dev)''',
    '''                          blk_, boff_ = ext_ctl(r_, c_, h_, l_, comp["base"], Sl * 16, ch[1], ch[4])
                          st["plans"][key] = blk_.to(dev)
                          st.setdefault("ext_boff", {})[key] = boff_''')
rep('''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
    '''        if (d9 >> 42) & 1:   # EXT: FP32 correction buffer offset (words) in base >> 8
            base = base | (st["ext_boff"][(layer + ("_s" if sliced else ""), ch)] << 8)
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')
open('scratch/runs31/sub_v115ext3.py', 'w').write(src)
print(len(src))
