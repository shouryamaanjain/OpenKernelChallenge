# Build <dst> = <src: sub_v142.py or a probe built from it> + MX (rd code bit 58, template parameter MX): qkv's 12 extra
# strips (CTAs 132..143 of the 144-CTA rd launch: rows 2112..2303) are stored as BF16 mma.m16n8k16 A fragments and run by
# a decode-free, escape-free loop, so the 12 SMs that host two qkv CTAs no longer carry two CTAs' d9 decode (H200 smtl2:
# single-CTA SMs end at the DRAM-bound line, the doubled ones ~0.77 us later, ALU / issue contention). Costs 0.79 MB more
# DRAM traffic. The other 132 CTAs are unchanged. MX twins of the qkv m=1 / 8 rd candidates (MT 1, WK 16, CS 1, KUC 8,
# no BQ / SWE) join CANDS and RD_XLIST.
#   python3 scratch/runs31/mk_sub_mx.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
B58 = 1 << 58


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


# ---- kernel: device pointer, code bit -> MX, template parameter
TPL = 'template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n__global__ void __launch_bounds__(WR * WK * 32'
sub1(TPL, '''// MX (code bit 58): qkv strips 132..143 as BF16 A fragments, uint4 [u 8][e 12][warp 16][step 4][lane 32] (host mx_pack),
// stored right behind the candidate's escape-record table (esc)
__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }
''' + TPL.replace('int WR = 1>', 'int WR = 1, int MX = 0>'))
m0 = re.search(r'^namespace rd \{', src, re.M); e0 = src.index('}  // namespace rd', m0.start())
body = src[m0.start():e0]
WL = '  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;\n'
k = body.index('int WR = 1, int MX = 0>')
p = body.index(WL, k)
assert body.count(WL, k, body.index('\n}\n', k)) == 1
MXB = r'''  // MX: CTAs 132..143 (qkv's 12 extra strips, which share an SM with a main CTA) stream their strip as BF16 A fragments:
  // 4 x 16 B per lane and unit, 2 units in flight, 4 mma per unit, no decode / escapes; then a 16-warp smem sum (fixed order)
  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8 && S == 1 && RT == 1 && WR == 1 && !(OPT & 8388608) && !BQ && !MINI && !MWX, "MX: qkv m <= 8, WK 16, KUC 8");
    if (blockIdx.x >= 132) {
      const int e = (int)blockIdx.x - 132;
#ifdef RD_TL
      RDT(0)
      if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); rd_tl[blockIdx.x * 8 + 5] = sm_; }
#endif
      constexpr int US = 12 * 16 * 32 * 4;                    // uint4 per unit step
      // the strips ride behind this candidate's record table (gridDim x NW x RD_ESR words, 16 B aligned): per call, no global state
      const uint4* wq_ = (const uint4*)(esc + (size_t)gridDim.x * NW * RD_ESR) + (size_t)(e * 16 + warp) * 128 + lane;   // [u][e][warp][step][lane]
      const bool xin_ = g < m;
      const __nv_bfloat16* xq_ = x + (size_t)(xin_ ? g : 0) * K + warp * 512 + cc * 16;   // k-block 8 warp + u, k 16 cc ..
      float acc_[4] = {0.f, 0.f, 0.f, 0.f};
      uint4 wv_[2][4], xv_[2][2];
#pragma unroll
      for (int b = 0; b < 2; b++) {
#pragma unroll
        for (int j = 0; j < 4; j++) wv_[b][j] = ldw(wq_ + b * US + j * 32);
        xv_[b][0] = xin_ ? ldx(xq_ + b * 64) : make_uint4(0u, 0u, 0u, 0u);
        xv_[b][1] = xin_ ? ldx(xq_ + b * 64 + 8) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const int b = u & 1;
        const uint32_t xr_[8] = {xv_[b][0].x, xv_[b][0].y, xv_[b][0].z, xv_[b][0].w, xv_[b][1].x, xv_[b][1].y, xv_[b][1].z, xv_[b][1].w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t a_[4] = {wv_[b][j].x, wv_[b][j].y, wv_[b][j].z, wv_[b][j].w};
          mma16816(acc_, a_, xr_[2 * j], xr_[2 * j + 1]);
        }
#ifdef RD_TL
        if (u == 0) { RDT(1) }
#endif
        if (u + 2 < 8) {   // refill this buffer after its mma (no register copies; unit u + 1 stays in flight meanwhile)
#pragma unroll
          for (int j = 0; j < 4; j++) wv_[b][j] = ldw(wq_ + (u + 2) * US + j * 32);
          xv_[b][0] = xin_ ? ldx(xq_ + (u + 2) * 64) : make_uint4(0u, 0u, 0u, 0u);
          xv_[b][1] = xin_ ? ldx(xq_ + (u + 2) * 64 + 8) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#ifdef RD_TL
      RDT(2)
#endif
      ((float4*)red)[warp * 32 + lane] = make_float4(acc_[0], acc_[1], acc_[2], acc_[3]);
      __syncthreads();
#ifdef RD_TL
      RDT(3)
#endif
      if (threadIdx.x < 128) {
        const int ln = (int)threadIdx.x >> 2, q = (int)threadIdx.x & 3;
        float v = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < 16; w2++) v += red[(w2 * 32 + ln) * 4 + q];
        const int row = (132 + e) * 16 + (ln >> 2) + ((q >> 1) << 3), tok = 2 * (ln & 3) + (q & 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(v);
      }
#ifdef RD_TL
      RDT(4)
      RDT(6)
      RDT(7)
#endif
      return;
    }
  }
'''
body = body[:p + len(WL)] + MXB + body[p + len(WL):]
src = src[:m0.start()] + body + src[e0:]
sub1('kuc, opt_, wr_>;', 'kuc, opt_, wr_, rd::code_mx(code)>;')
# ---- python: packing + prepare hook
sub1('\ndef compress_bf16(w: torch.Tensor):', '''
def mx_pack(w: torch.Tensor):
    """rd MX (code bit 58): qkv rows 2112..2303 (strips 132..143) as BF16 mma.m16n8k16 A fragments, [u 8][e 12][warp 16]
    [step j 4][lane 32][reg q 4][half 2] (one step's 32 lanes = 512 contiguous B): lane (g, c), step j: reg q =
    W[g + 8 (q & 1)][k], W[..][k + 1] with
    k = 16 c + 4 j + 2 (q >> 1) in k-block 8 warp + u (WK 16, KB 128); the kernel's x pairs use the same k order."""
    N, K = w.shape
    assert N == 2304 and K == 8192, "MX: qkv shape"
    ws = w[2112:].reshape(12, 16, 128, 64)
    dv = w.device
    def ax(n, d):
        s_ = [1] * 7; s_[d] = n
        return torch.arange(n, device=dv).view(s_)
    u, e, wp, j, ln, q, h = ax(8, 0), ax(12, 1), ax(16, 2), ax(4, 3), ax(32, 4), ax(4, 5), ax(2, 6)
    shp = (8, 12, 16, 4, 32, 4, 2)
    row = (ln // 4 + 8 * (q & 1)).expand(shp)
    kk = (16 * (ln % 4) + 4 * j + 2 * (q >> 1) + h).expand(shp)
    kb = (8 * wp + u).expand(shp)
    return ws[e.expand(shp), row, kb, kk].contiguous()


RD_ESR_HOST = 16   # rd escape-record slots per warp (-DRD_ESR)


def compress_bf16(w: torch.Tensor):''')
sub1('''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 24) & 1:   # BQ: 132 CTAs, extra-strip pieces''',
     '''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 58) & 1 and "qkv_mx" not in st:   # MX: BF16 extra strips
                          assert name == "qkv_gate" and not sliced and S == 144 and KB == 128 and WK_ == 16 and CS_ == 1 and WR_ == 1
                          st["qkv_mx"] = mx_pack(w)
                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 24) & 1:   # BQ: 132 CTAs, extra-strip pieces''')
sub1('''                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
                  elif ch[0] == "cg":''', '''                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 58) & 1:   # MX: the packed strips ride behind the record table
                          pl_ = st["plans"][key]
                          assert pl_.dtype == torch.int32 and pl_.numel() == S * WK_ * RD_ESR_HOST, ("MX: record table", pl_.dtype, pl_.numel())
                          st["plans"][key] = torch.cat([pl_.flatten(), st["qkv_mx"].view(torch.int32).flatten().to(pl_.device)]).contiguous()
                  elif ch[0] == "cg":''')
# ---- CANDS / RD_XLIST: MX twins of the qkv m=1 / 8 rd candidates that qualify
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
allrdx = [tuple(int(v) for v in e) for e in re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', src)]
add, nt = [], 0
for key in (('qkv_gate', 1), ('qkv_gate', 8)):
    for c in list(cd[key]):
        if not (c[0] == 'rd' and len(c) > 5 and c[1] == 1 and c[3] == 16 and c[4] == 1 and (c[5] >> 5) & 1):
            continue
        code = c[5]
        if (code >> 24) & 1 or (code >> 37) & 1 or (code >> 35) & 1 or (code >> 36) & 1 or (code >> 11) & 3 or code & B58:
            continue
        ks = [r for r in allrdx if r[:4] == tuple(c[1:5]) and r[5] == code]
        if not ks or ks[0][4] != 8:
            continue
        t = (c[1], c[2], c[3], c[4], 8, code | B58)
        if t not in add: add.append(t)
        cd[key] = list(cd[key]) + [c[:5] + (code | B58,)]; nt += 1
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({t[0]}, {t[1]}, {t[2]}, {t[3]}, {t[4]}, {t[5]})' for t in add), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; MX twins', nt, 'RDX +', len(add))
