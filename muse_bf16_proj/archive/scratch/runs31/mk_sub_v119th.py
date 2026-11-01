# Build scratch/runs31/sub_v119th.py = sub_v118u + TH (rd_run code bit 50): the rd kernel over token tiles of MT * 8 rows
# along blockIdx.y, so an m = 16 rd configuration runs m = 32 as two concurrent 16-token halves (o: its 12.6 MB of W
# is read from DRAM once and hit in L2 by the other half). Candidates: o m = 32 twins of the o m = 16 picks.
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else 'scratch/runs31/sub_v118u.py'
DST = sys.argv[2] if len(sys.argv) > 2 else 'scratch/runs31/sub_v119th.py'
MOD = sys.argv[3] if len(sys.argv) > 3 else 'muse_proj_v119th'
src = open(SRC).read()
n0 = len(src)

def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)

# 1. kernel: shadow x / out / m by the blockIdx.y token tile
sub1('''OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4, int rs = 0) {
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)''',
'''OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x_th_,
                                                __nv_bfloat16* __restrict__ out_th_, const uint32_t* __restrict__ esc,
                                                int m_th_, int N, int K, int KB, uint32_t base4, int rs = 0) {
  // TH (rd_run code bit 50): token tile blockIdx.y of MT * 8 rows (m = 32 as two m = 16 halves of one launch)
  const __nv_bfloat16* __restrict__ x = x_th_ + (size_t)blockIdx.y * (MT * 8) * K;
  __nv_bfloat16* __restrict__ out = out_th_ + (size_t)blockIdx.y * (MT * 8) * N;
  const int m = gridDim.y > 1 ? min(m_th_ - (int)blockIdx.y * (MT * 8), MT * 8) : m_th_;
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)''')

# 2. host: code bit 50 -> grid.y = token tiles; the rest of the code selects the instantiation as before
sub1('''void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);''',
'''void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9in_) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int64_t D9 = D9in_ & ~(1LL << 50);   // code bit 50 (TH): token tiles of MT * 8 rows over grid.y
  const unsigned TY_ = ((D9in_ >> 50) & 1) ? (unsigned)((m + 8 * MT - 1) / (8 * MT)) : 1u;''')
sub1('''    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; }        \\
    cudaLaunchConfig_t lc = {};                                                                                      \\
    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\''',
'''    if (cs == 1) { kf<<<dim3(strips / rt, TY_), wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; } \\
    cudaLaunchConfig_t lc = {};                                                                                      \\
    lc.gridDim = dim3((unsigned)(strips / rt * cs), TY_); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \\''')
sub1('''    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32 + ((opt_ & 4194304) ? 64 : 0) + ((opt_ & 8388608) ? 32 : 0), smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } \\
    cudaLaunchConfig_t lc = {};                                                                                      \\
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim''',
'''    if (cs == 1) { kf<<<dim3(strips_ / wr_, TY_), wk * wr_ * 32 + ((opt_ & 4194304) ? 64 : 0) + ((opt_ & 8388608) ? 32 : 0), smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } \\
    cudaLaunchConfig_t lc = {};                                                                                      \\
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs), TY_); lc.blockDim''')

# 3. candidates: o m = 32 TH twins of the o m = 16 picks (bit 50 is ignored by the plan code)
TH = 1 << 50
old_c = "    ('o', 32): [('ol', 32)],"
sub1(old_c, f"    ('o', 32): [('ol', 32), ('rd', 2, 4, 4, 1, {274886299745 | TH}), ('rd', 2, 4, 4, 1, {8392801 | TH})],")

# 4. module name
import re
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), 'module', mods[0], '->', MOD)
