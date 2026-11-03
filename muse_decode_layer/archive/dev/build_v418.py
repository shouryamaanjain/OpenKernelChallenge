"""v418 O2C: T <= 8 o-proj (wgemm, all tiles pre-wait) on 2 CTAs per SM: a wgemm<8, 5> instance with
__launch_bounds__(320, 2) launched when the grid field (prew bits 24-31) exceeds 132 (e.g. 255 CTAs -> 4-5 units each, all
prefetched before the PDL wait), so each SM runs 4 consumer warpgroups on ~8 units instead of 2 on ~9 (the post-wait
compute was ~2 us of serialized units). Knobs: _OGRID / _OGRID8 > 132 select it. usage: python dev/build_v418.py IN OUT"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, cnt, old[:100])
    s = s.replace(old, new)


rep("""template <int TN, int S, bool ZM = false>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(""", """template <int TN, int S, bool ZM = false>
__global__ void __launch_bounds__(320, (S <= 5 ? 2 : 1))
wgemm_kernel(""")
rep("""const int grid = (int)((prew >> 24) & 0xff);
if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
else if (TN == 8) wgemm_launch<8, 6>""", """const int grid = (int)((prew >> 24) & 0xff);
if (TN == 8 && grid > 132) wgemm_launch<8, 5>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);   // v418 O2C
else if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
else if (TN == 8) wgemm_launch<8, 6>""")
# fl (float4 flush staging) follows 3 * S 8-byte barriers: keep it 16-byte aligned for odd S (no change for even S)
rep("""uint64_t* wfull = empty + S;
unsigned char* fl = (unsigned char*)(wfull + S);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);""",
"""uint64_t* wfull = empty + S;
unsigned char* fl = (unsigned char*)(wfull + S + (S & 1));
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);""")
rep("""constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemm_kernel<TN, S, ZM>;""", """constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + (3 * S + (S & 1)) * 8 + fl_bytes<TN>() + 1024;
auto k = wgemm_kernel<TN, S, ZM>;""")
open(dst, "w").write(s)
print(dst, len(s.encode()))
