"""v426 LOCK: an expert with more than FT_T (64) tokens becomes several fat jobs, and each job streamed the expert's
weights again (ncu: v32 +28 MB per such expert). LOCK splits such an expert's tokens EVENLY over its jobs (same N ->
same per-stage time) and places FILLER jobs between consecutive members so that the phase-A cost offset between their
starts is a multiple of one CTA's stream-K share W = total / G: the twin jobs then sit at the same relative position in
two CTAs' ranges, run in lockstep, and the second read of every phase-A weight stage coalesces in L2 with the first.
Fillers: the best subset (size 0..3) of the first K = 12 unused non-group jobs (warp 0 in route(), lanes split the
search by smallest element; residues mod W, no divisions in the loop). Phase B keeps the same order (not aligned).
Needs v424 (RTC: WGS_COST). Runtime gate p.lock (okc_set_lock; knob _XLOCK, default 1); -DOKC_LOCK=1 via _XRTC_ON.
usage: python dev/build_v426.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
full = open(src_f).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1, where="cuda"):
    global src, full
    if where == "cuda":
        n = src.count(old); assert n == cnt, (n, cnt, old[:120]); src = src.replace(old, new)
    else:
        n = full.count(old); assert n == cnt, (n, cnt, old[:120]); full = full.replace(old, new)


rep("#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n", "#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n#ifndef OKC_LOCK\n#define OKC_LOCK 0\n#endif\n")
rep("unsigned long long wgsPA, wgsPB;\n", "unsigned long long wgsPA, wgsPB;\nint lock;\n")
rep("__device__ void route(const Params& p, Smem& S) {\n",
    "__device__ void lock_order(const Params& p, Smem& S, int lane);\n__device__ void route(const Params& p, Smem& S) {\n")
rep("""for (int q = 0; q < nfj; ++q) {
S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
}""", """for (int q = 0; q < nfj; ++q) {
int cq = min(FT_T, tot - q * FT_T), sq = off + q * FT_T;
#if OKC_LOCK
if (p.lock > 0 && nfj > 1) { const int b_ = tot / nfj, r_ = tot % nfj; cq = b_ + (q < r_ ? 1 : 0); sq = off + q * b_ + min(q, r_); }   // v426: even split
#endif
S.jE[fj + q] = lane; S.jS[fj + q] = sq; S.jC[fj + q] = cq;
}""")
rep("""if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
__syncwarp();
#if !OKC_WGS
int pos = 0;""", """if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
__syncwarp();
#if OKC_LOCK
if (p.lock > 0) lock_order(p, S, lane);   // v426
#endif
#if !OKC_WGS
int pos = 0;""")
LOCK_FN = r"""
#if OKC_LOCK
__device__ void lock_order(const Params& p, Smem& S, int lane) {   // v426 LOCK: lockstep placement of a split expert's jobs
const int nf = S.njF, nj = S.njF + S.njS, G = (int)gridDim.x;
bool g = false;
for (int j = lane + 1; j < nf; j += 32) g |= S.jE[j] == S.jE[j - 1];
if (!__any_sync(0xffffffffu, g)) return;
uint32_t ca = 0;
for (int j = lane; j < nj; j += 32) ca += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) ca += __shfl_xor_sync(0xffffffffu, ca, d);
const uint32_t W = ca / (uint32_t)G;
if (W == 0) return;
for (int j = lane; j < nj; j += 32) {
S.wcpB[j] = S.jE[j] | (S.jC[j] << 5) | (S.jS[j] << 12);   // packed originals (wcpB is rebuilt by wgs_prefix)
S.wcp[j] = (j < nf && ((j > 0 && S.jE[j] == S.jE[j - 1]) || (j + 1 < nf && S.jE[j + 1] == S.jE[j]))) ? 1 : 0;
}
__syncwarp();
unsigned long long u0 = 0, u1 = 0;   // used jobs (nj <= JMAX <= 128), warp-uniform
int pos = 0;
constexpr int K = 12;
for (int j = 0; j < nf;) {
if (!S.wcp[j]) { ++j; continue; }
int n = 1;
while (j + n < nf && S.jE[j + n] == S.jE[j]) ++n;
for (int m = 0; m < n; ++m) {
const int mj = j + m;
if (lane == 0) S.jrow[pos] = mj;
++pos;
if (mj < 64) u0 |= 1ull << mj; else u1 |= 1ull << (mj - 64);
if (m == n - 1) break;
// pool: the first K unused non-group jobs; residues of their phase-A costs mod W
int npool = 0;
for (int b = 0; b < nj && npool < K; b += 32) {
const int jj = b + lane;
const bool ok = jj < nj && !S.wcp[jj] && !(((jj < 64 ? u0 >> jj : u1 >> (jj - 64)) & 1ull));
const unsigned bal = __ballot_sync(0xffffffffu, ok);
const int rk = npool + __popc(bal & ((1u << lane) - 1u));
if (ok && rk < K) { S.dync[rk] = jj; S.dync[K + rk] = (int)((((uint32_t)WGS_COST(S, 0, S.jC[jj])) << 9) % W); }
npool = min(K, npool + __popc(bal));
}
__syncwarp();
const uint32_t r0 = ((((uint32_t)WGS_COST(S, 0, S.jC[mj])) << 9) % W);
uint32_t rr[K];
#pragma unroll
for (int i = 0; i < K; ++i) rr[i] = i < npool ? (uint32_t)S.dync[K + i] : 0u;
auto dist = [&](uint32_t s) -> uint32_t { while (s >= W) s -= W; return min(s, W - s); };
uint32_t best = lane == 0 ? dist(r0) : 0xffffffffu;
int bm = 0;   // bit mask over pool slots
if (lane < npool) {
const uint32_t sa = r0 + rr[lane];
{ const uint32_t d1 = dist(sa); if (d1 < best) { best = d1; bm = 1 << lane; } }
#pragma unroll 1
for (int a = lane + 1; a < npool; ++a) {
const uint32_t sb = sa + rr[a];
{ const uint32_t d2 = dist(sb); if (d2 < best) { best = d2; bm = (1 << lane) | (1 << a); } }
#pragma unroll 1
for (int c = a + 1; c < npool; ++c) {
const uint32_t d3 = dist(sb + rr[c]);
if (d3 < best) { best = d3; bm = (1 << lane) | (1 << a) | (1 << c); }
}
}
}
#pragma unroll
for (int d = 16; d > 0; d >>= 1) {
const uint32_t ob = __shfl_xor_sync(0xffffffffu, best, d);
const int om = __shfl_xor_sync(0xffffffffu, bm, d);
if (ob < best || (ob == best && om < bm)) { best = ob; bm = om; }
}
for (int i = 0; i < npool; ++i)
if ((bm >> i) & 1) {
const int fj = S.dync[i];
if (lane == 0) S.jrow[pos] = fj;
++pos;
if (fj < 64) u0 |= 1ull << fj; else u1 |= 1ull << (fj - 64);
}
__syncwarp();
}
j += n;
}
for (int jj = 0; jj < nj; ++jj)
if (!(((jj < 64 ? u0 >> jj : u1 >> (jj - 64)) & 1ull))) { if (lane == 0) S.jrow[pos] = jj; ++pos; }
__syncwarp();
for (int k = lane; k < nj; k += 32) {
const int w = S.wcpB[S.jrow[k]];
S.jE[k] = w & 31; S.jC[k] = (w >> 5) & 127; S.jS[k] = w >> 12;
}
for (int i = lane; i < 2 * K; i += 32) S.dync[i] = 0;
__syncwarp();
}
#endif
"""
rep("""#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif
""", """#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif
""" + LOCK_FN)
rep("void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\n",
    "void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\n"
    "static int g_okc_lock = 0;   // v426 LOCK\nvoid okc_set_lock(int64_t v) { g_okc_lock = (int)v; }\n")
rep("p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\n", "p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\np.lock = g_okc_lock;\n")
full = full[:_a] + src + full[_b:]
rep("void okc_set_costs(int64_t pa, int64_t pb);\n'''", "void okc_set_costs(int64_t pa, int64_t pb);\nvoid okc_set_lock(int64_t v);\n'''", where="py")
rep('"okc_set_ytok", "okc_set_costs"],', '"okc_set_ytok", "okc_set_costs", "okc_set_lock"],', where="py")
rep('''_XRTC = {}   # v424''', '''_XLOCK = int(os.environ.get("MUSE_XLOCK", "1"))   # v426: lockstep placement of a > 64-token expert's jobs (0 = off)
_XRTC = {}   # v424''', where="py")
rep(''' + (("-DOKC_RTC=1",) if _XRTC_ON else ())''', ''' + (("-DOKC_RTC=1", "-DOKC_LOCK=1") if _XRTC_ON else ())''', where="py")
rep('''    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
''', '''    xsf = xsf + (("-DOKC_RTC=1", "-DOKC_LOCK=1") if (_XRTC_ON and xs["sfx"]) else ())   # v424 / v426
''', where="py")
rep('''        xe.okc_set_costs(''', '''        xe.okc_set_lock(_XLOCK)   # v426
        xe.okc_set_costs(''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
