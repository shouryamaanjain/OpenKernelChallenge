# p378 (on v373): attn_kernel ONEH (decode1 sliding) pair merge split by head: warp pairs (2k, 2k+1) exchange halves -- the even warp
# combines and pushes head 2t, the odd warp head 2t+1 (before: the odd warp handed both heads to the even warp, which combined both
# and pushed 2 x 36 stores alone). Halves the serial combine / l-reduction / push of each pushing warp.
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {')
b = src.index('__global__', a + 100)
k = src[a:b]
def rep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (old, n)
    k = k.replace(old, new)
i0 = k.index("  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys")
i1 = k.index("  // ---- 4. push this warp's partial rows to the CTAs that merge them")
old_block = k[i0:i1]
new_block = '''  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: each warp hands its partner the head the partner
    // pushes (even warp: head 2t, odd warp: head 2t + 1) and combines its own
    if (!(L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2)) __syncthreads();
    float* cbase = reinterpret_cast<float*>(tiles + 2 * TILE * 256);
    const int oc = (warp & 1) ^ 1, mc = warp & 1;   // head handed over / head kept
    float* my = cbase + (warp * 32 + lane) * 12;
    #pragma unroll
    for (int dm = 0; dm < 4; dm++) { my[2 * dm] = a1.o[dm][oc]; my[2 * dm + 1] = a1.o[dm][oc + 2]; }
    my[8] = a1.m[oc]; my[9] = a1.l[oc];
    named_bar(1 + (warp >> 1), 64);
    const float* pt = cbase + ((warp ^ 1) * 32 + lane) * 12;
    const float mb = pt[8], lb = pt[9];
    const float mn = fmaxf(a1.m[mc], mb);
    const float wa = (a1.m[mc] == -INFINITY) ? 0.f : ex2(a1.m[mc] - mn), wb = (mb == -INFINITY) ? 0.f : ex2(mb - mn);
    a1.m[mc] = mn;
    a1.l[mc] = a1.l[mc] * wa + lb * wb;
    #pragma unroll
    for (int dm = 0; dm < 4; dm++) {
      a1.o[dm][mc] = a1.o[dm][mc] * wa + pt[2 * dm] * wb;
      a1.o[dm][mc + 2] = a1.o[dm][mc + 2] * wa + pt[2 * dm + 1] * wb;
    }
  }
'''
k = k[:i0] + new_block + k[i1:]
rep('''    if (!ONEH || !(warp & 1))
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      float l = a1.l[c];''', '''    #pragma unroll
    for (int c = 0; c < 2; c++) {
      if (ONEH ? c != (warp & 1) : (warp & 1) != 0) continue;   // ONEH: each warp its own head; else the even warps both
      float l = a1.l[c];''')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
