# p371: attn_kernel ONEH (decode1 sliding): only warps 0, 1 compute (tiles 0, 1), so only warp 0 holds a partial after the pair
# merge -- warp 2 used to pair-merge and push an EMPTY partial too (2x the DSMEM stores, owners summed 32 contributions with
# half of them zero). Now: ONEH pushes from warp 0 only, slot = rank, NC = C; warps 2, 3 skip the pair merge.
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
rep('  const int NC = C * WPR;                        // contributions per row',
    '  const int NC = ONEH ? C : C * WPR;             // contributions per row (ONEH: one pushing warp per CTA)')
rep('''  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's''',
    '''  if (ONEH && warp < 2) {   // warps 0, 1 hold halves of the same rows' keys: warp 1's (O, m, l) joins warp 0's''')
rep('''    if (!ONEH || !(warp & 1))
    #pragma unroll
    for (int c = 0; c < 2; c++) {''', '''    if (ONEH ? warp == 0 : !(warp & 1))
    #pragma unroll
    for (int c = 0; c < 2; c++) {''')
rep('''      const uint32_t dst = map_rank(rx_base + (((rank * 2 + (warp >> 1)) * nmine_max + ri) * PSTR_H1) * 4, d);''',
    '''      const uint32_t dst = map_rank(rx_base + (((ONEH ? rank : rank * 2 + (warp >> 1)) * nmine_max + ri) * PSTR_H1) * 4, d);''')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
