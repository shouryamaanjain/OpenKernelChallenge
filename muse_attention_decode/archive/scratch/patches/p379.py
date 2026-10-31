# p379 (on v373): decode full up-front sort (STAGES == 3, sorted mode): the histogram pass keeps each entry's rank within its
# warp's bucket (the atomic's return value) in the entry's top 10 bits (slots < 2^22, ranks < 2^10), so the scatter pass needs
# no atomics: position = the warp's bucket base + rank (it took 4.6 us of local d32f's 12 us sort; the histogram 2.7 us).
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
rep('''    const int bsh = p.bshift;
    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    __syncthreads();''', '''    const int bsh = p.bshift;
    const bool rk = p.sortrk;   // slots < 2^22: the bucket rank rides in the entry's top 10 bits
    if (rk) {
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; raw[k] = e | (atomicAdd(&wh[e >> bsh], 1) << 22); }
    } else {
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    }
    __syncthreads();''')
rep('''    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&wh[e >> bsh], 1)] = e; }
    __syncthreads();''', '''    if (rk) {
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int v = raw[k], e = v & 0x3fffff; sbuf[wh[e >> bsh] + ((unsigned)v >> 22)] = e; }
    } else {
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&wh[e >> bsh], 1)] = e; }
    }
    __syncthreads();''')
src = src[:a] + k + src[b:]
old = "  int bshift;        // page index >> bshift = bucket (< 64)\n};"
assert src.count(old) == 1
src = src.replace(old, "  int bshift;        // page index >> bshift = bucket (< 64)\n  int sortrk;        // sorted mode: cache rows < 2^22 (bucket ranks packed into the entries' top bits)\n};")
old = "    const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;"
assert src.count(old) == 1
src = src.replace(old, old + "\n    p.sortrk = tp < (1 << 22) ? 1 : 0;")
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
