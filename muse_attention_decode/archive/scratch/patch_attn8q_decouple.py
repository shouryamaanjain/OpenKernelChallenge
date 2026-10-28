# attn8q: the consumers stop waiting for the gatherer's prologue (only the gatherer waits for their newkv rows); the
# gatherer publishes its barrier inits to the consumers right after its warpgroup barrier. usage: src dst modname
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
k1 = s.index("attn8h_kernel(Params p, int chunk) {", k0)
def rep_after(old, new):
    global s
    i = s.index(old, k0)
    assert i < k1, old[:60]
    s = s[:i] + new + s[i + len(old):]
rep_after("""    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < QPD; tl++) issue_idx(tl);
""", """    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    asm volatile("bar.arrive 3, 640;\\n" ::: "memory");   // ... and published to the consumers (they wait before their loop)
    for (int tl = 0; tl < QPD; tl++) issue_idx(tl);
""")
rep_after("""  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();
""", """  // end of the prologue: the consumers do not wait for the gatherer's prologue (only it waits for their new rows)
  if (is_gather) {
    asm volatile("bar.sync 1, 640;\\n" ::: "memory");   // the consumers' newkv rows (patched into the prologue's tiles)
  } else {
    fence_async_smem();     // this thread's Q8 rows -> async proxy (every consumer's wgmma reads them)
    named_bar(5, 512);      // q staging (overlapping the V^T buffers) consumed, Q8 complete
    asm volatile("bar.arrive 1, 640;\\n" ::: "memory");   // newkv ready for the gatherer
    if ((tid & 127) < 32)   // this warpgroup's V^T rows 64..71: e4m3 ones (row sums of P); the loop's fence + barrier publish them
      reinterpret_cast<uint4*>(vtp + (tid >> 7) * VT_BYTES + 64 * 64)[tid & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    asm volatile("bar.sync 3, 640;\\n" ::: "memory");     // the gatherer's barrier inits (long done)
  }
""")
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
open(dst, "w").write(s)
print("ok", dst)
