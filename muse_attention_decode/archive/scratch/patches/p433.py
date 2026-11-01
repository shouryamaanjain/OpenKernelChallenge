# p433: attn8q prologue decoupling: the consumers no longer wait for the gatherer to finish issuing its prologue
# gathers (~1.4 us of LSU-bound cp.async issue). Barrier 1 (q staging consumed) and the Q8/ones-rows barrier become
# consumer-only (512 threads; + warp 16's early arrival after the mbarrier inits on barrier 2); the gatherer joins
# barrier 1 only when it must copy the new rows (has_new). usage: p433.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
body = s[k0:k1]
def rep(a, b, cnt=1):
    global body
    assert body.count(a) == cnt, (body.count(a), a[:140])
    body = body.replace(a, b)
rep("""    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
""", """    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  if (warp_id == 16) named_arrive(2, 512 + 32);   // the inits above -> the consumers (barrier 2 below)
""")
rep("""  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();
""", """  if (!is_gather) {
    named_bar(1, has_new ? NTQ : 512);    // the q staging (overlapping the V^T buffers) is consumed (+ the gatherer: new rows ready)
    for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
      reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    fence_async_smem();   // Q8 and the ones rows are read by wgmma
    named_bar(2, 512 + 32);   // consumers + warp 16's arrival after the mbarrier inits
  } else if (has_new) {
    named_bar(1, NTQ);    // the consumers wrote the new rows (newkv)
  }
""")
s = s[:k0] + body + s[k1:]
open(dst, "w").write(s)
print("wrote", dst)
