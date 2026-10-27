"""moe8 + unpooler warming (v199): once the producer warp has issued its last stage it is idle, and the DRAM is
underused in moe8's tail (CTAs finish at different times): it warms this CTA's 1/G share of the next kernel's
unpooler weights into L2 with one real 4-byte load per 32-byte sector (prefetch instructions do not stick).
dev/moe8_src_pre_pf.py -> dev/moe8_src_uw.py. Params uw / uw_bytes (0: off)."""
D = "/home/ubuntu/okc-work/muse_decode_layer/dev/"
s = open(D + "moe8_src_pre_pf.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:200])
    s = s.replace(old, new)


rep("""  int dynpct;
  int* pool;
};""", """  int dynpct;
  int* pool;
  const uint8_t* uw;   // > 0 bytes: the next kernel's weights, warmed into L2 by the idle producer warp at the end
  long long uw_bytes;
};""")
rep("""        claim_finish();
        if (ui == UL_END) break;
      }
    }
    __syncwarp();
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");""", """        claim_finish();
        if (ui == UL_END) break;
      }
    }
    __syncwarp();
    if (p.uw_bytes > 0) {   // warm this CTA's share of the next kernel's weights: one 4-byte load per 32-byte sector
      const long long ns = p.uw_bytes >> 5, s0 = ns * blockIdx.x / gridDim.x, s1 = ns * (blockIdx.x + 1) / gridDim.x;
      unsigned acc = 0;
      for (long long q = s0 + lane; q < s1; q += 32) {
        unsigned v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p.uw + (q << 5)) : "memory");
        acc ^= v;
      }
      if (acc == 0x9E3779B9u && p.T < 0) p.z[0] = 0.f;   // never: keeps the loads
    }
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");""")
# host: pass the warming range in through the amask tensor's slot? -> a separate setter (no signature change)
rep("""void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  m8::Params p = {};""", """static const uint8_t* g_uw = nullptr;
static long long g_uw_bytes = 0;
void moe8_warm(torch::Tensor w, int64_t bytes) {   // the weights the next kernel reads (0 bytes: off)
  g_uw = bytes > 0 ? (const uint8_t*)w.data_ptr() : nullptr;
  g_uw_bytes = bytes;
}
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  m8::Params p = {};
  p.uw = g_uw; p.uw_bytes = g_uw_bytes;""")
rep("""void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
\"\"\"""", """void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
void moe8_warm(torch::Tensor w, int64_t bytes);
\"\"\"""")
open(D + "moe8_src_uw.py", "w").write(s)
print("wrote", D + "moe8_src_uw.py", len(s))
