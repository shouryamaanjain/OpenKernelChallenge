"""Add an L2 warmer to a layer build: python build_warm.py base.py out.py tag

A one-warp-per-SM kernel on a side stream touches one 4-byte word in every 32-byte sector of the unpooler's weight
buffer while the moe kernel runs (plain loads leave the lines resident in L2; prefetch instructions do not, and the
moe kernel streams its weights evict_first, so the warmed lines survive it). The unpooler GEMM then reads them from
L2. Knobs: _WARM (0 off, 1 on), _WARM_G (CTAs), _WARM_U (loads in flight per lane), _WARM_MODE (0 plain .cg,
1 evict_last hint), _WARM_MIN_T (smallest T warmed)."""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()

KERN = r'''
// L2 warmer (side stream): one 4-byte load per 32-byte sector of [base, base + nsec * 32). One warp per CTA and few
// registers so it co-resides with the moe kernel (384 threads x 168 registers leave exactly one 32-register warp).
template <int U>
__global__ void __launch_bounds__(32, 1) l2warm_kernel(const unsigned* __restrict__ base, long long nsec, unsigned* sink, int mode) {
  const long long nthr = (long long)gridDim.x * 32;
  long long s = (long long)blockIdx.x * 32 + threadIdx.x;
  unsigned acc = 0;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  for (; s + (U - 1) * nthr < nsec; s += U * nthr) {
    unsigned v[U];
    if (mode == 1) {
#pragma unroll
      for (int j = 0; j < U; j++)
        asm volatile("ld.global.cg.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v[j]) : "l"(base + 8 * (s + j * nthr)), "l"(pol));
    } else {
#pragma unroll
      for (int j = 0; j < U; j++)
        asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(base + 8 * (s + j * nthr)));
    }
#pragma unroll
    for (int j = 0; j < U; j++) acc ^= v[j];
  }
  for (; s < nsec; s += nthr) {
    unsigned v;
    asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(base + 8 * s));
    acc ^= v;
  }
  if (acc == 0x9E3779B9u && sink != nullptr) *sink = acc;   // keeps the loads
}

void l2warm(torch::Tensor buf, int64_t off_bytes, int64_t nbytes, int64_t grid, int64_t unroll, int64_t mode) {
  const unsigned* base = (const unsigned*)((const char*)buf.data_ptr() + off_bytes);
  const long long nsec = nbytes / 32;
  auto st = at::cuda::getCurrentCUDAStream();
  if (unroll >= 16) l2warm_kernel<16><<<(int)grid, 32, 0, st>>>(base, nsec, nullptr, (int)mode);
  else if (unroll >= 8) l2warm_kernel<8><<<(int)grid, 32, 0, st>>>(base, nsec, nullptr, (int)mode);
  else l2warm_kernel<4><<<(int)grid, 32, 0, st>>>(base, nsec, nullptr, (int)mode);
}
'''

# 1. kernel at the end of the main CUDA source (just before CPP_SRC)
i = s.index('\n"""\n\nCPP_SRC = """')
s = s[:i] + "\n" + KERN + s[i:]
# 2. declaration + exported function
old = 'void bnd5(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,\n          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);\n"""'
assert s.count(old) == 1
s = s.replace(old, old[:-4] + '\nvoid l2warm(torch::Tensor buf, int64_t off_bytes, int64_t nbytes, int64_t grid, int64_t unroll, int64_t mode);\n"""')
old = '"bnd4", "bnd5", "lts_run"]'
assert s.count(old) == 1
s = s.replace(old, '"bnd4", "bnd5", "lts_run", "l2warm"]')
# 3. knobs
old = "\ndef kernel_fn(data, st):\n"
assert s.count(old) == 1
s = s.replace(old, "\n_WARM = 1\n_WARM_G = 132\n_WARM_U = 16\n_WARM_MODE = 0\n_WARM_MIN_T = 1\n_WARM_STREAM = [None]\n" + old)


# 4. fork before moeprep / the moe kernel, join at the end
old = "    assert T <= SIB_MAX_M\n"
assert s.count(old) == 1
s = s.replace(old, old + '''    wst = None
    if _WARM and T >= _WARM_MIN_T:
        if T <= 8:
            wbuf = st["unpooler_t"]
            wbytes = (nf // 128) * (D_EXPERT // 64) * 16384
        elif T <= GEMV_MAX_T:
            wbuf = st["unp_c"][0]
            wbytes = wbuf.numel() * wbuf.element_size()
        else:
            ch = st["lt"].get(("unp", T))
            wbuf = st[_LT_W["unp"] + "_T"] if (ch is not None and ch[0] & 1) else st[_LT_W["unp"]]
            wbytes = wbuf.numel() * wbuf.element_size()
        if _WARM_STREAM[0] is None:
            _WARM_STREAM[0] = torch.cuda.Stream(device=dev)
        wst = _WARM_STREAM[0]
        wst.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(wst):
            ext.l2warm(wbuf, 0, wbytes, _WARM_G, _WARM_U, _WARM_MODE)
''')
old = "    return hid, s2, ids\n"
assert s.count(old) == 1
s = s.replace(old, "    if wst is not None:\n        torch.cuda.current_stream().wait_stream(wst)\n" + old)
# 5. module names
s = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
