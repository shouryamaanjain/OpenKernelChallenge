"""sub_v42 = sub_v41 + next-GEMV L2 prefetch: after a GEMV's producer issues its last weight copy it prefetches into L2
the first tiles that the same CTA index will stream in the NEXT GEMV (qkv -> o-proj, o-proj -> pooler); the moe
kernel's producer does the same for the unpooler after its last emit. Those phases (attention, boundary, moe tail)
leave DRAM idle; the main weight streams are evict_first, so the prefetched lines survive."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v41.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v42.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe"):
    s = s.replace(f'"muse_layer_v41{a}"', f'"muse_layer_v42{a}"')
# helper in main module
sub1("DEV uint64_t pol_evict_first() {", """DEV void prefetch_l2(const void* src, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
// next-GEMV prefetch: the first `per` tiles of CTA blockIdx.x's range [U b / G, U (b + 1) / G) in a GEMV of U tiles
DEV void prefetch_next(const unsigned char* base, int stride, int bytes, int U, int per) {
    if (!base || per <= 0) return;
    const int G = gridDim.x, b = blockIdx.x;
    const int v0 = (int)((long)U * b / G), v1 = (int)((long)U * (b + 1) / G);
    for (int q = 0; q < per && v0 + q < v1; q++) prefetch_l2(base + (size_t)(v0 + q) * stride, (uint32_t)bytes);
}
DEV uint64_t pol_evict_first() {""")
# wgemm + wgemmc kernels: params and the call after the producer loop (2 kernels)
for kern, tail in (("wgemm_kernel", "                tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);\n            }\n        }\n        return;\n    }"),
                   ("wgemmc_kernel", "                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);\n            }\n        }\n        return;\n    }")):
    sub1(tail, tail.replace("            }\n        }\n        return;\n    }", "            }\n            prefetch_next(pf_base, pf_stride, pf_bytes, pf_units, pf_per);\n        }\n        return;\n    }"))
sub1("""wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {""",
     """wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* pf_base, int pf_stride, int pf_bytes, int pf_units, int pf_per) {""")
sub1("""              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x) {""",
     """              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              const unsigned char* pf_base, int pf_stride, int pf_bytes, int pf_units, int pf_per) {""")
# launchers
sub1("""static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew) {""", """static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, const unsigned char* pfb, int pfs, int pfy, int pfu, int pfp) {""")
sub1("""    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
}
void wgemm(""", """    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, pfb, pfs, pfy, pfu, pfp);
}
void wgemm(""")
sub1("""static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {""",
     """static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x,
                          const unsigned char* pfb, int pfs, int pfy, int pfu, int pfp) {""")
sub1("""    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);""",
     """    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x,
               pfb, pfs, pfy, pfu, pfp);""")
# host fns: add pf params
sub1("""void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew) {""", """void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor pf, int64_t pfs, int64_t pfy, int64_t pfu, int64_t pfp) {
    const unsigned char* pfb = pf.numel() > 0 ? (const unsigned char*)pf.data_ptr() : nullptr;""")
sub1("""void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {""", """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pf, int64_t pfs, int64_t pfy, int64_t pfu, int64_t pfp) {
    const unsigned char* pfb = pf.numel() > 0 ? (const unsigned char*)pf.data_ptr() : nullptr;""")
import re
s, n1 = re.subn(r"(wgemm_launch<\d+, \d+>\(xm, wp, o0, o1, T, \(int\)N, K, \(int\)N0, \(int\)N1, zp, zn4, \(int\)prew)\);",
                r"\1, pfb, (int)pfs, (int)pfy, (int)pfu, (int)pfp);", s)
s, n2 = re.subn(r"(wgemmc_launch<\d+, \d+>\(xm, wp, o0, o1, T, \(int\)N, K, \(int\)N0, \(int\)N1, zp, zn4, \(int\)prew, eo, es, xr)\);",
                r"\1, pfb, (int)pfs, (int)pfy, (int)pfu, (int)pfp);", s)
assert n1 == 4 and n2 == 4, (n1, n2)
sub1("void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);",
     "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pf, int64_t pfs, int64_t pfy, int64_t pfu, int64_t pfp);")
sub1("void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);",
     "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor pf, int64_t pfs, int64_t pfy, int64_t pfu, int64_t pfp);")
# moe kernel: unpooler prefetch after the producer's last emit
sub1("  int rik;                    // route in-kernel (M <= 32)\n",
     "  int rik;                    // route in-kernel (M <= 32)\n"
     "  const uint8_t* pf_base;     // next GEMV (unpooler) tiles to prefetch into L2 after the last emit\n"
     "  int pf_units, pf_per;\n")
sub1("""  const int slot = n % NSLOT;
  mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
  descs[slot].kind = 0;""", """  if (p.pf_base && p.pf_per > 0) {  // the unpooler's first tiles for this CTA index, into L2 while the experts finish
    const int G = gridDim.x, b = blockIdx.x;
    const int v0 = (int)((long)p.pf_units * b / G), v1 = (int)((long)p.pf_units * (b + 1) / G);
    for (int q = 0; q < p.pf_per && v0 + q < v1; q++)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p.pf_base + (size_t)(v0 + q) * 16384), "r"(16384) : "memory");
  }
  const int slot = n % NSLOT;
  mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
  descs[slot].kind = 0;""")
sub1("""                 torch::Tensor logits, torch::Tensor rbias, int64_t rik) {
  Params p;""", """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor pf, int64_t pf_units, int64_t pf_per) {
  Params p;
  p.pf_base = pf.numel() > 0 ? (const uint8_t*)pf.data_ptr() : nullptr;
  p.pf_units = (int)pf_units;
  p.pf_per = (int)pf_per;""")
sub1("""                 torch::Tensor logits, torch::Tensor rbias, int64_t rik);""",
     """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor pf, int64_t pf_units, int64_t pf_per);""")
# python call sites
E = 'st["nozb"][:0]'
sub1('''        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)''',
     '''        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10,
                   st["o_t"], 16384, 16384, (HIDDEN // 128) * (1024 // 64), _PF_O)''')
sub1('''        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 6)''',
     '''        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 6,
                  st["pr_c"][0], 13312, 12416, ((D_EXPERT + 2 * N_EXPERTS) // 128) * (HIDDEN // 64), _PF_P)''')
sub1('''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)''',
     '''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW,
                   ''' + E + ''', 0, 0, 0, 0)''')
sub1('''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''',
     '''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, ''' + E + ''', 0, 0, 0, 0)''')
sub1('''                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               logits, st["router_bias"], 1)''', '''                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               logits, st["router_bias"], 1, st["unpooler_t"], (nf // 128) * (D_EXPERT // 64), _PF_U)''')
sub1('''                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               pr, st["router_bias"], 0)''', '''                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               pr, st["router_bias"], 0, ''' + E + ''', 0, 0)''')
sub1('_PREW = int(os.environ.get("MUSE_PREW", "2"))', '_PREW = int(os.environ.get("MUSE_PREW", "2"))\n_PF_O = int(os.environ.get("MUSE_PF_O", "8"))\n_PF_P = int(os.environ.get("MUSE_PF_P", "4"))\n_PF_U = int(os.environ.get("MUSE_PF_U", "4"))')
open(OUT, "w").write(s)
print("wrote", OUT)
