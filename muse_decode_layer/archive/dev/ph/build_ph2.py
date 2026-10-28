"""Per-unit stamps inside wgemm_kernel on top of build_ph.py: g_pu[kind][cta][16] = globaltimer when consumer tid 0's
mbar_wait(full[slot]) for unit i (< 16) returned, and g_pd[kind][cta][16] = after that unit's wgmmas were committed +
wg_wait<1> (the previous unit's group done). usage: python build_ph2.py ph_build.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
a = a.replace("#define PH(z, k) g_ph[((z) * 132 + blockIdx.x) * 8 + (k)] = ph_now()",
              "#define PH(z, k) g_ph[((z) * 132 + blockIdx.x) * 8 + (k)] = ph_now()\n"
              "__device__ unsigned long long g_pu[2 * 132 * 16], g_pd[2 * 132 * 16];\n"
              "#define PU(z, i) if ((i) < 16) g_pu[((z) * 132 + blockIdx.x) * 16 + (i)] = ph_now()\n"
              "#define PD(z, i) if ((i) < 16) g_pd[((z) * 132 + blockIdx.x) * 16 + (i)] = ph_now()\n", 1)
k0 = a.index('wgemm_kernel(const __grid_constant__ CUtensorMap xmap')
k1 = a.index('static void make_map_rows', k0)
w = a[k0:k1]
old = "            if (i == 0 && tid == 0) PH(ZM ? 1 : 0, 2);\n"
assert w.count(old) == 1
w = w.replace(old, old + "            if (tid == 0) PU(ZM ? 1 : 0, i);\n")
old = "            wg_wait<1>();\n            if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));"
assert w.count(old) == 1
w = w.replace(old, "            wg_wait<1>();\n            if (tid == 0) PD(ZM ? 1 : 0, i);\n            if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));")
a = a[:k0] + w + a[k1:]
a = a.replace("void mn_ph(torch::Tensor out) {",
              "void mn_pu(torch::Tensor out) {\n  cudaMemcpyFromSymbol(out.data_ptr(), g_pu, sizeof(unsigned long long) * 2 * 132 * 16);\n"
              "  cudaMemcpyFromSymbol((char*)out.data_ptr() + sizeof(unsigned long long) * 2 * 132 * 16, g_pd, sizeof(unsigned long long) * 2 * 132 * 16);\n}\n"
              "void mn_ph(torch::Tensor out) {", 1)
s = s[:m.end()] + a + s[j:]
mc = re.search(r'^CPP_SRC\s*=\s*r?"""', s, re.M)
jc = s.index('"""', mc.end())
s = s[:jc] + "\nvoid mn_pu(torch::Tensor out);\n" + s[jc:]
s = s.replace(', "mn_ph"', ', "mn_ph", "mn_pu"', 1)
s = re.sub(r'"muse_layer_stph(\d+)"', r'"muse_layer_stpu\1"', s)
open(OUT, "w").write(s)
print("wrote", OUT)
