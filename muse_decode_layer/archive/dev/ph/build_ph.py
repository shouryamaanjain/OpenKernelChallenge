"""Phase stamps inside wgemm_kernel (o-proj / T<=8 unpooler): per launch kind (ZM 0/1) and CTA, globaltimer at
entry, producer wait return, first unit's data landed (consumer warp 0), last unit's flush staged, side warp's last
red.add issued. On top of a dev/build_stamps.py build. usage: python build_ph.py stamped.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
i0 = a.index('wgemm_kernel(const __grid_constant__ CUtensorMap xmap')
i0 = a.rfind('template <int TN, int S, bool ZM = false>', 0, i0)
a = a[:i0] + r'''
__device__ unsigned long long g_ph[2 * 132 * 8];
__device__ __forceinline__ unsigned long long ph_now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define PH(z, k) g_ph[((z) * 132 + blockIdx.x) * 8 + (k)] = ph_now()
''' + a[i0:]
k0 = a.index('wgemm_kernel(const __grid_constant__ CUtensorMap xmap')
k1 = a.index('static void make_map_rows', k0)
w = a[k0:k1]
def rep(old, new, cnt=1):
    global w
    assert w.count(old) == cnt, (old, w.count(old))
    w = w.replace(old, new)
rep("    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n    const int KC = K / 64, RB = N / 128;",
    "    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n    if (tid == 0) PH(ZM ? 1 : 0, 0);\n    const int KC = K / 64, RB = N / 128;")
# z-mode producer path: after its wait
rep("            PDL_WAIT();\n            if (lane == 0) PDL_TRIGGER();\n            // one round trip",
    "            PDL_WAIT();\n            if (lane == 0) PDL_TRIGGER();\n            if (lane == 0) PH(1, 1);\n            // one round trip")
# normal producer path
rep("            PDL_WAIT();\n            PDL_TRIGGER();\n            if (pcap)",
    "            PDL_WAIT();\n            PDL_TRIGGER();\n            PH(0, 1);\n            if (pcap)")
# side warp: after fl_drain
rep("        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);\n        return;",
    "        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);\n        if (lane == 0) PH(ZM ? 1 : 0, 4);\n        return;")
# consumer: first unit landed (warp 0 lane 0), last flush staged
rep("            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);\n",
    "            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);\n            if (i == 0 && tid == 0) PH(ZM ? 1 : 0, 2);\n")
rep("        flush(rb);\n    }\n}",
    "        flush(rb);\n    }\n    if (tid == 0) PH(ZM ? 1 : 0, 3);\n}")
a = a[:k0] + w + a[k1:]
a += r'''
void mn_ph(torch::Tensor out) {
  cudaMemcpyFromSymbol(out.data_ptr(), g_ph, sizeof(unsigned long long) * 2 * 132 * 8);
}
'''
s = s[:m.end()] + a + s[j:]
mc = re.search(r'^CPP_SRC\s*=\s*r?"""', s, re.M)
jc = s.index('"""', mc.end())
s = s[:jc] + "\nvoid mn_ph(torch::Tensor out);\n" + s[jc:]
mm = re.search(r'cuda_sources=CUDA_SRC,\s*functions=\[([^\]]*)\]', s)
s = s[:mm.end() - 1] + ', "mn_ph"' + s[mm.end() - 1:]
s = re.sub(r'"muse_layer_stmp(\d+)', r'"muse_layer_stph\1', s)
open(OUT, "w").write(s)
print("wrote", OUT)
