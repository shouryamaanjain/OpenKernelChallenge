#!/usr/bin/env python3
"""Layer patch OFKP: pipelined consumers in the T 9-32 ring o-proj (ofkr): wg_wait<1> instead of wg_wait<0> per K-chunk.

ofkr's 2 consumer warpgroups run 8 K-chunks each with wg_wait<0> after every chunk, so a chunk's barrier wait, fence and
4 wgmma issues never overlap the previous chunk's execution (the post-release o-proj is latency-bound per chunk).
With P (template flag) a WG keeps one group in flight; the ring slot of chunk i (only i + R < KC: chunks 0 / 1) is
released after the next chunk's wait<1>. Same MMAs in the same order: bitwise-identical output.
Knob MUSE_OFKP (default %s), host bit 24 of the ofkr pcap word. Main module renamed muse_layer_v384z62p.
usage: dl_ofkp_patch.py BASE OUT [--default N] [--main NAME]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dflt = arg("--default", "0")
main_old = arg("--main", "muse_layer_v384z62c")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


s = rep1(s, """template <int TN, int NWG, int R>
__global__ void __launch_bounds__(64 + NWG * 128, 1)
ofkr_kernel(""", """template <int TN, int NWG, int R, bool P = false>
__global__ void __launch_bounds__(64 + NWG * 128, 1)
ofkr_kernel(""")
s = rep1(s, """wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<0>();
if (i + R < KC) {
asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[s]));
}
}
asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");""", """wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
if constexpr (P) {
wg_wait<1>();
const int ip = i - NWG;
if (c > 0 && ip + R < KC) {
asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[ip % R]));
}
} else {
wg_wait<0>();
if (i + R < KC) {
asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[s]));
}
}
}
if constexpr (P) {
wg_wait<0>();
const int il = (KC / NWG - 1) * NWG + wg;
if (il + R < KC) {
asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[il % R]));
}
}
asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");""")
s = rep1(s, """template <int TN, int NWG, int R>
static void ofkr_launch(const CUtensorMap& xm3, const unsigned char* wpk, float* out, int T, int N, float4* zp, int zn4, int pcap) {
constexpr int sm = ofkr_smem<TN, NWG, R>();
auto k = ofkr_kernel<TN, NWG, R>;""", """template <int TN, int NWG, int R, bool P = false>
static void ofkr_launch(const CUtensorMap& xm3, const unsigned char* wpk, float* out, int T, int N, float4* zp, int zn4, int pcap) {
constexpr int sm = ofkr_smem<TN, NWG, R>();
auto k = ofkr_kernel<TN, NWG, R, P>;""")
s = rep1(s, """if (TN == 16) {
ofkr_launch<16, 2, 14>(xm3, wp, o, T, N, zp, zn4, pc);
} else {
ofkr_launch<32, 2, 10>(xm3, wp, o, T, N, zp, zn4, pc);
}""", """const bool pp = (pcap >> 24) & 1;
if (TN == 16) {
if (pp) ofkr_launch<16, 2, 14, true>(xm3, wp, o, T, N, zp, zn4, pc); else ofkr_launch<16, 2, 14>(xm3, wp, o, T, N, zp, zn4, pc);
} else {
if (pp) ofkr_launch<32, 2, 10, true>(xm3, wp, o, T, N, zp, zn4, pc); else ofkr_launch<32, 2, 10>(xm3, wp, o, T, N, zp, zn4, pc);
}""")
s = rep1(s, """_OFK_PC[_ofk_bit(T)] | (_OFK_NWG << 8) | (_OFK_R[_ofk_bit(T)] << 16))""", """_OFK_PC[_ofk_bit(T)] | (_OFK_NWG << 8) | (_OFK_R[_ofk_bit(T)] << 16) | ((_OFKP & 1) << 24))""")
s = rep1(s, '_OFK_NWG = int(os.environ.get("MUSE_OFK_NWG", "2"))', '_OFK_NWG = int(os.environ.get("MUSE_OFK_NWG", "2"))\n_OFKP = int(os.environ.get("MUSE_OFKP", "%s"))' % dflt)
s = rep1(s, 'load_inline("%s", cpp_sources=CPP_SRC,' % main_old, 'load_inline("%s", cpp_sources=CPP_SRC,' % main_old.replace("z62c", "z62p"))
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
