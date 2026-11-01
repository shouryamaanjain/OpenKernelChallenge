"""v376 = v375 + S1EL: the T > 32 first boundary (bnd7) stores the post-attention stream s1 with an L2 EVICT_LAST hint
(policy 0x14F0000000000000, as XMOE's own y stores) so the final boundary's s1 read-back (8 MB at T 256) hits L2 after the
pooler GEMM / MoE (whose weight loads are EVICT_FIRST) instead of DRAM. Local bnd7 ablation: the s row loads cost ~2.4 us
of 9.5 at T 256 (H100). Knob _S1EL (bit 16 of bnd7's nt).
usage: python3 dev/build_v376.py sub_v375.py sub_v376.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4) {
    constexpr int NC = 8192 / (NT * 4);""", """        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4, int s1el) {
    constexpr int NC = 8192 / (NT * 4);""")
rp("""            *(float4*)(s_out + (size_t)t * 8192 + e) = o;
            __align__(8) __nv_bfloat162 hv[2];""", """            if (s1el)   // v376: keep s1 in L2 for the final boundary (EVICT_LAST, as XMOE's y stores)
                asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(s_out + (size_t)t * 8192 + e),
                             "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "l"(0x14F0000000000000ull) : "memory");
            else *(float4*)(s_out + (size_t)t * 8192 + e) = o;
            __align__(8) __nv_bfloat162 hv[2];""")
rp("""    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA""",
   """    const int s1el = (int)((nt >> 16) & 1);   // v376
    nt &= 0xFFFF;
    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA""")
rp("""beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }""",
   """beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, s1el); }""")
rp("""            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T))""",
   """            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T) | (_S1EL << 16))""")
i = s.index("\n_BND7 = int(")
s = s[:i] + '\n_S1EL = int(os.environ.get("MUSE_S1EL", "1"))   # v376: first T > 32 boundary stores s1 with L2 EVICT_LAST' + s[i:]
s = s.replace('load_inline("muse_layer_v297"', 'load_inline("muse_layer_v376"', 1)
open(out, "w").write(s)
print("wrote", out, len(s))
