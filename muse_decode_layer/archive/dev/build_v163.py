"""v163 = v162 + bnd5 (T > 32 boundary) with one token per CTA (64 KB shared memory, launch bounds (512, 2)): 2-3 CTAs per
SM overlap one token's loads with another's stores (cuBLAS before it does not trigger PDL, so nothing hid the per-CTA
load -> reduce -> store chain). Knob _BND5_TPC1.  python build_v163.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v162.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v163.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v163"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep('''template <int TPC, bool BF>
__global__ void __launch_bounds__(512, 1) bnd5_kernel(''', '''template <int TPC, bool BF>
__global__ void __launch_bounds__(512, TPC == 1 ? 2 : 1) bnd5_kernel(''')
rep('''          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {
    const int T = s.size(0);
    const int tpc = (T + 131) / 132;''', '''          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {
    const int T = s.size(0);
    const int tpc = (disc & 2) ? 1 : (T + 131) / 132;   // disc bit 1: one token per CTA (several CTAs per SM)
    disc &= 1;''')
rep('''        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1)''',
    '''        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))''')
rep('''        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0)''',
    '''        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)''')
rep("\n_MOE8 = 1", "\n_BND5_TPC1 = int(os.environ.get(\"MUSE_BND5_TPC1\", \"1\"))   # bnd5: one token per CTA (several CTAs per SM)\n_MOE8 = 1")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
