# v264 = v263 + opk's weighted static partition: CTAs [ge, G) (the ones that launch only when the attention's CTAs
# leave) take lw% of an early CTA's share of the P and O units (knobs _ABSGE / _ABSLW per T class; ge = 0: uniform)
import sys

SRC, DST = sys.argv[1] if len(sys.argv) > 1 else "sub_v263.py", sys.argv[2] if len(sys.argv) > 2 else "sub_v264.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep('''           const __nv_bfloat16* __restrict__ og, float* __restrict__ ps, float* __restrict__ pa, float* __restrict__ a, int T) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int dec[2][2];''', '''           const __nv_bfloat16* __restrict__ og, float* __restrict__ ps, float* __restrict__ pa, float* __restrict__ a, int T,
           int ge, int lw) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int dec[2][2];''')
rep('''    const int p0 = (int)((long)UP * bx / G), nP = (int)((long)UP * (bx + 1) / G) - p0;
    const int o0 = (int)((long)UO * bx / G), nO = (int)((long)UO * (bx + 1) / G) - o0;''',
    '''    // weighted partition: CTAs >= ge (late: they wait for the attention's SMs) get lw% of an early CTA's share
    const int ge_ = (ge > 0 && ge < G) ? ge : G;
    const long tot = (long)ge_ * 100 + (long)(G - ge_) * lw;
    const long pre0 = (long)min(bx, ge_) * 100 + (long)max(bx - ge_, 0) * lw;
    const long pre1 = (long)min(bx + 1, ge_) * 100 + (long)max(bx + 1 - ge_, 0) * lw;
    const int p0 = (int)(UP * pre0 / tot), nP = (int)(UP * pre1 / tot) - p0;
    const int o0 = (int)(UO * pre0 / tot), nO = (int)(UO * pre1 / tot) - o0;''')
rep('''                   (const __nv_bfloat16*)og.data_ptr(), ps.data_ptr<float>(), pa.data_ptr<float>(), a.data_ptr<float>(), T); }''',
    '''                   (const __nv_bfloat16*)og.data_ptr(), ps.data_ptr<float>(), pa.data_ptr<float>(), a.data_ptr<float>(), T, \\
                   (int)(grid >> 16), (int)((grid >> 8) & 0xff)); }''')
rep('''        launch_pdl(k, dim3((int)grid), dim3(352), sm,''', '''        launch_pdl(k, dim3((int)(grid & 0xff)), dim3(352), sm,''')
rep('''        ext.opk(*st["pr_c"], *st["oa_c"], data["stream"], st["gA"], st["absB1"], og, ps, pa, a,
                (_ABSG if window else _ABSGF))''', '''        g_ = _ABSG if window else _ABSGF
        ge_, lw_ = _ABSGE.get((T if T <= 8 else 16 if T <= 16 else 32, bool(window)), (0, 100))
        ext.opk(*st["pr_c"], *st["oa_c"], data["stream"], st["gA"], st["absB1"], og, ps, pa, a, g_ | (lw_ << 8) | (ge_ << 16))''')
rep('''_ABSMAXT = int(os.environ.get("MUSE_ABSMAXT", "8"))   # v261: the absorbed o-proj up to this many tokens (<= 32)''',
    '''_ABSMAXT = int(os.environ.get("MUSE_ABSMAXT", "8"))   # v261: the absorbed o-proj up to this many tokens (<= 32)
_ABSGE = {}   # v264: (T class 1 / 8 / 16 / 32, sliding) -> (early CTAs, late CTAs' share in %): weighted opk partition''')
rep('_ext = load_inline("muse_layer_v263"', '_ext = load_inline("muse_layer_v264"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
