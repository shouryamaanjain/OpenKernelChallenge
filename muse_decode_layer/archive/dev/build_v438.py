# v438 PFT: pooler (wgemmc) tail-light split -- the last nl CTAs (they enter last, behind the predecessor's exits) get
# fw / 8 of a normal share; prew bits 24-28 = nl, 29-31 = fw (nl 0 = the old even split). Knobs _PFT_N, _PFT_W.
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("""const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);""",
"""const int pft_n = (prew >> 24) & 31, pft_w = (prew >> 29) & 7, pft_g = (int)gridDim.x - pft_n;   // v438 PFT
auto pft = [&](int Ut, int b) -> int {
const long pw = b <= pft_g ? 8L * b : 8L * pft_g + (long)pft_w * (b - pft_g);
const long W = 8L * pft_g + (long)pft_w * pft_n;
return (int)((long)Ut * pw / W);
};
const int r0 = pft(UR, blockIdx.x), r1 = pft(UR, blockIdx.x + 1);
const int u0 = pft(UP, blockIdx.x), u1 = pft(UP, blockIdx.x + 1);""")
rep("""                   | ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22), rfl[:1] if ert else st["nozi"])""",
    """                   | ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22) | (((_PFT_N & 31) | ((_PFT_W & 7) << 5)) << 24 if T <= _PFT_T else 0), rfl[:1] if ert else st["nozi"])""")
rep('_UZK = int(os.environ.get("MUSE_UZK", "0"))',
    '_PFT_N = int(os.environ.get("MUSE_PFT_N", "0"))   # v438: pooler tail-light split, last N CTAs\n'
    '_PFT_W = int(os.environ.get("MUSE_PFT_W", "4"))   # v438: their share in eighths\n'
    '_PFT_T = int(os.environ.get("MUSE_PFT_T", "32"))   # v438: for T <= this\n'
    '_UZK = int(os.environ.get("MUSE_UZK", "0"))')
open(out, "w").write(s)
print(out, len(s.encode()))
