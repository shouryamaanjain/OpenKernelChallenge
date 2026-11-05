"""W32: a dedicated external-kernel build for 17 <= M <= 32 (d32) with a deeper weight ring. At M <= 32 no job has more
than 32 tokens, so the x slots only need 32 rows (16 KB instead of 32 KB; OKC_WGSXR, decoupled from FT_T: FT_T 32
spills, STACK 12864) and the routing arrays only 32 tokens
(MMAX 32: ~12 KB less static shared memory); the freed space holds a 4th weight slot (and, with MERGEF, a 4th x slot):
one more 36-KB stage in flight to absorb segment boundaries (flush / epilogue / phase-B waits) without a stream bubble.
The build gets its own scratch buffers (its fixup / doneAs / ss layout differs from the MAIN build's).
Knobs: OKC_WGSNS (weight slots, default 3), OKC_WGSXR (x slot rows, default FT_T; the launcher checks M <= it),
OKC_MMAX (default 384), OKC_FT_T now overridable.
Python: _X_W32_EXTRA (extra defines; () = off), _X_W32_MAX_M.
usage: python tools/patch_w32.py in.py out.py [extra defines, default "-DOKC_WGSXR=32 -DOKC_WGSNS=4 -DOKC_WGSNX=4 -DOKC_MMAX=32"]"""
import sys

full = open(sys.argv[1]).read()
extra = sys.argv[3].split() if len(sys.argv) > 3 else ["-DOKC_WGSXR=32", "-DOKC_WGSNS=4", "-DOKC_WGSNX=4", "-DOKC_MMAX=32"]
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep_in(s, old, new, cnt=1):
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    return s.replace(old, new)


src = rep_in(src, "#define OKC_FT_T 64\n", "#ifndef OKC_FT_T\n#define OKC_FT_T 64\n#endif\n")
src = rep_in(src, "constexpr int MMAX = 384, EMAX", "#ifndef OKC_MMAX\n#define OKC_MMAX 384\n#endif\nconstexpr int MMAX = OKC_MMAX, EMAX")
src = rep_in(src, "constexpr int WGS_NS = 3;                       // weight ring slots",
             "#ifndef OKC_WGSNS\n#define OKC_WGSNS 3\n#endif\nconstexpr int WGS_NS = OKC_WGSNS;               // weight ring slots")
src = rep_in(src, "constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices",
             "constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;  // barrier indices")
src = rep_in(src, "constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K",
             "#ifndef OKC_WGSXR\n#define OKC_WGSXR OKC_FT_T\n#endif\n"
             "constexpr int WGS_XS = (OKC_WGSXR / 8) * 4096;  // an x slot: up to OKC_WGSXR rows x 256 K (launcher: M <= it)")
src = rep_in(src, "static size_t okc_smem_bytes() {",
             "static_assert(OKC_WGSXR % 8 == 0 && OKC_WGSXR <= OKC_FT_T, \"x slot rows\");\nstatic size_t okc_smem_bytes() {")
src = rep_in(src, """             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
""", """             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  // W32: an x slot holds OKC_WGSXR rows; a job has at most min(M, FT_T) tokens
  TORCH_CHECK(OKC_WGSXR >= OKC_FT_T || x.size(0) <= OKC_WGSXR, "OKC_WGSXR build launched with too many tokens");
  okc::Params p;
""")
full = full[:_a] + src + full[_b:]

# Python: the variant, its scratch, its precompile and its dispatch
full = rep_in(full, "_X_MID_MAX_M = 16\n",
              "_X_MID_MAX_M = 16\n# 17 <= M <= _X_W32_MAX_M: the WGS MAIN build with a deeper weight ring (tools/patch_w32.py); () = off\n"
              "_X_W32_EXTRA = %r\n_X_W32_MAX_M = 32\n" % (tuple(extra),))
full = rep_in(full, '"lo": lo, "cnt": cnt, "scratch": _X__make_scratch(dev),',
              '"lo": lo, "cnt": cnt, "scratch": _X__make_scratch(dev), "scratch32": _X__make_scratch(dev),')
full = rep_in(full, """    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]
""", """    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]
    if _X_W32_EXTRA and "-DOKC_WGS=1" in tuple(_X__main_defines(state["sfx"])):
        mods.append(tuple(_X__main_defines(state["sfx"])) + tuple(_X_W32_EXTRA) + state["sfx"])
""")
full = rep_in(full, """    elif _X_MID_DEFINES and M <= _X_MID_MAX_M:
        ext = _X__ext(tuple(_X_MID_DEFINES) + sfx)
    else:
        ext = _X__ext(tuple(_X__main_defines(sfx)) + sfx)
    for m0 in range(0, M, _X_CHUNK_TOKENS):
        m1 = min(M, m0 + _X_CHUNK_TOKENS)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])""", """    elif _X_MID_DEFINES and M <= _X_MID_MAX_M:
        ext = _X__ext(tuple(_X_MID_DEFINES) + sfx)
    else:
        ext = _X__ext(tuple(_X__main_defines(sfx)) + sfx)
    scratch = state["scratch"]
    if _X_W32_EXTRA and M <= _X_W32_MAX_M and "-DOKC_WGS=1" in tuple(_X__main_defines(sfx)):
        ext = _X__ext(tuple(_X__main_defines(sfx)) + tuple(_X_W32_EXTRA) + sfx)  # (its own scratch: other layout)
        scratch = state["scratch32"]
    for m0 in range(0, M, _X_CHUNK_TOKENS):
        m1 = min(M, m0 + _X_CHUNK_TOKENS)
        ext.okc_run(state["w"], scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])""")
open(sys.argv[2], "w").write(full)
print("patched ->", sys.argv[2], extra)
