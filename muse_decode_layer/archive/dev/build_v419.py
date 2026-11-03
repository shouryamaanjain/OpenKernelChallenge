"""v419 GATHC: the moe session's coalesced XMOE x gather (their tools/patch_gathc.py, adapted to our comment-stripped embed):
wgs_gather works on (8-row group, stage) blocks = one contiguous 4 KB of xA each, 32 loads per lane then 8 coalesced 512-B
warp stores (padding rows written as zeros); xready counts blocks (a job is gathered at 2 * npad). -DOKC_GATHC=1 via the
knob _XGATHC (default 1); _XGATHC_PRE builds the opposite variant in prepare (in-job A/B probes).
usage: python dev/build_v419.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
full = open(src_f).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1, where="cuda"):
    global src, full
    if where == "cuda":
        n = src.count(old); assert n == cnt, (n, cnt, old[:120]); src = src.replace(old, new)
    else:
        n = full.count(old); assert n == cnt, (n, cnt, old[:120]); full = full.replace(old, new)


rep("#ifndef OKC_LFTRIG\n#define OKC_LFTRIG 1\n#endif\n", "#ifndef OKC_LFTRIG\n#define OKC_LFTRIG 1\n#endif\n#ifndef OKC_GATHC\n#define OKC_GATHC 0\n#endif\n")
OLD_HEAD = """__device__ void wgs_gather(const Params& p, Smem& S) {
const int tid = threadIdx.x, nj = S.njF + S.njS;
const int R = S.jrow[nj];"""
rep(OLD_HEAD, """#if OKC_GATHC
__device__ void wgs_gather(const Params& p, Smem& S) {   // v419 GATHC (moe session): (8-row group, stage) 4 KB blocks
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid), nj = S.njF + S.njS;
const int NB = S.jrow[nj] * 2;
const float rG = __fdividef(1.f, (float)gridDim.x);
const int b0 = muldiv_g(NB, blockIdx.x, gridDim.x, rG), b1 = muldiv_g(NB, blockIdx.x + 1, gridDim.x, rG);
const int rr = lane & 7;
int j = 0;
#pragma unroll 1
for (int b = b0 + warp; b < b1; b += NW) {
const int jg = b >> 4, st = b & 15;
while ((S.jrow[j + 1] >> 3) <= jg) ++j;
const int g = jg - (S.jrow[j] >> 3), cnt = S.jC[j], ntt = (cnt + 7) >> 3, r = g * 8 + rr;
const bool real = r < cnt;
const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)(real ? (S.ent[S.jS[j] + r] >> 3) : 0) * HD + st * 256);
uint32_t v[8][4];
#pragma unroll
for (int i = 0; i < 8; ++i) {
const int G = 4 * i + (lane >> 3), B = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
#pragma unroll
for (int t = 0; t < 4; ++t) v[i][t] = real ? __ldg(xs + B + 32 * t) : 0u;
}
uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (size_t)(st * ntt + g) * 256;
#pragma unroll
for (int i = 0; i < 8; ++i) dst[i * 32 + lane] = make_uint4(v[i][0], v[i][1], v[i][2], v[i][3]);
}
CTA_SYNC();
if (tid == 0) {
int jj = 0;
for (int b = b0; b < b1;) {
const int jg = b >> 4;
while ((S.jrow[jj + 1] >> 3) <= jg) ++jj;
const int e = min(b1, (S.jrow[jj + 1] >> 3) * 16);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - b) : "memory");
b = e;
}
}
}
#else
""" + OLD_HEAD)
rep("""asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
q = e;
}
}
}
struct WgsPend""", """asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
q = e;
}
}
}
#endif
struct WgsPend""")
rep("if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }",
    "if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < (OKC_GATHC ? 2 * npad : npad)) __nanosleep(32); }")
full = full[:_a] + src + full[_b:]
# python: knob, define assembly (appended last in both places so the extension names match), prepare-time opposite build
rep('''_XFINPP_PRE = int(os.environ.get("MUSE_XFINPP_PRE", "0"))''', '''_XFINPP_PRE = int(os.environ.get("MUSE_XFINPP_PRE", "0"))
_XGATHC = int(os.environ.get("MUSE_XGATHC", "1"))   # v419: the moe session's coalesced XMOE x gather (GATHC)
_XGATHC_PRE = int(os.environ.get("MUSE_XGATHC_PRE", "0"))''', where="py")
rep('''+ ((f"-DOKC_RBN={_XRBN}",) if _XRBN != 2 else ()) + (("-DOKC_FINPP=1",) if _XFINPP else ())''',
    '''+ ((f"-DOKC_RBN={_XRBN}",) if _XRBN != 2 else ()) + (("-DOKC_FINPP=1",) if _XFINPP else ()) + (("-DOKC_GATHC=1",) if _XGATHC else ())''', where="py")
rep('''    xsf = xsf + (("-DOKC_FINPP=1",) if (_XFINPP and xs["sfx"]) else ())
''', '''    xsf = xsf + (("-DOKC_FINPP=1",) if (_XFINPP and xs["sfx"]) else ())
    xsf = xsf + (("-DOKC_GATHC=1",) if (_XGATHC and xs["sfx"]) else ())   # v419
''', where="py")
rep('''        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)''',
'''        if _xok and _XGATHC_PRE:   # v419: the opposite GATHC variant too (in-job A/B probes)
            def _xrun5():
                try:
                    _xd = _xs + _x_extra_defs(_xs)
                    _xd = tuple(f for f in _xd if f != "-DOKC_GATHC=1") + (() if _XGATHC else ("-DOKC_GATHC=1",))
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)
                    if _XMERGEF and _XMERGEF_MINT > 17:
                        _xd2 = tuple(f for f in _xd if f != "-DOKC_MERGEF=1")
                        _X__ext(tuple(_X__main_defines(_xd2)) + _xd2)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun5))
            ths[-1].start()
        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
