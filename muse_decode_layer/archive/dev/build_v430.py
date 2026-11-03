"""v430 XREL: the moe session's OKC_XREL (their tools/patch_xrel.py v2) in our XMOE embed. Phase-A doneAs publishes move
off the consumer warpgroups: each consumer WARP enqueues its completion in shared memory (lane 0, st.release.cta after
__syncwarp; no warpgroup bar.sync, no GPU-scope fence on the consumer side); a dedicated release warp (tid >= NT + 64)
drains the 16 per-warp rings and publishes each batch with ONE fence.acq_rel.gpu + relaxed red.add's (cumulative over
the stores observed through the CTA-scope acquire). doneAs counts warps: a phase-B stage is ready at 2 units x 16 warps
= 32. Motivation (moe session's H200 profile): the deferred kind-1 flush stalls a compute-bound warpgroup ~165-370
cycles per stage; XNOREL (racy) bounds it at 1.2-2.0% of W time, more where wide-N segments dominate (our v16 / v32).
-DOKC_XREL=1 via the knob _XXREL (appended last); _XXREL_PRE prebuilds the opposite variant (in-job A/B probes).
usage: python dev/build_v430.py IN OUT"""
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


rep("#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n",
    "#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XRELNS\n#define OKC_XRELNS 64\n#endif\n"
    "#ifndef OKC_XRELB\n#define OKC_XRELB 16\n#endif\n#ifndef OKC_XRELT\n#define OKC_XRELT 2000\n#endif\n")
rep("constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);", "constexpr int NTL = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) : OKC_WS ? 32 : 0);")
rep("int wglast[4];\n", "int wglast[4];\nint xrq[16][16];\nint xrh[16];\nint xrd[16];\n")
XREL_FN = r'''#if OKC_XREL
__device__ __forceinline__ void xrel_enqueue(Smem& S, int idx) {   // v430 XREL: this warp's phase-A completion of doneAs[idx]
__syncwarp();
if ((threadIdx.x & 31) == 0) {
const int w = threadIdx.x >> 5, h = S.xrh[w];
S.xrq[w][h & 15] = idx;
asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.xrh[w])), "r"(h + 1) : "memory");
}
}
__device__ __forceinline__ void xrel_done(Smem& S) {
__syncwarp();
if ((threadIdx.x & 31) == 0)
asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.xrd[threadIdx.x >> 5])), "r"(1) : "memory");
}
__device__ __forceinline__ void wgs_xrelease(const Params& p, Smem& S) {   // v430 XREL (inlined: a noinline frame costs ~8%): lane w drains consumer warp w's ring
WS_JOIN();
const int ln = threadIdx.x & 31;
int tl = 0;
unsigned long long t_first = 0;
#pragma unroll 1
for (;;) {
int d = 1, h = 0;
if (ln < 16) {
asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(d) : "r"(smem_u32(&S.xrd[ln])) : "memory");
asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(h) : "r"(smem_u32(&S.xrh[ln])) : "memory");
}
int np = (ln < 16 && h > tl) ? h - tl : 0;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) np += __shfl_xor_sync(0xffffffffu, np, o);
unsigned long long now;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
if (np == 0) t_first = 0;
else if (t_first == 0) t_first = now;
const bool alld = __all_sync(0xffffffffu, d);
const unsigned pend = (np >= OKC_XRELB || (np > 0 && (alld || now - t_first >= OKC_XRELT))) ? 1u : 0u;
if (pend) {
t_first = 0;
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll 1
for (; tl < h; ++tl)
asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.doneAs + S.xrq[ln][tl & 15]) : "memory");
} else if (alld && np == 0) {
break;
} else {
__nanosleep(OKC_XRELNS);
}
}
}
#endif
'''
rep("template <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {",
    XREL_FN + "template <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {")
rep('''if (!PB) {
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
}
#if OKC_EFIN == 2''', '''if (!PB) {
#if OKC_XREL
xrel_enqueue(S, j * 16 + (ub >> 1));   // v430
#else
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
}
#if OKC_EFIN == 2''')
rep("if (!PB) pd = WgsPend{1, u, -1, 0};",
    "#if OKC_XREL\nif (!PB) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));   // v430\n#else\nif (!PB) pd = WgsPend{1, u, -1, 0};\n#endif")
rep("gs += s1 - s0;\n}\nwgs_flush<PB>(p, S, pd);\n}", "gs += s1 - s0;\n}\nwgs_flush<PB>(p, S, pd);\n#if OKC_XREL\nif (!PB) xrel_done(S);   // v430\n#endif\n}")
rep("while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32);", "while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32);")
rep('''if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));''', '''if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#if OKC_XREL
else if (tid >= NT + 64) wgs_xrelease(p, S);   // v430
#endif
else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));''')
rep("S.seq = 0;\nS.fseq = 0;\n", "S.seq = 0;\nS.fseq = 0;\n#if OKC_XREL\nfor (int w = 0; w < 16; ++w) { S.xrh[w] = 0; S.xrd[w] = 0; }\n#endif\n")
full = full[:_a] + src + full[_b:]
rep('''_XRTC = {}   # v424''', '''_XXREL = int(os.environ.get("MUSE_XXREL", "1"))   # v430: XMOE phase-A releases from a release warp (the moe session's XREL)
_XXREL_PRE = int(os.environ.get("MUSE_XXREL_PRE", "0"))
_XRTC = {}   # v424''', where="py")
old_x = full[full.index("def _x_extra_defs(xs_sfx):"):]
old_x = old_x[:old_x.index("\n\ndef ")]
assert old_x.rstrip().endswith('else ())'), old_x[-80:]
full = full.replace(old_x, old_x.rstrip() + ''' + (("-DOKC_XREL=1",) if _XXREL else ())''', 1)
rep('''    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
''', '''    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
    xsf = xsf + (("-DOKC_XREL=1",) if (_XXREL and xs["sfx"]) else ())   # v430
''', where="py")
rep('''        if _xok and _XGATHC_PRE:   # v419: the opposite GATHC variant too (in-job A/B probes)''',
'''        if _xok and _XXREL_PRE:   # v430: the opposite XREL variant too (in-job A/B probes)
            def _xrun6():
                try:
                    _xd = _xs + _x_extra_defs(_xs)
                    _xd = tuple(f for f in _xd if f != "-DOKC_XREL=1") + (() if _XXREL else ("-DOKC_XREL=1",))
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)
                    if _XMERGEF and _XMERGEF_MINT > 17:
                        _xd2 = tuple(f for f in _xd if f != "-DOKC_MERGEF=1")
                        _X__ext(tuple(_X__main_defines(_xd2)) + _xd2)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun6))
            ths[-1].start()
        if _xok and _XGATHC_PRE:   # v419: the opposite GATHC variant too (in-job A/B probes)''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
