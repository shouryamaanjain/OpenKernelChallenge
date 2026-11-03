"""v420 EFIN: the moe session's EFIN v2 (tools/patch_efin.py, -DOKC_EFIN=2) adapted to our XMOE embed (no FINLD; the
token body is our WGSFINSS final): phase-B unit completions are counted per expert in smem (S.fcnt), released once per
touched expert at the CTA's phase-B end; CTAs then claim tokens (p.ctr[6 + gen%2], zeroed one launch ahead), wait until
each local route's expert reached 64 x its jobs, and run the per-token final; the last CTA out zeroes the per-launch
flags and bumps the generation. Used only when T > 64 (knob _XEFIN): XMOE's own final then replaces our lfin kernel
(p.lfin = 0: no posg / ytok, no okc_fin launch). Builds: plain (T <= 64, lfin), EFIN (65..128), EFIN+MERGEF (>= 129).
usage: python dev/build_v420.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
full = open(src_f).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1, where="cuda"):
    global src, full
    if where == "cuda":
        n = src.count(old); assert n == cnt, (n, cnt, old[:140]); src = src.replace(old, new)
    else:
        n = full.count(old); assert n == cnt, (n, cnt, old[:140]); full = full.replace(old, new)


rep("#ifndef OKC_GATHC\n#define OKC_GATHC 0\n#endif\n",
    "#ifndef OKC_GATHC\n#define OKC_GATHC 0\n#endif\n#ifndef OKC_EFIN\n#define OKC_EFIN 0\n#endif\n#ifndef OKC_EFINMIN\n#define OKC_EFINMIN 64\n#endif\n")
# (a) whole phase-B unit: one count per warpgroup
rep("""if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(""", """if (!PB) pd = WgsPend{1, u, -1, 0};
#if OKC_EFIN == 2
if (PB && wt == 0) atomicAdd(&S.fcnt[S.jE[j]], 1);   // v420 EFIN: this CTA's phase-B completions per expert
#endif
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(""")
# (c) split phase-B unit: the finisher counts
rep("""if (wt == 0) *fc = 0;
if (!PB) {
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
}
}""", """if (wt == 0) *fc = 0;
if (!PB) {
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
}
#if OKC_EFIN == 2
if (PB && wt == 0) atomicAdd(&S.fcnt[S.jE[j]], 1);   // v420 EFIN: a split phase-B unit's finisher
#endif
}""")
# (d0) zero this CTA's per-expert counts before the routing
rep("route(p, S);\n#if OKC_WGS && OKC_WGSPR", "#if OKC_EFIN == 2\nif (tid < 32) S.fcnt[tid] = 0;\n#endif\nroute(p, S);\n#if OKC_WGS && OKC_WGSPR")
# (d) the next launch's claim counter
rep("if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;",
    "if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\n#if OKC_EFIN\nif (blockIdx.x == 0 && tid == 0) p.ctr[6 + ((S.gen + 1) & 1)] = 0;\n#endif")
# (e) the barrier-free final (claimed tokens), before the grid barrier path
rep("""asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");
if (p.lfin) return;
""", """asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");
if (p.lfin) return;
#if OKC_EFIN
if (p.M > OKC_EFINMIN) {   // v420 EFIN (moe session): no grid barrier; finished CTAs claim tokens
static_assert(HD == NT * 8, "8 columns per thread");
float* red = reinterpret_cast<float*>(xbuf);
const int lane = tid & 31, warp = WARP_IDX(tid);
int* claim = p.ctr + 6 + (S.gen & 1);
CTA_SYNC();
#if OKC_EFIN == 2
if (tid < 32 && S.fcnt[tid] > 0)
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneA + tid), "r"(S.fcnt[tid]) : "memory");
#endif
#pragma unroll 1
for (;;) {
if (tid == 0) S.preissued = atomicAdd(claim, 1);
CTA_SYNC();
const int tk = S.preissued;
if (tk >= p.M) break;
if (tid < 8) {
const int e = S.eid[tk * 8 + tid];
if (e >= 0) {
const int c = S.cnt[e];
const int need = 64 * (c > SK_T ? (c + FT_T - 1) / FT_T : 1);
while (ld_acquire(p.doneA + e) < need) __nanosleep(64);
}
}
CTA_SYNC();
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
float ps[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
ps[sl] = 0.f;
if (qv[sl] >= 0) {
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
}
}
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
}
if (lane == 0) {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
}
CTA_SYNC();
if (tid < 8) {
float tsum = 0.f;
for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
red[NW * 8 + tid] = tsum;
}
CTA_SYNC();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) {
const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
}
uint4 o;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
ow[i] = *reinterpret_cast<uint32_t*>(&v);
}
*reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
CTA_SYNC();
}
if (tid == 0) {
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\\n" : "=r"(old) : "l"(p.ctr + 4 + (S.gen & 1)) : "memory");
S.preissuedB = old == (int)gridDim.x - 1;
}
CTA_SYNC();
if (S.preissuedB) {
for (int i = tid; i < JMAX; i += NT) { p.doneA[i] = 0; p.xready[i] = 0; }
for (int i = tid; i < JMAX * 16; i += NT) p.doneAs[i] = 0;
if (tid < 2) p.ctr[tid] = 0;
CTA_SYNC();
if (tid == 0) { __threadfence(); atomicAdd(p.ctr + 3, 1); }
}
return;
}
#endif
""")
full = full[:_a] + src + full[_b:]
# ---- python: knob, defines, builds, and the run path
rep('''_XGATHC_PRE = int(os.environ.get("MUSE_XGATHC_PRE", "0"))''', '''_XGATHC_PRE = int(os.environ.get("MUSE_XGATHC_PRE", "0"))
_XEFIN = int(os.environ.get("MUSE_XEFIN", "1"))   # v420: XMOE's barrier-free EFIN final instead of lfin when T > 64
_XEFIN_PRE = int(os.environ.get("MUSE_XEFIN_PRE", "0"))''', where="py")
rep('''+ (("-DOKC_FINPP=1",) if _XFINPP else ()) + (("-DOKC_GATHC=1",) if _XGATHC else ())''',
    '''+ (("-DOKC_FINPP=1",) if _XFINPP else ()) + (("-DOKC_GATHC=1",) if _XGATHC else ()) + (("-DOKC_EFIN=2",) if _XEFIN else ())''', where="py")
rep('''    xsf = xsf + (("-DOKC_GATHC=1",) if (_XGATHC and xs["sfx"]) else ())   # v419
''', '''    xsf = xsf + (("-DOKC_GATHC=1",) if (_XGATHC and xs["sfx"]) else ())   # v419
    efin = bool(_XEFIN and T > 64 and xs["sfx"] and _XLFIN)   # v420: XMOE's EFIN final replaces lfin above 64 tokens
    xsf = xsf + (("-DOKC_EFIN=2",) if efin else ())
''', where="py")
rep('''    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if _XLFIN else xs["scratch"]''',
    '''    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if (_XLFIN and not efin) else xs["scratch"]''', where="py")
rep('''        if _XLFIN:
            xe.okc_fin(''', '''        if _XLFIN and not efin:
            xe.okc_fin(''', where="py")
# prepare: the plain build (T <= 64) strips EFIN too; an EFIN-without-MERGEF build serves 65..128
rep('''                    _xd = tuple(f for f in _xs + _x_extra_defs(_xs) if f != "-DOKC_MERGEF=1")
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)''', '''                    _xd = tuple(f for f in _xs + _x_extra_defs(_xs) if f not in ("-DOKC_MERGEF=1", "-DOKC_EFIN=2"))
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)
                    if _XEFIN:   # v420: EFIN without MERGEF (65 <= T <= 128)
                        _xd6 = tuple(f for f in _xs + _x_extra_defs(_xs) if f != "-DOKC_MERGEF=1")
                        _X__ext(tuple(_X__main_defines(_xd6)) + _xd6)''', where="py")
rep('''        if _xok and _XGATHC_PRE:   # v419: the opposite GATHC variant too (in-job A/B probes)''',
'''        if _xok and _XEFIN_PRE and _XEFIN and _XMERGEF:   # v420: MERGEF without EFIN (the EFIN-off side at T >= 129, probes)
            def _xrun7():
                try:
                    _xd7 = tuple(f for f in _xs + _x_extra_defs(_xs) if f != "-DOKC_EFIN=2")
                    _X__ext(tuple(_X__main_defines(_xd7)) + _xd7)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun7))
            ths[-1].start()
        if _xok and _XGATHC_PRE:   # v419: the opposite GATHC variant too (in-job A/B probes)''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
