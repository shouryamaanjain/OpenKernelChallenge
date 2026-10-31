"""v330 = v329 + XEW (v311 re-applied, default OFF; H200 probe decides): in the external MoE's WGS build the weight producer starts streaming phase-A weights as soon as the
job ranges are known (its own named barrier 8 with the x producer, right after wgs_ranges) instead of after the
consumers' gather (WS_JOIN, which now counts NTL - 32 threads). The weights do not depend on the gather; the x producer
still waits for xready per job. Build flag -DOKC_XEW=1, layer knob _XEW (default 1) appended to the MAIN defines.
H100 stamps (dev/xs_emu.py): gathered/joined at 5.6-8.4 us after entry at v16 s / v32 s.
usage: python dev/build_v311.py   (reads sub_v329.py, writes sub_v330.py)"""
SRC, OUT = "sub_v329.py", "sub_v330.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep('#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")',
    '#ifndef OKC_XEW\n#define OKC_XEW 0\n#endif\n'
    '#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL - ((OKC_WGS && OKC_XEW) ? 32 : 0)) : "memory")')
rep('__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\nWS_JOIN();\nif ((threadIdx.x & 31) != 0) return;',
    '__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n'
    '#if OKC_XEW\nasm volatile("bar.sync 8, 64;\\n" ::: "memory");\n#else\nWS_JOIN();\n#endif\n'
    'if ((threadIdx.x & 31) != 0) return;')
rep('if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n__syncwarp();\nWS_JOIN();',
    'if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n__syncwarp();\n'
    '#if OKC_XEW\nasm volatile("bar.arrive 8, 64;\\n" ::: "memory");\n#endif\nWS_JOIN();')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
# layer side: the knob and the define (read at call time, so a probe variant can flip it)
rep('''def _X__main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(_X_MAIN_DEFINES):
        return _X_MAIN_FALLBACK_DEFINES
    return _X_MAIN_DEFINES''', '''def _X__main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(_X_MAIN_DEFINES):
        return _X_MAIN_FALLBACK_DEFINES
    return tuple(_X_MAIN_DEFINES) + (("-DOKC_XEW=1",) if globals().get("_XEW", 0) else ())   # v311''')
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))', '_XEW = int(os.environ.get("MUSE_XEW", "0"))   # v311: external MoE weights start before its gather (-DOKC_XEW=1)\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
