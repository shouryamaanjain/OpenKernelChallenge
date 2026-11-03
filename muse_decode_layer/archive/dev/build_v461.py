"""v461 XER: XMOE (T >= 17) routes BEFORE its PDL wait. moeprep's routing warps (one per token) bump a per-call counter (ws0
slot after the attention counters, zeroed by the final boundary like ERT's) after writing their ids / weights (clear bit
128); the XMOE kernel's thread 0 polls it (>= T) instead of griddepcontrol.wait, the CTA runs route() and its setup while
moeprep's RMS-norm CTAs finish, and every consumer thread does griddepcontrol.wait just before the gather (the first read
of moeprep's pn); the L2 prefetch of pn is skipped in this mode. Knob _XER.  usage: python dev/build_v461.py in.py out.py"""
import re, sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# ---- moeprep: signal routed tokens with clear bit 128 too (no ERT polling)
rep("""if (pass == 1 && (clear & 8)) {
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(rflag, 1);
}""", """if (pass == 1 && (clear & (8 | 128))) {   // v461: 128 = XER token counter (routing still waits on the PDL edge)
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(rflag, 1);
}""")
rep("int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;", "TORCH_CHECK(!(clear & 128) || (route && rfl.numel() >= 2), \"moeprep XER: counter\");\nint* rf = (clear & (8 | 128)) ? rfl.data_ptr<int>() : nullptr;")
rep("(int)(clear & 31),", "(int)(clear & ~32),")
# ---- XMOE kernel
rep("""int lfin;
int ytok;
unsigned long long wgsPA, wgsPB;
int epipk;""", """int lfin;
int ytok;
unsigned long long wgsPA, wgsPB;
int epipk;
const int* xer;   // v461 XER: moeprep's routed-token counter (null: plain PDL wait)""")
rep("""DBG(0);
asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_XTRIG
if (p.lfin) asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");   // v336: lfin may launch
#endif
if (tid >= NT) {""", """DBG(0);
if (p.xer) {   // v461 XER: route as soon as moeprep's routing warps published all p.M tokens
if (tid == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.xer) : "memory");
if (f >= p.M) break;
__nanosleep(32);
}
}
__syncthreads();
} else {
asm volatile("griddepcontrol.wait;\\n" ::: "memory");
}
#if OKC_XTRIG
if (p.lfin) asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");   // v336: lfin may launch
#endif
if (tid >= NT) {""")
rep("""for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));""",
    """if (!p.xer)
for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));""")
rep("\nwgs_gather(p, S);\n", "\nif (p.xer) asm volatile(\"griddepcontrol.wait;\\n\" ::: \"memory\");   // v461: pn (moeprep's RMS norm) is read from here on\nwgs_gather(p, S);\n")
rep("static int g_okc_epipk = 0;   // v458\nvoid okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }",
    "static int g_okc_epipk = 0;   // v458\nvoid okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }\nstatic const int* g_okc_xer = nullptr;   // v461\nvoid okc_set_xer(int64_t v) { g_okc_xer = (const int*)(uintptr_t)v; }")
rep("p.epipk = g_okc_epipk;", "p.epipk = g_okc_epipk;\np.xer = g_okc_xer;")
rep("void okc_set_epipk(int64_t v);\n'''", "void okc_set_epipk(int64_t v);\nvoid okc_set_xer(int64_t v);\n'''")
rep('"okc_set_costs", "okc_set_epipk"],', '"okc_set_costs", "okc_set_epipk", "okc_set_xer"],')
# ---- python
rep("def _xmoe_run(st, pn, ids, wts, moe, data, T):", "def _xmoe_run(st, pn, ids, wts, moe, data, T, xer_flag=None):")
rep("    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n", "    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n    xe.okc_set_xer(xer_flag.data_ptr() + 4 if xer_flag is not None else 0)   # v461: rfl[1] = moeprep's routed tokens\n")
rep("""        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]""",
    """        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        xer = bool(_XER and _XMOE and T >= _XMOE_MINT and not ert)   # v461
        ws0 = st["ws0"][:nz + (4 if (ert or xer) else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if (ert or xer) else st["nozi"]""")
rep("""        ws0 = st["ws0"][:nz]
        ert, rfl = False, st["nozi"]""", """        xer = bool(_XER and _XMOE)   # v461
        ws0 = st["ws0"][:nz + (4 if xer else 0)]
        ert = False
        rfl = ws0[nz:nz + 4].view(torch.int32) if xer else st["nozi"]""")
rep("""                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)""",
    """                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0) | (128 if xer else 0), rfl, 132)""")
rep("""            if _XMOE and "xmoe" in st and T >= _XMOE_MINT:
                _xmoe_run(st, pn, ids, wts, moe, data, T)""", """            if _XMOE and "xmoe" in st and T >= _XMOE_MINT:
                _xmoe_run(st, pn, ids, wts, moe, data, T, rfl if xer else None)""")
rep("""(0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)
        if _XMOE and "xmoe" in st:   # v292: alygg77's public kernel (RS-wgmma stream-K W path)
            _xmoe_run(st, pn, ids, wts, moe, data, T)""", """(0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0) | (128 if xer else 0), rfl if xer else st["nozi"], 0)
        if _XMOE and "xmoe" in st:   # v292: alygg77's public kernel (RS-wgmma stream-K W path)
            _xmoe_run(st, pn, ids, wts, moe, data, T, rfl if xer else None)""")
rep('_ERT = int(os.environ.get("MUSE_ERT", "0"))', '_ERT = int(os.environ.get("MUSE_ERT", "0"))\n_XER = int(os.environ.get("MUSE_XER", "0"))   # v461: XMOE routes before its PDL wait (moeprep token counter)')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
