"""v312 = v310 + overridable external-MoE WGS cost tables: OKC_WGSA / OKC_WGSB (per-stage cost by 8-token tile count, phase
A / B) get #ifndef guards, and the layer knob _X_WGS (a tuple of extra -D defines, default ()) is appended to the external
MAIN build, e.g. ('-DOKC_WGSA=116,145,152,175,195,210,230,239',). For emulated (grid 92) re-fits of the static split.
usage: python dev/build_v312.py   (reads sub_v310.py, writes sub_v312.py)"""
SRC, OUT = "sub_v310.py", "sub_v312.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep('#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207', '#ifndef OKC_WGSA\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207\n#endif')
rep('#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174', '#ifndef OKC_WGSB\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\n#endif')
rep('''def _X__main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(_X_MAIN_DEFINES):
        return _X_MAIN_FALLBACK_DEFINES
    return _X_MAIN_DEFINES''', '''def _X__main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(_X_MAIN_DEFINES):
        return _X_MAIN_FALLBACK_DEFINES
    return tuple(_X_MAIN_DEFINES) + tuple(globals().get("_X_WGS", ()))   # v312: cost-table overrides''')
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))', '_X_WGS = ()   # v312: extra -D defines for the external MoE build (WGS cost tables)\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
