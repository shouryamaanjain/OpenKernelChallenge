"""v409 MPL2 (the moe session's sub_v150 flag, H200-adopted in their A path since v154): in MPASS builds, the A units of
an expert that runs several 8-column passes (S.nche > 1) stream with evict_normal instead of evict_first, so the other
pass's copy of each unit (another CTA, about the same time) hits L2 instead of DRAM. Bitwise identical outputs.
Knob _MPL2 (default 1) adds -DMPL2 to every MPASS sibling build (T 9..16 bucket; T 17..32 only with _MOEV 5).
_AB_MOE_PRE: extra (bucket, v, mpl2) sibling builds compiled in prepare's parallel phase (in-job A/B probes).
usage: python3 dev/build_v409.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("""const uint32_t dst = ring_s + slot * STAGE;
if (!w) {
mbar_expect_tx(full, STAGE);
tma_load_ef(dst, base, STAGE, full, pol);
} else {""", """const uint32_t dst = ring_s + slot * STAGE;
if (!w) {
mbar_expect_tx(full, STAGE);
#if defined(MPL2) && defined(MPASS)
tma_load_ef(dst, base, STAGE, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
tma_load_ef(dst, base, STAGE, full, pol);
#endif
} else {""")
rep("""    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    return f
""", """    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    if _MPL2 and "-DMPASS" in f:   # v409
        f = f + ["-DMPL2"]
    return f
""")
rep("""_MOEX_PRE = []
""", """_MOEX_PRE = []
_MPL2 = int(os.environ.get("MUSE_MPL2", "1"))   # v409: the moe session's MPL2 (multi-pass A units keep evict_normal)
_AB_MOE_PRE = []   # v409: [(bucket, v, mpl2), ...] extra sibling builds in prepare's parallel phase (probes)
""")
rep("""def _moe_pre():
    seen = {(bool(_MOEV), tuple(_moe_flags(b, _MOEV, _MOEX))) for b in (0, 8, 16, 32)}
    out = []
""", """def _moe_pre():
    global _MPL2
    seen = {(bool(_MOEV), tuple(_moe_flags(b, _MOEV, _MOEX))) for b in (0, 8, 16, 32)}
    out = []
    for b_, v_, m_ in _AB_MOE_PRE:   # v409: probe builds with an explicit MPL2 setting
        m0 = _MPL2
        _MPL2 = m_
        fl = tuple(_moe_flags(b_, v_, _MOEX))
        _MPL2 = m0
        if (bool(v_), fl) not in seen:
            seen.add((bool(v_), fl))
            out.append(lambda b_=b_, v_=v_, fl_=fl: _moe_mod_flags(b_, v_, list(fl_)))
""")
rep("""        _moe_builds[key] = load_inline("muse_layer_v287_moe" + "".join("_" + f[2:].replace("=", "").lower() for f in key[1]) + ("" if v else "_v0"), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + (['-DCMPCT'] if v else ['-DMOE_UWARM', '-DMOE_HYB']) + ['-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + _moe_flags(b, v), verbose=False)
    return _moe_builds[key]
""", """        _moe_builds[key] = load_inline("muse_layer_v287_moe" + "".join("_" + f[2:].replace("=", "").lower() for f in key[1]) + ("" if v else "_v0"), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + (['-DCMPCT'] if v else ['-DMOE_UWARM', '-DMOE_HYB']) + ['-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + _moe_flags(b, v), verbose=False)
    return _moe_builds[key]


def _moe_mod_flags(b, v, fl):   # v409: a sibling build with explicit flags (probe prebuilds), same key as _moe_mod's
    key = (bool(v), tuple(fl))
    if key not in _moe_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe_builds[key] = load_inline("muse_layer_v287_moe" + "".join("_" + f[2:].replace("=", "").lower() for f in key[1]) + ("" if v else "_v0"), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + (['-DCMPCT'] if v else ['-DMOE_UWARM', '-DMOE_HYB']) + ['-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + list(fl), verbose=False)
    return _moe_builds[key]
""")
open(out_f, "w").write(s)
compile(s, out_f, "exec")
print("wrote", out_f, len(s.encode()))
