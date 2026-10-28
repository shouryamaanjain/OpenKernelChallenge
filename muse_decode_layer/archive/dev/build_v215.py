"""v215 = v211 + moeh with multi-granule stages for mma.sync units (variants: 1 GPS 2, 2 MSMAX 32, 3 STG). Older: v213 = v211 + moeh (claimer / loader / packing-first build) with compile variants _MOEHV: 0 base, 1 -DMH_CONT
(contiguous weight stages; prepare adds the repacked copy), 2 -DMH_STG (staged epilogues). Was: v212 = v211 + the layer-only T >= 16 MoE "moeh" (dev/moeh: dynamic 128-row units over all tokens of an expert pass,
wgmma N 8..128 in one pass, per-group W13 counters gating W2, packed token slabs, polling combine) replacing the
sibling's moe_forward for _MOEHX_T <= T <= 256 (knob _MOEHX, env MUSE_MOEHX, default 1).
usage: python build_v212.py src.py out.py [tag]"""
import re, sys, importlib.util, os

SRC, OUT = sys.argv[1:3]
TAG = sys.argv[3] if len(sys.argv) > 3 else "v215"
s = open(SRC).read()
spec = importlib.util.spec_from_file_location("moeh_src", os.path.join(os.path.dirname(os.path.abspath(__file__)), "moeh", "moeh_src.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# module source + loader, right before the moe8 section
anchor = "# --- moe8: routed experts for T <= 8"
assert s.count(anchor) == 1
mod = ("# --- moeh: the layer's own T >= 16 MoE (dev/moeh/gen.py)\n"
       "MOEH_SRC = r'''" + M.MOEH_SRC + "'''\n"
       "MOEH_CPP = " + repr(M.MOEH_CPP) + "\n"
       "_MOEH_VARIANTS = [[], [\"-DMH_LDSM\"], [\"-DMH_GPS=2\"], [\"-DMH_MSMAX=32\", \"-DMH_LDSM\"]]   # _MOEHV selects (compiled: _MOEHV_BUILD)\n"
       "_moeh = {}\n\n\n"
       "def _moeh_mod(v=None):\n"
       "    v = _MOEHV if v is None else v\n"
       "    if v not in _moeh:\n"
       "        os.environ[\"TORCH_CUDA_ARCH_LIST\"] = \"9.0a\"\n"
       "        _moeh[v] = load_inline(\"muse_layer_" + TAG + "_mh\" + str(v), cpp_sources=MOEH_CPP, cuda_sources=MOEH_SRC, functions=[\"moeh_forward\"],\n"
       "                               extra_cuda_cflags=[\"-O3\", \"-gencode=arch=compute_90a,code=sm_90a\", \"--use_fast_math\"] + _MOEH_VARIANTS[v], verbose=False)\n"
       "    return _moeh[v]\n\n\n")
s = s.replace(anchor, mod + anchor)
# build thread
rep("+ ((_moe8_mod,) if _MOE8 else ())]", "+ ((_moe8_mod,) if _MOE8 else ()) + (tuple((lambda v=v: _moeh_mod(v)) for v in _MOEHV_BUILD) if _MOEHX else ())]")
# knobs
rep('_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))',
    '_MOEHX = int(os.environ.get("MUSE_MOEHX", "1"))   # T in [_MOEHX_T, 256]: the layer\'s own MoE (moeh) instead of the sibling\'s\n'
    '_MOEHX_T = int(os.environ.get("MUSE_MOEHX_T", "9"))\n'
    '_MOEHV = int(os.environ.get("MUSE_MOEHV", "0"))   # moeh compile variant (see _MOEH_VARIANTS)\n'
    '_MOEHV_BUILD = [int(v) for v in os.environ.get("MUSE_MOEHV_BUILD", "0,1,2,3").split(",")]   # variants compiled in prepare\n'
    '_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))')
# state
rep('    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)\n',
    '    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)\n'
    '    if _MOEHX:   # moeh: token slabs [32 experts][32 granules][64 KB], bf16 expert outputs per route, counters (zero at rest)\n'
    '        st["hxp"] = torch.zeros((32 * 32 * 65536,), dtype=torch.uint8, device=dev)\n'
    '        st["hip"] = torch.zeros((32 * 32 * 65536,), dtype=torch.uint8, device=dev)\n'
    '        st["hy"] = torch.zeros((256 * 8, 4096), dtype=torch.bfloat16, device=dev)\n'
    '        st["hctrl"] = torch.zeros((256,), dtype=torch.int32, device=dev)\n'
    '        if False:   # MH_CONT: [expert][row block][granule][8 m-tiles][1152 B]\n'
    '            st["hw1"] = st["mw1"].view(32, 64, 8, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()\n'
    '            st["hw2"] = st["mw2"].view(32, 32, 8, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()\n')
# call sites: T <= 32 (after moeprep, non-moe8) and T > 32
CALL = ('_moeh_mod().moeh_forward(pn, ids, wts, data["local_start"], *((st["hw1"], st["hw2"]) if False else (st["mw1"], st["mw2"])), st["mgs1"], st["mgs2"], st["post_w32"],\n'
        '                                        st["hxp"], st["hip"], st["hy"], moe, st["hctrl"], st["mgrid"])')
rep("""          else:
            hy = _MOEH > 0 and T >= _MOEH_T   # hybrid here too: the hot experts on the moe session's W path
""", """          elif _MOEHX and T >= _MOEHX_T:
            """ + CALL + """
          else:
            hy = _MOEH > 0 and T >= _MOEH_T   # hybrid here too: the hot experts on the moe session's W path
""")
rep("""        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0)
        hy = _MOEH > 0 and T <= 256
""", """        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0)
        hy = _MOEH > 0 and T <= 256
        if _MOEHX and T <= 256:
            hy = None
            """ + CALL.replace("\n                                        ", "\n                                    ") + """
""")
rep("""        if hy:   # hybrid: moe8 takes the experts with at most _MOEH tokens (-> moeA), the moe session's kernel the rest""",
    """        if hy is None:
            pass
        elif hy:   # hybrid: moe8 takes the experts with at most _MOEH tokens (-> moeA), the moe session's kernel the rest""")
# the T > 32 sibling call must be skipped when moeh ran: guard it
old_t32 = """        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20),
                               pr, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])"""
rep(old_t32, "        if hy is not None:\n    " + old_t32.replace("\n", "\n    "))
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8|_mh)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
