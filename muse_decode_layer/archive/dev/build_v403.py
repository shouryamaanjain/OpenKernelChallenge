"""v403 = v397 + SC6: the expert block scales of the moe8 (T = 1) and sibling (T 2..16) tile formats stored as 6-bit codes
(e5m3 byte - 192; zero scale -> 0): lossless whenever every nonzero |scale| >= 4 (the judge's scales are clamped to
[8, 448] -> bytes 200..247). GRAN 1152 -> 1120 (1024 B codes + 64 B low nibbles of lane pairs + 32 B 2-bit tops of lane
quads), moe8 w2 quad record 576 -> 560: -2.8% expert bytes. Only when XMOE runs T >= 17 (the sibling's T > 16 builds keep
1152). Knob _SC6 (1).
usage: python dev/build_v403.py sub_v397.py sub_v403.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


# --- CUDA: scale decode + loads (both sources) ---
S2 = ("__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {\n"
      "return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;\n}\n")
S2N = ("__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {\n"
       "#ifdef SC6\nreturn __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x7C007C00u;\n#else\n"
       "return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;\n#endif\n}\n"
       "__device__ __forceinline__ uint32_t ldsc(const unsigned char* g, int lane) {\n#ifdef SC6\n"
       "const uint32_t wl = *reinterpret_cast<const uint32_t*>(g + 1024 + (lane >> 1) * 4);\n"
       "const uint32_t wh = *reinterpret_cast<const uint32_t*>(g + 1088 + (lane >> 2) * 4);\n"
       "return ((wl >> ((lane & 1) * 4)) & 0x0F0F0F0Fu) | (__funnelshift_l(wh, wh, 4 - 2 * (lane & 3)) & 0x30303030u);\n#else\n"
       "return *reinterpret_cast<const uint32_t*>(g + 1024 + lane * 4);\n#endif\n}\n"
       "__device__ __forceinline__ uint32_t ldsc2(const unsigned char* r, int lane) {\n#ifdef SC6\n"
       "const uint32_t wl = *reinterpret_cast<const uint32_t*>(r + 512 + (lane >> 2) * 4);\n"
       "const uint32_t wh = *reinterpret_cast<const uint32_t*>(r + 544 + (lane >> 3) * 4);\n"
       "return ((wl >> (((lane >> 1) & 1) * 16 + (lane & 1) * 4)) & 0x0F0Fu) | (__funnelshift_l(wh, wh, 4 - 16 * ((lane >> 2) & 1) - 2 * (lane & 3)) & 0x3030u);\n#else\n"
       "return *reinterpret_cast<const unsigned short*>(r + 512 + lane * 2);\n#endif\n}\n")
s = rep(s, S2, "SC6_HELPERS\n", 2)
s = rep(s, 'MOE_SRC = r"""', '_SC6H = r"""' + S2N + '"""\nMOE_SRC = r"""')
for nm in ("MOE_SRC", "MOE8_SRC"):
    a = s.index(nm + ' = r"""') + len(nm) + 7
    b = s.index('"""', a) + 3
    s = s[:b] + "\n" + nm + " = " + nm + '.replace("SC6_HELPERS\\n", _SC6H)' + s[b:]
s = rep(s, "constexpr int GRAN = 1152;\nconstexpr int STAGE = 32 * GRAN;",
        "#ifdef SC6\nconstexpr int GRAN = 1120;\n#else\nconstexpr int GRAN = 1152;\n#endif\nconstexpr int STAGE = 32 * GRAN;")
s = rep(s, "constexpr int GRAN = 1152, STAGE = 32 * GRAN;\nconstexpr int QB = 576;",
        "#ifdef SC6\nconstexpr int GRAN = 1120, STAGE = 32 * GRAN;\nconstexpr int QB = 560;\n#else\n"
        "constexpr int GRAN = 1152, STAGE = 32 * GRAN;\nconstexpr int QB = 576;\n#endif")
L32 = "*reinterpret_cast<const uint32_t*>("
s = rep(s, L32 + "gr + 1024 + lane * 4)", "ldsc(gr, lane)", 2)
for g in ("ga", "gb"):
    s = rep(s, L32 + g + " + 1024 + lane * 4)", "ldsc(" + g + ", lane)", 2)
for sl in ("slot", "slot_n"):
    for m in ("m0", "m1"):
        s = rep(s, L32 + "ring + " + sl + " * STAGE + " + m + " * GRAN + 1024 + lane * 4)",
                "ldsc(ring + " + sl + " * STAGE + " + m + " * GRAN, lane)")
s = rep(s, "*reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2)", "ldsc2(rec, lane)", 2)

# --- Python: builds ---
s = rep(s, '''    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    return f''', '''    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    if _SC6ON and b in (8, 16):
        f = f + ["-DSC6"]
    return f''')
s = rep(s, '''        _m8_builds[fixed] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''',
        '''        _m8_builds[fixed] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + ("_sc6" if _SC6ON else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''')
s = rep(s, '''extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []), verbose=False)''',
        '''extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []) + (["-DSC6"] if _SC6ON else []), verbose=False)''')

# --- Python: packing ---
s = rep(s, "def _m8_w2_quads(mw2):", '''def _sc6_ok(weights):
    for k in ("w13_sf", "w2_sf"):
        a = weights[k][:LOCAL_EXPERTS].float().abs()
        if not bool(((a >= 4.0) | (a == 0)).all()):
            return False
    return True

def _sc6_v(b):
    b = b.int()
    assert bool(((b == 0) | (b >= 192)).all())
    return torch.where(b == 0, torch.zeros_like(b), b - 192)

def _sc6_gran(x):
    sh = x.shape[:-1]
    v = _sc6_v(x[..., 1024:]).reshape(*sh, 16, 2, 4)
    lo = (v[..., 0, :] & 15) | ((v[..., 1, :] & 15) << 4)
    hv = (v.reshape(*sh, 8, 4, 4) >> 4) & 3
    hi = hv[..., 0, :] | (hv[..., 1, :] << 2) | (hv[..., 2, :] << 4) | (hv[..., 3, :] << 6)
    return torch.cat([x[..., :1024], lo.reshape(*sh, 64).to(torch.uint8), hi.reshape(*sh, 32).to(torch.uint8)], -1)

def _sc6_quad(x):
    sh = x.shape[:-1]
    v = _sc6_v(x[..., 512:]).reshape(*sh, 8, 2, 2, 2)
    lo = (v[..., 0, :] & 15) | ((v[..., 1, :] & 15) << 4)
    hv = (v.reshape(*sh, 4, 2, 4, 2) >> 4) & 3
    hi = hv[..., 0, :] | (hv[..., 1, :] << 2) | (hv[..., 2, :] << 4) | (hv[..., 3, :] << 6)
    return torch.cat([x[..., :512], lo.reshape(*sh, 32).to(torch.uint8), hi.reshape(*sh, 16).to(torch.uint8)], -1)

def _m8_w2_quads(mw2):''')
s = rep(s, '''    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)
''', '''    if _SC6ON:
        st["mw1"] = torch.stack([_sc6_gran(x) for x in st["mw1"]])
        st["mw2"] = torch.stack([_sc6_gran(x) for x in st["mw2"]])
        if _MOE8:
            st["mw2q"] = torch.stack([_sc6_quad(x) for x in st["mw2q"]])
    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)
''')
s = rep(s, '''    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
    _xok = False''', '''    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    global _SC6ON
    _SC6ON = bool(_SC6 and _XMOE and _XMOE_MINT <= 17 and _MOEBK and _x_sfx(weights) and _sc6_ok(weights))
    ths, errs = _build_start()
    _xok = False''')
s = rep(s, '_MOEH = 0\n', '_MOEH = 0\n_SC6 = int(os.environ.get("MUSE_SC6", "1"))   # v403: 6-bit expert block scales for moe8 / the T <= 16 sibling\n_SC6ON = False\n')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
