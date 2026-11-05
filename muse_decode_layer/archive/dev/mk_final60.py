"""Build a final from sub_final59.py (= final56 + OFK + LT-search strip + release3) with:
  (1) the _moe_mod build fix (compile each build with its own key flags), (2) INAEL only (inter-row stores L2::evict_last,
  _MOEX bit 64), (3) dead-at-default dispatch lines removed to stay < 1 MB (wgemmc XM 2 and ssel-3 <16,4> / <32,4> instances,
  the unused T=32 wq instance + _UNPC32), (4) defaults from KEY=VALUE args (e.g. OFK=10 OFK_PC=2,4,4,4 MOEX=80 A7_CARVE1=1).
usage: python3 dev/mk_final60.py OUT [KEY=VALUE ...]"""
import sys

out = sys.argv[1]
kv = dict(a.split("=", 1) for a in sys.argv[2:])
s = open(kv.pop("BASE", "sub_final59.py")).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


# (1) build fix
rep("'-DDQ_GRAB=1', '-DWMMA16'] + _moe_flags(b, v)", "'-DDQ_GRAB=1', '-DWMMA16'] + list(key[1])")
# (2) INAEL only
if int(kv.get('MOEX', '16')) & 64:
    rep("""__device__ __forceinline__ void epilogue(""", """#ifdef INAEL
    __device__ __forceinline__ void st_el_b16(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(a), "h"(__bfloat16_as_ushort(v)), "l"(pol) : "memory");
    }
    #endif
    __device__ __forceinline__ void epilogue(""")
    rep("""inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);""", """#ifdef INAEL
    {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    st_el_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua), pol);
    st_el_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub), pol);
    }
    #else
    inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
    #endif""")
    rep("""    if (x & 16) and "-DDBG_NOW" not in f:
            f = f + ["-DWSTEP8"]
        return f""", """    if (x & 16) and "-DDBG_NOW" not in f:
            f = f + ["-DWSTEP8"]
        if x & 64:
            f = f + ["-DINAEL"]
        return f""")

# (3) dead-at-default dispatch lines
import re
for pat in [r"\nif \(xu_ && \(\(prew >> 30\) & 1\)\) wgemmc_launch<8, 8, false, true, 2>\([^\n]*\);\nelse if",
            ]:
    m = re.search(pat, s)
    assert m, pat
    s = s[:m.start()] + "\nif" + s[m.end():]
for line_start in ["else if (TN == 16 && ssel == 3) wgemmc_launch<16, 4>(", "else if (TN == 32 && ssel == 3) wgemmc_launch<32, 4>(",
                   "else if (TN == 8 && deep_) wgemmc_launch<8, 14>(", "else if (TN == 8 && ssel == 3) wgemmc_launch<8, 12>(",
                   "else if (TN == 8 && ssel == 2) wgemmc_launch<8, 6>(", "else if (TN == 16 && deep_) wgemmc_launch<16, 14>("]:
    i = s.index(line_start); j = s.index("\n", i)
    s = s[:i] + s[j + 1:]
rep(" X(32, 1, 1, 12, 32, 1, 4)", "")
rep("""        elif m <= 32 and _UNPC32: nt, ws, xs = _UNPC32
""", "")
i = s.index("_UNPC32 = tuple("); j = s.index("\n", i)
s = s[:i] + s[j + 1:]
# (3b) more dead code: wgemmc XM == 2 block (its only instance was removed above), bnd6 knobs, NWG 4 OFK dispatch if NWG 2
i = s.index("if constexpr (XM == 2) {\nconstexpr int NXL")
j = s.index("} else if constexpr (XU) mbar_wait(smem_u32(xfb), 0);", i)
s = s[:i] + "if constexpr (XU) mbar_wait(smem_u32(xfb), 0);" + s[j + len("} else if constexpr (XU) mbar_wait(smem_u32(xfb), 0);"):]
for k_ in ("_BND6 = ", "_BND6_NT = ", "_BND6_MAXT = "):
    i = s.index(k_); j = s.index("\n", i)
    s = s[:i] + s[j + 1:]
if kv.get("OFK_NWG") == "2":
    i = s.index("if (nwg == 2) {\nif (TN == 8) ofk_launch<8, 2>")
    j = s.index("else ofk_launch<32, 4>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\n}\n", i) + len("else ofk_launch<32, 4>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\n}\n")
    s = s[:i] + "if (TN == 8) ofk_launch<8, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\nelse if (TN == 16) ofk_launch<16, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\nelse ofk_launch<32, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);\n" + s[j:]
    for tn, r in ((8, 14), (16, 10), (32, 8)):
        old = "{ if (nwg == 2) ofkr_launch<%d, 2, %d>(xm3, wp, o, T, N, zp, zn4, pc); else ofkr_launch<%d, 4, %d>(xm3, wp, o, T, N, zp, zn4, pc); }" % (tn, r, tn, r)
        if old in s:
            s = s.replace(old, "ofkr_launch<%d, 2, %d>(xm3, wp, o, T, N, zp, zn4, pc);" % (tn, r))
# (4) defaults
envmap = {"OFK": ('_OFK = int(os.environ.get("MUSE_OFK", "', '"))'),
          "OFK_PC": ('_OFK_PC = [int(v) for v in os.environ.get("MUSE_OFK_PC", "', '").split(",")]'),
          "MOEX": ('_MOEX = int(os.environ.get("MUSE_MOEX", "', '"))'),
          "A7_CARVE1": ('_A7_CARVE1 = int(os.environ.get("MUSE_A7_CARVE1", "', '"))'),
          "MOEDQ1PC": ('_MOEDQ1PC = ', '\n'),
          "OFK_NWG": ('_OFK_NWG = int(os.environ.get("MUSE_OFK_NWG", "', '"))'),
          "OFK_RING": ('_OFK_RING = int(os.environ.get("MUSE_OFK_RING", "', '"))'),
          "OFK_R": ('_OFK_R = [int(v) for v in os.environ.get("MUSE_OFK_R", "', '").split(",")]')}
for k, v in kv.items():
    pre, post = envmap[k]
    i = s.index(pre) + len(pre); j = s.index(post, i)
    s = s[:i] + v + s[j:]
compile(s, out, "exec")
open(out, "w").write(s)
n = len(s.encode())
print(out, n, "bytes", kv)
print("WARNING: over 1 MB, run dev/release3.sh on it") if n >= 1_000_000 else None
