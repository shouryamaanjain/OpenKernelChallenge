"""Make the external WGS kernel's job token cap (OKC_FT_T, default 64) overridable and instantiate only the
n-tile variants a build can run (NTT <= FT_T / 8): a bs <= 32 build with -DOKC_FT_T=32 carries 8 of the 16
wgs_seg bodies (smaller kernel; x slots of 16 KB). Also -DOKC_WGSNS=k (weight ring slots, default 3; with MERGEF
pass -DOKC_WGSNX=k too). Default builds are unchanged (same variants, same code).
usage: python tools/patch_ftt.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#define OKC_FT_T 64\n", "#ifndef OKC_FT_T\n#define OKC_FT_T 64  // (tools/patch_ftt.py: -DOKC_FT_T=32 for bs <= 32 builds)\n#endif\n")
args = "(p, S, ring, u, s0, s1, slot, seq, pd)"
old_sw = "".join(f"      case {k}: wgs_seg<PB, {k}>{args}; break;\n" for k in range(1, 8)) + \
         f"      default: wgs_seg<PB, 8>{args}; break;\n"
new_sw = "".join(f"      case {k}: if constexpr (WGS_NT > {k}) {{ wgs_seg<PB, {k}>{args}; break; }} [[fallthrough]];\n"
                 for k in range(1, 8)) + f"      default: wgs_seg<PB, WGS_NT>{args}; break;\n"
rep(old_sw, new_sw)
# weight ring slots overridable (-DOKC_WGSNS=4 with -DOKC_WGSNX=4 under MERGEF; fits beside 16-KB x slots at FT_T 32)
rep("constexpr int WGS_NS = 3;                       // weight ring slots",
    "#ifndef OKC_WGSNS\n#define OKC_WGSNS 3\n#endif\nconstexpr int WGS_NS = OKC_WGSNS;               // weight ring slots")
rep("constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices",
    "constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;  // barrier indices")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
