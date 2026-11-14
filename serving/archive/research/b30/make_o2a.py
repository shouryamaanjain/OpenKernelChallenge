"""Batch 30: o2a = o2 with the epilogue's stores through one generic pointer (the variant whose CPU build was verified:
no spill, no ptxas warning, token builds identical). Writes diffs/o2a_generic_stores_verified.diff, variants/o2a/.
Run after make_ovl.py: python3 -I make_o2a.py"""
import difflib
import pathlib
import subprocess

H = pathlib.Path(__file__).resolve().parent
R = H.parent
base = (R / "b29" / "base" / "nvfp4_experts.cuh").read_text()
t = (H / "variants" / "o2" / "nvfp4_experts.cuh").read_text()


def rep(t, a, b):
    assert t.count(a) == 1, a[:70]
    return t.replace(a, b)


t = rep(t, """  int base;           // W2: the unit's first pair-list entry
  uint32_t t13;       // W13: this lane's first element in the staging tile (shared address)
  __nv_bfloat16* zb;  // W2: this lane's zbuf feature column""",
        """  int base;            // W2: the unit's first pair-list entry
  unsigned char* ptr;  // W13: this lane's first element in the staging tile; W2: its zbuf feature column""")
t = rep(t, "      t13 = smem_u32(T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16);",
        "      ptr = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16;")
t = rep(t, "      zb = p.zbuf + S.coff + 16 * (d.mt + warp) + g;",
        "      ptr = reinterpret_cast<unsigned char*>(p.zbuf + S.coff + 16 * (d.mt + warp) + g);")
t = rep(t, """          const __nv_bfloat16 y = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
          asm volatile("st.shared.b16 [%0], %1;" ::"r"(t13 + (j + q) * 256 + h * 16), "h"(__bfloat16_as_ushort(y))
                       : "memory");""",
        """          *reinterpret_cast<__nv_bfloat16*>(ptr + (j + q) * 256 + h * 16) =
              __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);""")
t = rep(t, """    } else {  // epilogue_wc's iteration j
#pragma unroll""", """    } else {  // epilogue_wc's iteration j
      __nv_bfloat16* zb = reinterpret_cast<__nv_bfloat16*>(ptr);
#pragma unroll""")
v = H / "variants" / "o2a"
v.mkdir(parents=True, exist_ok=True)
for f in (R / "b29" / "base").glob("nvfp4_experts*.cuh"):
    (v / f.name).write_text(f.read_text())
(v / "nvfp4_experts.cuh").write_text(t)
cf = R / "b25" / "venv" / "bin" / "clang-format"
style = R.parent / "wt-b" / "python" / "sglang" / "kernels" / "jit" / ".clang-format"
t = subprocess.run([str(cf), f"--style=file:{style}", str(v / "nvfp4_experts.cuh")], capture_output=True, text=True,
                   check=True).stdout
(v / "nvfp4_experts.cuh").write_text(t)
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
d = "".join(difflib.unified_diff(base.splitlines(True), t.splitlines(True), f"a/{K}", f"b/{K}", n=3))
(H / "diffs" / "o2a_generic_stores_verified.diff").write_text(d)
print("o2a added lines:", sum(1 for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")))
