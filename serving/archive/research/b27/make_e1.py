"""e1 = W epilogues of route-row builds take more accumulator quads per loop iteration (fewer register-shift moves).
Against wt-b (base/). Writes diffs/e1_epilogue_quads.diff and variants/e1/. Run: python3 -I make_e1.py"""
import difflib
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
SRC = (HERE / "base" / "nvfp4_experts.cuh").read_text()

LOOP_OLD = """#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {"""
LOOP_NEW = """  constexpr int EQ = epi_quads<NV>();
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += EQ) {
#pragma unroll
    for (int q = 0; q < EQ; q++) {"""
SHIFT_OLD = """#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++)
      acc[i] = acc[i + 8];"""
SHIFT_NEW = """#pragma unroll
    for (int i = 0; i < NV / 2 - 4 * EQ; i++)
      acc[i] = acc[i + 4 * EQ];"""
HEAD_OLD = (
    "// W epilogues as rolled loops: two accumulator quads per iteration, then the (register) array shifts down by 8 with\n"
    "// static indices. Unrolled, each token variant's epilogue is ~9 KB of code that a CTA's first unit of the variant\n"
    "// fetches cold behind the in-flight weights.\n"
)
HEAD_NEW = (
    "// W epilogues as rolled loops: epi_quads accumulator quads (8 tokens each) per iteration, then the (register) array\n"
    "// shifts down by as many with static indices. Unrolled, each token variant's epilogue is ~9 KB of code that a CTA's\n"
    "// first unit of the variant fetches cold behind the in-flight weights; route-row launches run tens of W units per\n"
    "// CTA, so their larger bodies (fewer shift moves) pay that back, and the token builds keep 2.\n"
    "template <int NV>\n"
    "__host__ __device__ constexpr int epi_quads() {\n"
    "  return !ROUTE_ROWS ? 2 : (NV / 8) % 8 == 0 ? 8 : (NV / 8) % 4 == 0 ? 4 : 2;\n"
    "}\n"
)


def main():
    new = SRC
    assert new.count(HEAD_OLD) == 1 and new.count(LOOP_OLD) == 2 and new.count(SHIFT_OLD) == 2
    new = new.replace(HEAD_OLD, HEAD_NEW).replace(LOOP_OLD, LOOP_NEW).replace(SHIFT_OLD, SHIFT_NEW)
    d = "".join(difflib.unified_diff(SRC.splitlines(True), new.splitlines(True), "a/" + K, "b/" + K, n=3))
    (HERE / "diffs" / "e1_epilogue_quads.diff").write_text(d)
    v = HERE / "variants" / "e1"
    v.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "base").glob("nvfp4_experts*.cuh"):
        shutil.copy(f, v / f.name)
    (v / "nvfp4_experts.cuh").write_text(new)
    print("e1:", len(d.splitlines()), "diff lines")


main()
