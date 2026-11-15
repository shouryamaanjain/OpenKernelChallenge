"""Batch 34 diff 01: dead code of the expert kernel headers, no behaviour change (SASS identity checked by
compile/build.sh). Writes diffs/01_kernel_dead_code.diff and variants/d01/. Run: python3 -I make_d01.py"""
import difflib
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
D = "python/sglang/kernels/jit/csrc/muse_spark/"


def rep(text, old, new):
    assert text.count(old) == 1, old[:90]
    return text.replace(old, new)


k = (TREE / D / "nvfp4_experts.cuh").read_text()
x = (TREE / D / "nvfp4_experts_ptx.cuh").read_text()

# A16 cost knob: the A16 variant no longer exists (n16 is always 0)
k = rep(k, """#ifndef CA16
#define CA16 10  // ... of an A16 unit (9-16 tokens: two MMAs per decoded word)
#endif
""", "")
# sub-queue claims are gone; the layout comment was mangled by the formatter
k = rep(k, """// control words in global memory (zero between calls)
// C_DQS + 2 seg + ph: sub-queue claims
constexpr int C_XPREP = 2, C_DQ = 4, C_DQS = 8, C_CNT1 = 64, C_CNT2 = 96;""",
        """// control words in global memory (zero between calls), offsets within a counter set: C_DQ + ph pool claims,
// C_CNT1 / C_CNT2 + expert finished m-tiles
constexpr int C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;""")
k = rep(k, """constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
//  // ctrl: [unused 0, 256) [set 0] [set 1] [generation]  // C_DQ + ph: pool claims  // cnt1/cnt2: finished m-tiles per
//  expert
""", """// ctrl: [0, 256) per-device words (C_PREVN), counter set 0, counter set 1, then the generation
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
""")
k = rep(k, """#ifndef SS_NS
#define SS_NS 700
#endif
#ifndef DF_MAXE
#define DF_MAXE 4
#endif
""", "")
# the local / global unit pools this comment describes were replaced by the dynamic pool
k = rep(k, """// Unit pools: every A expert's NMT m-tiles = [static: NMT - lp - lg][local pool: lp][global slice: lg].
// Static parts of all
// A experts, expert-major, are split over the CTAs as before; an expert's local pool is claimed first by the CTAs whose
// static range touched it (no expert switch for them); the global pool = every expert's slice, expert-major, for CTAs
// that run out early. Pool budget D (A units) of the phase: 3/4 local, 1/4 global.
__host__ __device__ __forceinline__ int lpool_lp(int D, int nAe, int NMT) {
  if (nAe <= 0) return 0;
  const int lp = D * 3 / 4 / nAe;
  return lp < NMT / 4 ? lp : NMT / 4;
}
__host__ __device__ __forceinline__ int lpool_lg(int D, int nAe, int NMT) {
  if (nAe <= 0) return 0;
  const int lg = (D - lpool_lp(D, nAe, NMT) * nAe) / nAe;
  return lg < NMT / 8 ? lg : NMT / 8;
}

""", "")
k = rep(k, """// Loader warp (lane 0): the token tile of every W stage, one TMA from the packed tiles (xp: written by every CTA
// at kernel start; ip: written by the W13 epilogues), into the stage's slot after its weights, on the same barrier.
__device__ __forceinline__ unsigned char* smem_dyn() {
  extern __shared__ __align__(128) unsigned char smem_d[];
  return smem_d;
}
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ void loader(""", """__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Loader warp (lane 0): the token tile of every W stage, one TMA from the packed tiles (xp: written by every CTA
// at kernel start; ip: written by the W13 epilogues), into the stage's slot after its weights, on the same barrier.
__device__ void loader(""")
k = rep(k, """// A unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile
template <bool PROBE = false>
__device__ __forceinline__ void stage_mma(
    const unsigned char* st_smem,
    int warp,
    int lane,
    const uint4 (&bq)[8][2],
    float (&acc)[4],
    uint32_t pb0 = 0,
    uint32_t pp0 = 0,
    uint32_t pb1 = 0,
    uint32_t pp1 = 0,
    uint32_t* pok = nullptr) {""", """// A unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile
__device__ __forceinline__ void
stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2], float (&acc)[4]) {""")
k = rep(k, """#ifndef STAG_A_NS
#define STAG_A_NS 450
#endif
#ifndef STAG_W_NS
#define STAG_W_NS 350
#endif
""", "")
for name, body in (("mbar_try", None), ("prefetch_l1", None), ("cp_async_arrive", None), ("fence_proxy_async", None)):
    start = x.index(f"__device__ __forceinline__ {'bool' if name == 'mbar_try' else 'void'} {name}(")
    end = x.index("\n}\n", start) + 3
    x = x[:start] + x[end:]

var = HERE / "variants" / "d01"
var.mkdir(parents=True, exist_ok=True)
for f in (TREE / D).glob("nvfp4_experts*.cuh"):
    shutil.copy(f, var / f.name)
(var / "nvfp4_experts.cuh").write_text(k)
(var / "nvfp4_experts_ptx.cuh").write_text(x)
CF = HERE.parent / "b25" / "venv" / "bin" / "clang-format"
STYLE = TREE / "python/sglang/kernels/jit/.clang-format"
out = []
for name in ("nvfp4_experts.cuh", "nvfp4_experts_ptx.cuh"):
    txt = subprocess.run([str(CF), f"--style=file:{STYLE}", str(var / name)], capture_output=True, text=True,
                         check=True).stdout
    (var / name).write_text(txt)
    a = (TREE / D / name).read_text().splitlines(True)
    out += difflib.unified_diff(a, txt.splitlines(True), f"a/{D}{name}", f"b/{D}{name}", n=3)
(HERE / "diffs").mkdir(exist_ok=True)
(HERE / "diffs" / "01_kernel_dead_code.diff").write_text("".join(out))
print("diff 01:", sum(l.startswith("-") and not l.startswith("---") for l in out), "lines removed,",
      sum(l.startswith("+") and not l.startswith("+++") for l in out), "added")
