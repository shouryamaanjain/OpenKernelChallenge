"""Batch 32 A: the route-row combine with one token per consumer warp, against the wt-b snapshot in ../b29/base/.
Writes combine_per_warp.diff and variant/ (the four headers) for CPU compiles; variant_tl/ = variant + ../b31's
timeline.diff (applied with patch) for the instrumented build.
Run: python3 -I make_combine.py"""
import difflib
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parent
BASE = R / "b29" / "base"
K = "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh"
SRC = (BASE / "nvfp4_experts.cuh").read_text()


def rep(text, old, new):
    assert text.count(old) == 1, old[:90]
    return text.replace(old, new)


NEW = r'''// Route-row launches: one token per consumer warp at a time, no barrier per token. This CTA's tokens are
// j = blockIdx.x + k G (as in combine); warp w takes k = w, w + NCW, ..., so every token of the launch, zero-route
// tokens included, is combined once. The warp walks the 8 feature chunks of 512 itself, lane l holding features
// [512 c + 16 l, +16) of chunk c: each chunk's partial sum and shuffle tree is the one consumer warp c computes in
// combine, the chunk sums are added in order 0..7 from zero as combine adds S.cred, routes go in ascending order,
// and every expression is combine's. z goes through this warp's share of the (idle) ring, two z rows: a route's row
// is staged whole for the sums of squares (polled until no slice holds a sentinel), and with more than two routes
// chunk c of every route is staged again (two chunks deep) for the weighted sum. Rolled loops: this code runs once
// per launch, cold.
__device__ __forceinline__ void combine_rows(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int RU4 = HD / 8;  // uint4 of one z row
  static_assert(NSLOT * SLOT >= NCW * 2 * RU4 * 16, "two z rows per consumer warp in the ring");
  // slot s: a row [chunk][32 lanes][2], or one chunk of every route [route][32 lanes][2]
  uint4* zs = reinterpret_cast<uint4*>(ring) + (size_t)warp * 2 * RU4 + lane * 2;
  const int tok0 = __ldg(p.launch_tokens + p.launch);
  const int ntok = __ldg(p.launch_tokens + p.launch + 1) - tok0;
  // the ring is shared: no warp stages z into it before every consumer warp of the CTA is done with its last unit
  if ((int)blockIdx.x < ntok) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  const int step = NCW * (int)gridDim.x;
  int j = (int)blockIdx.x + warp * (int)gridDim.x;
  int entry = j < ntok ? __ldg(p.token_rows + tok0 + j) : 0;
#pragma unroll 1
  for (; j < ntok; j += step) {
    const int t = tok0 + j;
    const int row0 = (entry & TOKEN_ROWS_FIRST_MASK) - p.launch * MAXM, n = entry >> TOKEN_ROWS_SHIFT;
    if (j + step < ntok) entry = __ldg(p.token_rows + t + step);  // the next token's, one token ahead
    const float topw = lane < n ? __ldg(p.topw + row0 + lane) : 0.f;
    const uint4* zg = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)row0 * HD) + lane * 2;
    auto stage_row = [&](int r) {
#pragma unroll 1
      for (int c = 0; c < 8; c++) {
        cp_async16(smem_u32(zs + (r & 1) * RU4 + c * 64), zg + (size_t)r * RU4 + c * 64);
        cp_async16(smem_u32(zs + (r & 1) * RU4 + c * 64 + 1), zg + (size_t)r * RU4 + c * 64 + 1);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll 1
    for (int r = 0; r < min(n, 2); r++)
      stage_row(r);
    float coef = 0.f;
#pragma unroll 1
    for (int r = 0; r < n; r++) {
      if (r + 1 < n)
        asm volatile("cp.async.wait_group 1;" ::: "memory");
      else
        asm volatile("cp.async.wait_group 0;" ::: "memory");
      uint4* zr = zs + (r & 1) * RU4;
      for (int ns = 32;; ns = min(ns * 2, 128)) {  // a slice not written yet holds 0xFFFF: re-read until none does
        bool stale = false;
#pragma unroll 1
        for (int c = 0; c < 8; c++)
          stale |= has_sent4(zr[c * 64]) | has_sent4(zr[c * 64 + 1]);
        if (!__any_sync(FULL, stale)) break;
        __nanosleep(ns);
#pragma unroll 1
        for (int c = 0; c < 8; c++) {
          zr[c * 64] = __ldcg(zg + (size_t)r * RU4 + c * 64);
          zr[c * 64 + 1] = __ldcg(zg + (size_t)r * RU4 + c * 64 + 1);
        }
      }
      float tot = 0.f;
#pragma unroll 1
      for (int c = 0; c < 8; c++) {
        const float* pw = S.postw + c * (HD / NCW) + lane * 16;
        const uint4 z0 = zr[c * 64], z1 = zr[c * 64 + 1];
        const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          const float ax = a.x * pw[2 * q], ay = a.y * pw[2 * q + 1];
          s += ax * ax + ay * ay;
        }
        zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          const float ax = a.x * pw[8 + 2 * q], ay = a.y * pw[9 + 2 * q];
          s += ax * ax + ay * ay;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          s += __shfl_xor_sync(FULL, s, o);
        tot += s;
      }
      if (lane == r) coef = topw * rsqrtf(tot * (1.f / HD) + 1e-8f);
      if (r + 2 < n) stage_row(r + 2);  // into this route's slot: with more than two routes, chunks are restaged below
    }
    // the next token's rows towards L2 while this token's weighted sum runs (its entry has arrived by now)
    if (j + step < ntok) {
      const int nr = entry >> TOKEN_ROWS_SHIFT;
      const uint4* zn = reinterpret_cast<const uint4*>(
                            p.zbuf + S.coff + (size_t)((entry & TOKEN_ROWS_FIRST_MASK) - p.launch * MAXM) * HD) +
                        lane * 2;
#pragma unroll 1
      for (int i = 0; i < nr * 8; i++)
        prefetch_l2(zn + (size_t)(i >> 3) * RU4 + (i & 7) * 64);
    }
    auto stage_chunk = [&](int c) {
#pragma unroll 1
      for (int r = 0; r < n; r++) {
        cp_async16(smem_u32(zs + (c & 1) * RU4 + r * 64), zg + (size_t)r * RU4 + c * 64);
        cp_async16(smem_u32(zs + (c & 1) * RU4 + r * 64 + 1), zg + (size_t)r * RU4 + c * 64 + 1);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (n > 2) stage_chunk(0);
#pragma unroll 1
    for (int c = 0; c < 8; c++) {
      if (n > 2) {
        if (c + 1 < 8) {
          stage_chunk(c + 1);
          asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
          asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
      }
      const float* pw = S.postw + c * (HD / NCW) + lane * 16;
      float o[16];
#pragma unroll
      for (int q = 0; q < 16; q++)
        o[q] = 0.f;
#pragma unroll 1
      for (int r = 0; r < n; r++) {
        const float cf = __shfl_sync(FULL, coef, r);
        const uint4* zp = zs + (n <= 2 ? r * RU4 + c * 64 : (c & 1) * RU4 + r * 64);
        const uint4 z[2] = {zp[0], zp[1]};
        const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          o[2 * q] += cf * (a.x * pw[2 * q]);
          o[2 * q + 1] += cf * (a.y * pw[2 * q + 1]);
        }
      }
      uint4 ov[2];
      __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
      for (int q = 0; q < 8; q++)
        oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
      uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + c * (HD / NCW) + lane * 16);
      op[0] = ov[0];
      op[1] = ov[1];
    }
  }
}

'''

out = rep(SRC, """// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid;""",
          NEW + """// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid;""")
out = rep(out, """__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;              // features per warp""",
          """__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  if constexpr (ROUTE_ROWS) {
    combine_rows(p, S, ring, warp, lane);
    return;
  }
  constexpr int FPW = HD / NCW;              // features per warp""")
var = HERE / "variant"
var.mkdir(exist_ok=True)
for f in BASE.glob("nvfp4_experts*.cuh"):
    shutil.copy(f, var / f.name)
(var / "nvfp4_experts.cuh").write_text(out)
CF = R / "b25" / "venv" / "bin" / "clang-format"
STYLE = R.parent / "wt-b" / "python" / "sglang" / "kernels" / "jit" / ".clang-format"
txt = subprocess.run([str(CF), f"--style=file:{STYLE}", str(var / "nvfp4_experts.cuh")], capture_output=True,
                     text=True, check=True).stdout
(var / "nvfp4_experts.cuh").write_text(txt)
diff = "".join(difflib.unified_diff(SRC.splitlines(True), txt.splitlines(True), f"a/{K}", f"b/{K}", n=3))
(HERE / "combine_per_warp.diff").write_text(diff)
# the same plus the timeline instrumentation (research/b31/timeline.diff), for the timeline's combine share
vt = HERE / "variant_tl"
if vt.exists():
    shutil.rmtree(vt)
shutil.copytree(var, vt)
tree = HERE / "tl_tree"
if tree.exists():
    shutil.rmtree(tree)
d = tree / "python/sglang/kernels/jit/csrc/muse_spark"
d.mkdir(parents=True)
for f in var.glob("nvfp4_experts*.cuh"):
    shutil.copy(f, d / f.name)
r = subprocess.run(["patch", "-p1", "-d", str(tree), "-i", str(R / "b31" / "timeline.diff")], capture_output=True,
                   text=True)
print(r.stdout.strip(), r.stderr.strip())
assert r.returncode == 0, "timeline.diff does not apply on top"
for f in d.glob("nvfp4_experts*.cuh"):
    shutil.copy(f, vt / f.name)
shutil.rmtree(tree)
print("wrote combine_per_warp.diff, variant/, variant_tl/ (+ timeline.diff)")
