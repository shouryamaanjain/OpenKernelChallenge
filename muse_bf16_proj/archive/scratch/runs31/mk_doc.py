# Build <dst> = <src> with the module docstring brought up to date (the kernels actually shipped). Docstring only.
#   python3 scratch/runs31/mk_doc.py <src.py> <dst.py> <module>
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
a = src.index('"""Dense projections with losslessly compressed weights')
b = src.index('"""', a + 3) + 3
DOC = '''"""Dense projections with losslessly compressed weights.

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB + 7 mantissa
bits) and a 4-bit code for the high byte (sign + exponent >> 1) covering 8 consecutive values of exponent >> 1
per sign. Values outside that window (about 1 in 7000) are escapes: the kernels add an exact correction
(+w*x - v*x, two mma with a single nonzero A element) from per-warp records, so every product uses the exact
BF16 weight. The router's FP32 weights run as a BF16 hi + lo pair (each compressed the same way) with FP32
accumulation. All partial sums are FP32 (or exact 64-bit fixed point); outputs are rounded once.

Kernels (see the CUDA sources):
- rd (m <= 16, some m = 32 routes): register-direct GEMV / GEMM. Each warp streams 1536-byte units (16 rows x 64 k of
  one strip, laid out step-major so all warps read adjacent addresses) straight into registers, decodes them into
  mma.sync A fragments (9 integer ops per 8 weights) and accumulates in FP32; the CTA sums its warps' partials in
  shared memory (thread block clusters + distributed shared memory when K is split). Variants: escape handling
  (VE / VEE / VEI / SWE), loop shape (UN2 / LEAN / PEEL / TL2), and BQ / BQX for qkv_gate, whose 2304 rows are 144
  strips: 132 CTAs, each with one strip plus 1/11 of one of the 12 extra strips (streamed by extra warps), the extra
  strips combined exactly through 64-bit counted fixed-point atomics.
- mq / wq (m = 16..32): TMA rings for W and x, mma.sync / RS-wgmma consumers, cluster split-K.
- wqx / wqxp (m <= 128): RS-wgmma GEMMs on the compressed weights with split-K exchanges; dg / og / ol: wgmma GEMMs on
  the BF16 weights (m = 32..256); lt: pinned cuBLASLt configurations.
- rq (z1 / zc / f32), rrt, rtc2, rtz, rtzy: router kernels (hi + lo planes, FP32 output).
prepare() times the candidate kernels of every (layer, token-count bucket) on the GPU it runs on (CUDA graph
replays, cold L2) after checking each against an FP64 reference, and dispatches the fastest; cuBLAS is the fallback.
"""'''
src = src[:a] + DOC + src[b:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes')
