"""Make moe_sf.py from moe_v341.py: our persistent MoE kernel with stock SGLang's rounding points.

Stock (Marlin + silu_and_mul + fused finalize) rounds each GEMM output to BF16, multiplies by the
BF16 global scale with BF16 rounding, and applies the post-expert norm weight in fp32 inside the
finalize. The kernel-track kernel kept fp32 through those steps. Only the first 5300 lines (our
kernel's CUDA source and glue) are edited.
"""
import re

src = open("moe_v341.py").read().split("\n")
head, tail = "\n".join(src[:5300]), "\n".join(src[5300:])


def sub(old, new, count):
    global head
    n = head.count(old)
    assert n == count, (old, n, count)
    head = head.replace(old, new)


sub("""  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}
""", """  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}
// fp32 -> BF16 (round to nearest even) -> fp32: the rounding points of the stock GEMM write-out
__device__ __forceinline__ float rb(float f) { return __bfloat162float(__float2bfloat16(f)); }
""", 1)
sub("const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;",
    "const float ga = rb(rb(v[0]) * gsc), gb = rb(rb(v[1]) * gsc), ua = rb(rb(v[2]) * gsc), ub = rb(rb(v[3]) * gsc);", 1)
sub("const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;", "const float w0 = gsc, w1 = gsc;", 1)
for i, w in ((0, 0), (2, 1), (1, 0), (3, 1)):
    sub(f"to_bf16(v[{i}] * w{w})", f"to_bf16(rb(v[{i}]) * w{w})", 3)
sub("const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;",
    "const float ga = rb(rb(acc[4 * j + h]) * gsc), ua = rb(rb(acc[4 * j + 2 + h]) * gsc);", 2)
sub("const float ga = acc[4 * q + h] * gsc, ua = acc[4 * q + 2 + h] * gsc;",
    "const float ga = rb(rb(acc[4 * q + h]) * gsc), ua = rb(rb(acc[4 * q + 2 + h]) * gsc);", 1)
sub("const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;", "const float w0 = gsc, w1 = gsc;", 2)
sub("to_bf16(acc[4 * j + h] * w0)", "to_bf16(rb(acc[4 * j + h]) * w0)", 1)
sub("to_bf16(acc[4 * j + 2 + h] * w1)", "to_bf16(rb(acc[4 * j + 2 + h]) * w1)", 1)
sub("to_bf16(acc[4 * q + h] * w0)", "to_bf16(rb(acc[4 * q + h]) * w0)", 1)
sub("to_bf16(acc[4 * q + 2 + h] * w1)", "to_bf16(rb(acc[4 * q + 2 + h]) * w1)", 1)

# final combine (the 8-consumer-warp version): the post-norm weight is applied here, in fp32
a, b = head.split("#else\n__device__ void combine(", 1)
n0 = b.index("\n}\n#endif")
body, rest = b[:n0], b[n0:]


def bsub(old, new, count):
    global body
    n = body.count(old)
    assert n == count, (old, n, count)
    body = body.replace(old, new)


bsub("  const int f = warp * FPW + lane * 16;\n", "  const int f = warp * FPW + lane * 16;\n  const float* pw = S.postw + f;\n", 1)
sq = "      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }\n"
assert body.count(sq) == 2
i0 = body.index(sq)
body = body[:i0] + sq.replace("s += a.x * a.x + a.y * a.y;", "const float ax = a.x * pw[2 * q], ay = a.y * pw[2 * q + 1]; s += ax * ax + ay * ay;") + body[i0 + len(sq):]
bsub(sq, sq.replace("s += a.x * a.x + a.y * a.y;", "const float ax = a.x * pw[8 + 2 * q], ay = a.y * pw[9 + 2 * q]; s += ax * ax + ay * ay;"), 1)
bsub("        o[2 * q] += cf * a.x;\n        o[2 * q + 1] += cf * a.y;\n",
     "        o[2 * q] += cf * (a.x * pw[2 * q]);\n        o[2 * q + 1] += cf * (a.y * pw[2 * q + 1]);\n", 1)
head = a + "#else\n__device__ void combine(" + body + rest
sub('"muse_moe_v149"', '"muse_moe_sf1"', 1)
open("moe_sf.py", "w").write(head + "\n" + tail)
print("wrote moe_sf.py")
