# v539 = v538 + SPEC fast path skips the rescale vote (softmax_h_spec returns whether it ran the full softmax_h).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v538.py').read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old); assert n == cnt, (n, old[:90]); src = src.replace(old, new)
rep("DEVI void softmax_h_spec(const uint32_t (&sh)[16], float (&R)[2], float cs8, float ics8, uint32_t a8, uint32_t (&pp)[2][4], float (&alpha)[2]) {",
    "DEVI bool softmax_h_spec(const uint32_t (&sh)[16], float (&R)[2], float cs8, float ics8, uint32_t a8, uint32_t (&pp)[2][4], float (&alpha)[2]) {")
rep("  if (__any_sync(0xffffffffu, gt != 0u)) { softmax_h(sh, R, cs8, a8, pp, alpha); return; }",
    "  if (__any_sync(0xffffffffu, gt != 0u)) { softmax_h(sh, R, cs8, a8, pp, alpha); return true; }")
rep("    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);\n  }\n}\n// MN-major, 128B swizzle",
    "    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);\n  }\n  return false;\n}\n// MN-major, 128B swizzle")
call = "if constexpr (SPEC) softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);"
pos = 0
for k in range(2):
    i = src.index(call, pos)
    line_start = src.rfind("\n", 0, i) + 1
    ind = src[line_start:i]
    newcall = f"bool slow_ = true;\n{ind}if constexpr (SPEC) slow_ = softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);"
    src = src[:i] + newcall + src[i + len(call):]
    vote = "if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {"
    j = src.index(vote, i)
    assert j - i < 600, j - i
    src = src[:j] + "if (slow_ && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {" + src[j + len(vote):]
    pos = j + 10
rep('"muse_attn_v538"', '"muse_attn_v539"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v539.py', 'w').write(src)
print("sub_v539.py", len(src.encode()))
