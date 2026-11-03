# v549 = v546 with the P.V A-operand hazard fixed: (1) the softmax writes a second P buffer (pn), copied into pr only after
# wait_group 0 (v533's removal of pn raced: NaN outputs 1-3 / 60); (2) masked tiles wait for P.V(it-2) BEFORE the masking code
# (ptxas reused the A-operand registers as masking temporaries inside the in-flight window, even in v529).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v546.py').read()
kq = src.index("attn8q_kernel(Params p, int chunk) {"); kb = src.index("attn8bq_kernel(Params p, int chunk) {"); ke = src.index("__global__", kb + 10)
segs = [src[kq:kb], src[kb:ke]]
for n in range(2):
    seg = segs[n]
    call = "if constexpr (SPEC) slow_ = softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);"
    assert seg.count(call) == 1, ("call", n)
    seg = seg.replace(call, "uint32_t pn[2][4];   // the next P (pr still feeds the in-flight P.V(it - 2))\n"
                            "      if constexpr (SPEC) slow_ = softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pn, alpha); else softmax_h(sh, R, cs8, a8, pn, alpha);")
    # restore the copy pr = pn (v533 replaced it with "{ }")
    cpy_old = "      if constexpr (PIPE) {\n        #pragma unroll\n        { }\n      }" if n == 0 else "          if constexpr (PIPE) {\n            #pragma unroll\n            { }\n          }"
    if seg.count(cpy_old) != 1:
        # locate generically: the "{ }" placeholder inside an if constexpr (PIPE) block
        i = seg.index("{ }")
        j0 = seg.rfind("if constexpr (PIPE) {", 0, i)
        j1 = seg.index("}", i + 3)
        j1 = seg.index("}", j1 + 1) + 1
        old = seg[j0:j1]
    else:
        old = cpy_old.strip()
    assert seg.count(old) == 1, ("copy", n, old[:80])
    seg = seg.replace(old, "if constexpr (PIPE) {\n        #pragma unroll\n        for (int i = 0; i < 4; i++) { pr[0][i] = pn[0][i]; pr[1][i] = pn[1][i]; }\n      }")
    segs[n] = seg
src = src[:kq] + segs[0] + segs[1] + src[ke:]
# (2) masked tiles: wait for P.V before the masking code
kq = src.index("attn8q_kernel(Params p, int chunk) {"); kb = src.index("attn8bq_kernel(Params p, int chunk) {"); ke = src.index("__global__", kb + 10)
sq, sb = src[kq:kb], src[kb:ke]
mq = "      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask) {   // masked keys -> f16 -inf\n"
assert sq.count(mq) == 1
sq = sq.replace(mq, "      if (PIPE && (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask)) {   // masking temporaries only once P.V(it - 2) read pr\n"
                    "        wg_wait0(); fence_f(o); fence_u4(pr[0]); fence_u4(pr[1]);\n      }\n" + mq)
mb = "          if (pos0 + TILE > safe) {   // masked keys -> f16 -inf\n"
assert sb.count(mb) == 1, sb.count(mb)
sb = sb.replace(mb, "          if (PIPE && pos0 + TILE > safe) {   // masking temporaries only once P.V(it - 2) read pr\n"
                    "            wg_wait0(); fence_f(o); fence_u4(pr[0]); fence_u4(pr[1]);\n          }\n" + mb)
src = src[:kq] + sq + sb + src[ke:]
assert src.count('"muse_attn_v546"') == 1
src = src.replace('"muse_attn_v546"', '"muse_attn_v549"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v549.py', 'w').write(src)
print("sub_v549.py", len(src.encode()))
