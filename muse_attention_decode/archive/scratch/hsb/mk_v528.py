# v528 = v501 + attn8q PIPE (template bool, host bit 52): the consumer issues Q.K^T(t+2) and P.V(t) as two wgmma groups and waits
# only for the Q.K^T group, so the next tile's softmax overlaps the in-flight P.V; P double-buffered (pn -> pr after wait 0);
# Q.K^T in SS form under PIPE (Q from shared memory: frees the 8 Q-fragment registers for the second P buffer).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py').read()
lines = src.split('\n')

def find(sub, start=0, end=None):
    for i in range(start, end if end is not None else len(lines)):
        if sub in lines[i]:
            return i
    raise SystemExit('anchor not found: ' + sub)

# 1. template parameter
t_old = "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD>"
assert src.count(t_old) == 1
k0 = find("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
kt = find(t_old)
assert kt < k0 and k0 - kt < 3, (kt, k0)
lines[kt] = lines[kt].replace(t_old, "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false>")
k1 = find("__global__ void __maxnreg__(96) attn8bq_kernel(Params p, int chunk) {")

# 2. Q fragments only without PIPE
iq = find("    uint32_t qf[2][4];", k0, k1)
assert lines[iq + 1].strip() == "{"
lines[iq + 1] = "    if constexpr (!PIPE) {"

# 3. issue_qk: SS form under PIPE, no qf fences
ii = find("    auto issue_qk = [&](int sl) {", k0, k1)
assert "fence_u4(qf[0]); fence_u4(qf[1]);" in lines[ii + 3], lines[ii + 3]
lines[ii + 3] = lines[ii + 3].replace("fence_u4(qf[0]); fence_u4(qf[1]);", "if constexpr (!PIPE) { fence_u4(qf[0]); fence_u4(qf[1]); }")
assert "if (QRS && !PQ) {" in lines[ii + 5], lines[ii + 5]
lines[ii + 5] = lines[ii + 5].replace("if (QRS && !PQ) {", "if (QRS && !PQ && !PIPE) {")

# 4. the loop: softmax into pn, wait 0, rescale, pn -> pr, ...; QK group then PV group, wait 1
isf = find("      softmax_h(sh, R, cs8, a8, pr, alpha);", k0, k1)
lines[isf] = ("      uint32_t pn[2][4];\n"
              "      if constexpr (PIPE) softmax_h(sh, R, cs8, a8, pn, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);\n"
              "      if constexpr (PIPE) {   // P.V(it - 2) done: o, pr and this warpgroup's V^T buffer are free\n"
              "        wg_wait0();\n"
              "        fence_f(o); fence_u4(pr[0]); fence_u4(pr[1]);\n"
              "      }")
ia = find("      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {", isf, k1)
# end of the rescale block: the line '      }' after the for loop
ie = ia
depth = 0
for j in range(ia, ia + 20):
    depth += lines[j].count('{') - lines[j].count('}')
    if depth == 0:
        ie = j
        break
lines[ie] = lines[ie] + ("\n      if constexpr (PIPE) {\n"
                         "        #pragma unroll\n"
                         "        for (int i = 0; i < 4; i++) { pr[0][i] = pn[0][i]; pr[1][i] = pn[1][i]; }\n"
                         "      }")
iw = find("      wgmma_n72(o, pr[0], dvt);", ie, k1)
assert lines[iw - 1].strip() == "wg_fence();", lines[iw - 1]
assert lines[iw + 1].strip() == "wgmma_n72(o, pr[1], dvt + 2);"
assert lines[iw + 2].strip() == "issue_qk(sl2);"
assert lines[iw + 3].strip() == "wg_commit();"
assert lines[iw + 4].strip() == "wg_wait0();"
lines[iw - 1] = "      if constexpr (!PIPE) wg_fence();"
lines[iw] = ("      if constexpr (PIPE) {   // group A: S(it + 2); group B: P.V(it); wait for A only\n"
             "        issue_qk(sl2);\n"
             "        wg_commit();\n"
             "        wgmma_n72(o, pr[0], dvt);\n"
             "        wgmma_n72(o, pr[1], dvt + 2);\n"
             "        wg_commit();\n"
             "        asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\");\n"
             "      } else {\n"
             "      wgmma_n72(o, pr[0], dvt);")
lines[iw + 4] = "      wg_wait0();\n      }"
isl = find("      sl = sl2;", iw, k1)
# after the loop's closing brace: drain the last P.V
assert lines[isl + 1].strip() == "}", lines[isl + 1]
lines[isl + 1] = "    }\n    if constexpr (PIPE) { wg_wait0(); fence_f(o); }"

src = '\n'.join(lines)
# 5. host: instance selection (bit 52), default branch only
h_old = "((pt_prefetch >> 34) & 3) == 3 ? attn8q_kernel<104, 0, 0, 0, 4> : attn8q_kernel<104>)));"
assert src.count(h_old) == 1
src = src.replace(h_old, "((pt_prefetch >> 34) & 3) == 3 ? attn8q_kernel<104, 0, 0, 0, 4> : (((pt_prefetch >> 52) & 1) ? attn8q_kernel<104, 0, 0, 0, QPD, true> : attn8q_kernel<104>))));")
# 6. python flag
f_old = "Q_QPD = 5                # attn8q gather prefetch distance (tiles): 5, 6, 7 or 4 (bits 34-35)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "Q_PIPE = True            # attn8q: Q.K^T(t+2) and P.V(t) as separate wgmma groups, softmax overlaps P.V (bit 52)\nQ_PIPE_BATCHES = (16,)\n")
k_old = "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 52) if (Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n")
assert src.count('"muse_attn_v501"') == 1
src = src.replace('"muse_attn_v501"', '"muse_attn_v528"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v528.py', 'w').write(src)
print("sub_v528.py", len(src.encode()))
