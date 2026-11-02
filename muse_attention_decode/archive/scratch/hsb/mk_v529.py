# v529 = v501 + PIPE (template bool, host bit 52) in attn8q (v16f) and attn8bq (v32f, BALQ): Q.K^T(t+2) and P.V(t) are two
# wgmma groups, the consumer waits for the Q.K^T group only (wait_group 1), the next tile's softmax overlaps the in-flight P.V;
# the softmax writes a second P buffer (pn), copied into pr after wait_group 0 (before the rescale and the V^T stores).
# Q stays in registers (RS form; the SS form lost 2% in v528).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py').read()
lines = src.split('\n')

def find(sub, start=0, end=None):
    for i in range(start, end if end is not None else len(lines)):
        if sub in lines[i]:
            return i
    raise SystemExit('anchor not found: ' + sub)

def patch_loop(k0, k1):
    isf = find("softmax_h(sh, R, cs8, a8, pr, alpha);", k0, k1)
    ind = lines[isf][:len(lines[isf]) - len(lines[isf].lstrip())]
    lines[isf] = (f"{ind}uint32_t pn[2][4];\n"
                  f"{ind}if constexpr (PIPE) softmax_h(sh, R, cs8, a8, pn, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);\n"
                  f"{ind}if constexpr (PIPE) {{   // P.V(it - 2) done: o, pr and this warpgroup's V^T buffer are free\n"
                  f"{ind}  wg_wait0();\n"
                  f"{ind}  fence_f(o); fence_u4(pr[0]); fence_u4(pr[1]);\n"
                  f"{ind}}}")
    ia = find("if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {", isf, k1)
    depth = 0
    for j in range(ia, ia + 20):
        depth += lines[j].count('{') - lines[j].count('}')
        if depth == 0:
            ie = j
            break
    lines[ie] = lines[ie] + (f"\n{ind}if constexpr (PIPE) {{\n"
                             f"{ind}  #pragma unroll\n"
                             f"{ind}  for (int i = 0; i < 4; i++) {{ pr[0][i] = pn[0][i]; pr[1][i] = pn[1][i]; }}\n"
                             f"{ind}}}")
    iw = find("wgmma_n72(o, pr[0], dvt);", ie, k1)
    assert lines[iw - 1].strip() == "wg_fence();", lines[iw - 1]
    assert lines[iw + 1].strip() == "wgmma_n72(o, pr[1], dvt + 2);"
    assert lines[iw + 2].strip() == "issue_qk(sl2);"
    assert lines[iw + 3].strip() == "wg_commit();"
    assert lines[iw + 4].strip() == "wg_wait0();"
    lines[iw - 1] = f"{ind}if constexpr (!PIPE) wg_fence();"
    lines[iw] = (f"{ind}if constexpr (PIPE) {{   // group A: S(it + 2); group B: P.V(it); wait for A only\n"
                 f"{ind}  issue_qk(sl2);\n"
                 f"{ind}  wg_commit();\n"
                 f"{ind}  wgmma_n72(o, pr[0], dvt);\n"
                 f"{ind}  wgmma_n72(o, pr[1], dvt + 2);\n"
                 f"{ind}  wg_commit();\n"
                 f"{ind}  asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\");\n"
                 f"{ind}}} else {{\n"
                 f"{ind}wgmma_n72(o, pr[0], dvt);")
    lines[iw + 4] = f"{ind}wg_wait0();\n{ind}}}"
    isl = find("sl = sl2;", iw, k1)
    ind2 = lines[isl + 1][:len(lines[isl + 1]) - len(lines[isl + 1].lstrip())]
    assert lines[isl + 1].strip() == "}", lines[isl + 1]
    lines[isl + 1] = f"{ind2}}}\n{ind2}if constexpr (PIPE) {{ wg_wait0(); fence_f(o); }}"

# attn8q
t_q = "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD>"
kq = find("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
kbq = find("__global__ void __maxnreg__(96) attn8bq_kernel(Params p, int chunk) {")
tq = find(t_q)
assert tq < kq and kq - tq < 3
lines[tq] = lines[tq].replace(t_q, "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD, bool PIPE = false>")
patch_loop(kq, kbq)
# attn8bq
kbq = find("__global__ void __maxnreg__(96) attn8bq_kernel(Params p, int chunk) {")
t_b = "template <int CREG, bool E2B = false, int QPDT = QPD>"
tb = find(t_b)
assert tb < kbq and kbq - tb < 3
lines[tb] = lines[tb].replace(t_b, "template <int CREG, bool E2B = false, int QPDT = QPD, bool PIPE = false>")
kend = find("__global__", kbq + 1)
patch_loop(kbq, kend)

src = '\n'.join(lines)
h_old = "((pt_prefetch >> 34) & 3) == 3 ? attn8q_kernel<104, 0, 0, 0, 4> : attn8q_kernel<104>)));"
assert src.count(h_old) == 1
src = src.replace(h_old, "((pt_prefetch >> 34) & 3) == 3 ? attn8q_kernel<104, 0, 0, 0, 4> : (((pt_prefetch >> 52) & 1) ? attn8q_kernel<104, 0, 0, 0, QPD, true> : attn8q_kernel<104>))));")
hb_old = ": ((pt_prefetch & 131072) ? attn8bq_kernel<112> : (qpd_ == 1 ? attn8bq_kernel<104, false, 6> : qpd_ == 2 ? attn8bq_kernel<104, false, 7> : attn8bq_kernel<104>));"
assert src.count(hb_old) == 1
src = src.replace(hb_old, ": ((pt_prefetch & 131072) ? attn8bq_kernel<112> : (qpd_ == 1 ? attn8bq_kernel<104, false, 6> : qpd_ == 2 ? attn8bq_kernel<104, false, 7> : (((pt_prefetch >> 52) & 1) ? attn8bq_kernel<104, false, QPD, true> : attn8bq_kernel<104>)));")
f_old = "Q_QPD = 5                # attn8q gather prefetch distance (tiles): 5, 6, 7 or 4 (bits 34-35)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "Q_PIPE = True            # attn8q / attn8bq: Q.K^T(t+2) and P.V(t) as separate wgmma groups, softmax overlaps P.V (bit 52)\nQ_PIPE_BATCHES = (16, 32)\n")
k_old = "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 52) if (Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n")
assert src.count('"muse_attn_v501"') == 1
src = src.replace('"muse_attn_v501"', '"muse_attn_v529"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v529.py', 'w').write(src)
print("sub_v529.py", len(src.encode()))
