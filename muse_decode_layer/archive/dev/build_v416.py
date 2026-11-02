"""v416 PIPE: the attention session's v529 wgmma pipelining (Q.K^T(t+2) and P.V(t) as two wgmma groups, wait_group 1; the next
tile's softmax overlaps the in-flight P.V; P double-buffered) ported into our attn8q (template bool PIPE, host bit 52), used at
verify-full B in _A_PIPE_B (knob _A_PIPE). Same loop transformation as muse_attention_decode/scratch/hsb/mk_v529.py.
usage: python dev/build_v416.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
s = open(src_f).read()
a = s.index('\nATTN_SRC = r"""')
b = s.index('"""', a + 20)
head, body, tail = s[:a], s[a:b], s[b:]
lines = body.split('\n')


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
    ie = None
    for j in range(ia, ia + 20):
        depth += lines[j].count('{') - lines[j].count('}')
        if depth == 0:
            ie = j
            break
    assert ie is not None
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


kq = find("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
assert lines[kq - 1].strip() == "template <int CREG>"
lines[kq - 1] = "template <int CREG, bool PIPE = false>"
kend = find("__global__", kq + 1)
patch_loop(kq, kend)
body = '\n'.join(lines)
h_old = "auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;"
assert body.count(h_old) == 1
body = body.replace(h_old, "auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : (((pt_prefetch >> 52) & 1) ? attn8q_kernel<104, true> : attn8q_kernel<104>);")
s = head + body + tail
k_old = "                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])"
assert s.count(k_old) == 1, s.count(k_old)
s = s.replace(k_old, "                         | ((1 << 52) if (_A_PIPE and L == 8 and not window and B in _A_PIPE_B and _A_ATTN8Q and (B in _A_SPLITPROD_BATCHES or B > 32)) else 0)\n" + k_old)
kn = "_ERT = int(os.environ.get(\"MUSE_ERT\", \"0\"))"
assert s.count(kn) == 1
s = s.replace(kn, kn + "\n_A_PIPE = int(os.environ.get(\"MUSE_A_PIPE\", \"1\"))   # v416: attn8q PIPE (attention session's v529) at verify-full B in _A_PIPE_B\n_A_PIPE_B = (16, 32)")
open(dst_f, "w").write(s)
print(dst_f, len(s.encode()))
