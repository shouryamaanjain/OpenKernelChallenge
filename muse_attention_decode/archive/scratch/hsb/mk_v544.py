# v530 = v529 + PIPE in attn8g3 (template bool PIPE, host bit 53): v1f (HEADF instance) and the batched sliding g3fx instances
# (v32s): Q.K^T(it+3) and P.V(it) as two wgmma groups, wait_group 1, the next softmax overlaps the in-flight P.V.
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v543.py').read()
lines = src.split('\n')

def find(sub, start=0, end=None):
    for i in range(start, end if end is not None else len(lines)):
        if sub in lines[i]:
            return i
    raise SystemExit('anchor not found: ' + sub)

t_old = "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false>"
tg = find(t_old)
kg = find("__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {")
assert tg < kg and kg - tg < 3
lines[tg] = lines[tg].replace(t_old, t_old[:-1] + ", bool PIPE = false>")
kend = find("__global__", kg + 1)

isf = find("softmax_h(sh, R, cs8, a8, pr, alpha);", kg, kend)
ind = lines[isf][:len(lines[isf]) - len(lines[isf].lstrip())]
lines[isf] = (f"{ind}uint32_t pn[2][4];\n"
              f"{ind}if constexpr (PIPE) softmax_h(sh, R, cs8, a8, pn, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);\n"
              f"{ind}if constexpr (PIPE) {{   // P.V(it - 3) done: o, pr and this warpgroup's V^T buffer are free\n"
              f"{ind}  wg_wait0();\n"
              f"{ind}  fence_f(o); fence_u4(pr[0]); fence_u4(pr[1]);\n"
              f"{ind}}}")
ia = find("if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {", isf, kend)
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
iw = find("wgmma_n72(o, pr[0], dvt);", ie, kend)
assert lines[iw - 1].strip() == "wg_fence();", lines[iw - 1]
assert lines[iw + 1].strip() == "wgmma_n72(o, pr[1], dvt + 2);"
assert lines[iw + 2].strip() == "issue_qk(it + 3, F1);", lines[iw + 2]
assert lines[iw + 3].strip() == "wg_commit();"
assert lines[iw + 4].strip() == "wg_wait0();"
assert lines[iw + 5].strip() == "fence_f(o);"
assert lines[iw + 6].strip() == "fence_u16(sh);"
assert lines[iw + 7].strip() == "fence_u4(pr[0]); fence_u4(pr[1]);"
assert lines[iw + 8].strip() == "}", lines[iw + 8]
lines[iw - 1] = f"{ind}if constexpr (!PIPE) wg_fence();"
lines[iw] = (f"{ind}if constexpr (PIPE) {{   // group A: S(it + 3); group B: P.V(it); wait for A only\n"
             f"{ind}  issue_qk(it + 3, F1);\n"
             f"{ind}  wg_commit();\n"
             f"{ind}  wgmma_n72(o, pr[0], dvt);\n"
             f"{ind}  wgmma_n72(o, pr[1], dvt + 2);\n"
             f"{ind}  wg_commit();\n"
             f"{ind}  asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\");\n"
             f"{ind}}} else {{\n"
             f"{ind}wgmma_n72(o, pr[0], dvt);")
lines[iw + 4] = f"{ind}wg_wait0();\n{ind}}}"
ind2 = lines[iw + 8][:len(lines[iw + 8]) - len(lines[iw + 8].lstrip())]
lines[iw + 8] = f"{ind2}}}\n{ind2}if constexpr (PIPE) {{ wg_wait0(); fence_f(o); }}"
src = '\n'.join(lines)

# host: v1f default instance and the g3fx default instances (C = 2 / 3)
h1 = "(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : attn8g3_kernel<true, false, true>)"
assert src.count(h1) == 1
src = src.replace(h1, "(f1 ? (((pt_prefetch >> 53) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true, true> : attn8g3_kernel<true, false, true, 0, false, false, false, false, true>) : (((pt_prefetch >> 53) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true> : attn8g3_kernel<true, false, true>))")
for c in (3, 2):
    h = f"(f1 ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>)"
    assert src.count(h) == 1, c
    src = src.replace(h, f"(f1 ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, true> : (((pt_prefetch >> 53) & 1) ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>))")
f_old = "Q_PIPE_BATCHES = (16, 32)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "G3_PIPE = False          # attn8g3: the same Q.K^T / P.V wgmma-group split (bit 53): v1f (HEADF) and the batched sliding instances\nG3_PIPE_V1F = True\nG3_PIPE_BATCHES = ()\n")
k_old = "                  | ((1 << 52) if (Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 53) if (G3_PIPE and G3 and length == 8 and ((headf and batch == 1 and G3_PIPE_V1F) or (cfg[\"window\"] and batch in G3_PIPE_BATCHES))) else 0)\n")
assert src.count('"muse_attn_v543"') == 1
src = src.replace('"muse_attn_v543"', '"muse_attn_v544"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v544.py', 'w').write(src)
print("sub_v544.py", len(src.encode()))
