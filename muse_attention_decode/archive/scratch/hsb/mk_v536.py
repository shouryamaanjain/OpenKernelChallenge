# v536 = v535 + SPEC in attn8g3 (template bool after F1, host bit 53): v1f (HEADF) and the g3fx sliding instances (v32s).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v535.py').read()
t_old = "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false>"
assert src.count(t_old) == 1
src = src.replace(t_old, t_old[:-1] + ", bool SPEC = false>")
kg = src.index("attn8g3_kernel(Params p, int chunk) {")
ke = src.index("__global__", kg + 10)
seg = src[kg:ke]
old = "      softmax_h(sh, R, cs8, a8, pr, alpha);\n"
assert seg.count(old) == 1, seg.count(old)
seg = seg.replace(old, "      if constexpr (SPEC) softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);\n")
src = src[:kg] + seg + src[ke:]
h1 = "(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : attn8g3_kernel<true, false, true>)"
assert src.count(h1) == 1
src = src.replace(h1, "(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : (((pt_prefetch >> 53) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true> : attn8g3_kernel<true, false, true>))")
for c in (3, 2):
    h = f"(f1 ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>)"
    assert src.count(h) == 1, c
    src = src.replace(h, f"(f1 ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, true> : (((pt_prefetch >> 53) & 1) ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>))")
f_old = "Q_SPEC = True            # ... with the speculative softmax (P' at the current reference, one overflow vote; bit 51)\n"
assert src.count(f_old) == 1
src = src.replace(f_old, f_old + "G3_SPEC = True           # attn8g3 (v1f HEADF, batched sliding g3fx): the speculative softmax (bit 53)\nG3_SPEC_V1F = True\nG3_SPEC_BATCHES = (32,)\n")
k_old = "                  | ((1 << 51) if (Q_SPEC and Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n"
assert src.count(k_old) == 1
src = src.replace(k_old, k_old + "                  | ((1 << 53) if (G3_SPEC and G3 and length == 8 and ((headf and batch == 1 and G3_SPEC_V1F) or (cfg[\"window\"] and batch in G3_SPEC_BATCHES))) else 0)\n")
assert src.count('"muse_attn_v535"') == 1
src = src.replace('"muse_attn_v535"', '"muse_attn_v536"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v536.py', 'w').write(src)
print("sub_v536.py", len(src.encode()))
