# v534 = v533 + PIPE V-load hoist: the next own tile's V ldmatrix is issued right after the Q.K^T / P.V wgmma groups and before
# wait_group 1 (its latency overlaps the Q.K^T), carried into the next iteration in tvn (attn8q and attn8bq).
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v533.py').read()
LD = ("for (int ui = 0; ui < 2; ui++)\n"
      "{I}  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0,%1,%2,%3}}, [%4];\\n\"\n"
      "{I}               : \"=r\"(tvn[ui][0]), \"=r\"(tvn[ui][1]), \"=r\"(tvn[ui][2]), \"=r\"(tvn[ui][3]) : \"r\"({BASE} + ldo0 + 2048 * ui));")
def ld(ind, base):
    return LD.replace("{I}", ind).replace("{BASE}", base).replace("{{", "{").replace("}}", "}")

def patch(src, k_start, k_end, entry_anchor, loop_ind):
    seg = src[k_start:k_end]
    # 1. tvn before the loop (right after the entry anchor line)
    assert seg.count(entry_anchor) == 1, entry_anchor
    i0 = loop_ind[:-2]
    pre = (entry_anchor + "\n" + f"{i0}uint32_t tvn[2][4];\n"
           f"{i0}if constexpr (PIPE) {{   // V of the first own tile; later V loads overlap the previous Q.K^T\n"
           f"{i0}  const uint32_t sVn = ring_u + sl * QSLOT + 2 * KT_BYTES;\n"
           f"{i0}  #pragma unroll\n"
           f"{i0}  " + ld(i0 + "  ", "sVn") + "\n"
           f"{i0}}}")
    seg = seg.replace(entry_anchor, pre)
    # 2. loop top: tv from tvn under PIPE
    old_top = (f"{loop_ind}uint32_t tv[2][4];\n{loop_ind}{{\n")
    assert seg.count(old_top) == 1, "top"
    new_top = (f"{loop_ind}uint32_t tv[2][4];\n"
               f"{loop_ind}if constexpr (PIPE) {{\n"
               f"{loop_ind}  #pragma unroll\n"
               f"{loop_ind}  for (int ui = 0; ui < 2; ui++)\n"
               f"{loop_ind}    #pragma unroll\n"
               f"{loop_ind}    for (int i = 0; i < 4; i++) tv[ui][i] = tvn[ui][i];\n"
               f"{loop_ind}}} else {{\n")
    seg = seg.replace(old_top, new_top)
    # 3. before wait_group 1: tvn of tile it + 2 (slot sl2)
    w1 = f"{loop_ind}  asm volatile(\"wgmma.wait_group.sync.aligned 1;\\n\" ::: \"memory\");\n"
    assert seg.count(w1) == 1, "w1"
    seg = seg.replace(w1, (f"{loop_ind}  {{\n"
                           f"{loop_ind}    const uint32_t sVn = ring_u + sl2 * QSLOT + 2 * KT_BYTES;\n"
                           f"{loop_ind}    #pragma unroll\n"
                           f"{loop_ind}    " + ld(loop_ind + "    ", "sVn") + "\n"
                           f"{loop_ind}  }}\n") + w1)
    return src[:k_start] + seg + src[k_end:]

kq = src.index("attn8q_kernel(Params p, int chunk) {")
kb = src.index("attn8bq_kernel(Params p, int chunk) {")
src = patch(src, kq, kb, "    int sl = par;   // ring slot of tile it (it % QS), kept incrementally", "      ")
kb = src.index("attn8bq_kernel(Params p, int chunk) {")
ke = src.index("__global__", kb + 10)
src = patch(src, kb, ke, "        if (itf < ge) mbar_wait_cta(full0 + 8 * sl, (itf / QS) & 1);", "          ")
assert src.count('"muse_attn_v533"') == 1
src = src.replace('"muse_attn_v533"', '"muse_attn_v534"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v534.py', 'w').write(src)
print("sub_v534.py", len(src.encode()))
