# v268 = v241 + muse_attention_decode v315 (dev/build_attn_sib3.py merge) + the layer's own attention patches carried
# forward (they lived only in the layer since v154/v240): precise q_len-8 queries (PQ 1, also on the QRS path), ltrig
# (o-proj trigger point: attn_kernel entry / after the pre-wait gathers / after the PDL wait; attn8g bit 22), attn_kernel
# KV gathers before the PDL wait with the qkv rows after it (plain loads), attn8q / attn8g3 gatherers that do not wait for
# the qkv GEMV, host: ltrig decode, launch-completion edge (bit 25), checked launches; layer knobs restored (G3 off, ONEH
# off, SORT_L1 off) + _A_HSORT (their hidden sort for q_len-1 full attention, flag bits 23 | 26; default off)
# usage: python build_v268.py merged.py out.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:150])
    s = s.replace(old, new)


a0 = s.index('ATTN_SRC = r"""')
a1 = s.index('"""', a0 + 20)
cu = s[a0:a1]
pre, post = s[:a0], s[a1:]


def crep(old, new, cnt=1):
    global cu
    n = cu.count(old)
    assert n == cnt, (n, old[:150])
    cu = cu.replace(old, new)


# 1. precise q_len-8 queries
crep("#define PQ 0   //", "#define PQ 1   //")
# 2. ltrig field
crep("  int qf;\n", "  int qf;\n  int ltrig;           // layer: attn_kernel triggers its dependents at entry (0), after its pre-wait gathers (1), after its wait (2)\n")
# 3. qkv_stage_sync
crep("DEVI void cp_async8(uint32_t dst, const void* src) {", """// as qkv_stage, but never a cp.async (callers that must not add a cp.async group)
DEVI void qkv_stage_sync(uint32_t dst, const Params& p, size_t off) {
  if (p.qf) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
                 "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
  } else {
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + off));
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
}
DEVI void cp_async8(uint32_t dst, const void* src) {""")
# 4. attn_kernel: trigger at entry only for ltrig 0
crep("""attn_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch""",
     """attn_kernel(Params p, int chunk) {
  if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch""")
# 5. attn_kernel prologue: inputs only (the qkv rows move below the first gathers)
old_pro = """    if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    const size_t qrow = tok0 * p.qkv_stride;
    qkv_stage(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) qkv_stage(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
  }"""
crep(old_pro, """    // layer: inputs only here; the qkv GEMV's rows come after the PDL wait, below the first tiles' gathers
    if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
  }""")
# 6. ... and after the first tiles' gathers: (ltrig 1 trigger), the PDL wait, (ltrig 2 trigger), the qkv rows (plain loads)
crep("""  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
""", """  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
  // layer: the first tiles' gathers fly before the PDL wait (they need only the inputs)
  if (p.ltrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o-proj prefetch after the qkv GEMV
  {   // the group's query rows, new key / value rows and gates (plain loads: the gathers' groups stay the newest)
    const size_t qrow = tok0 * p.qkv_stride;
    qkv_stage_sync(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) qkv_stage_sync(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
  }
  csync();
""")
# 7. attn8q: only the consumers wait for the qkv GEMV
crep("""  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)""",
     """  cluster_arrive();
  // layer: only the consumers wait for the qkv GEMM; the gatherer reads the page table and cached keys / values below
  // the sequence length (inputs) and the block's new rows from shared memory after the consumers' staging
  if (tid < 512) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)""")
# 8. attn8q QRS with PQ: the high plane from registers, the low plane from shared memory
crep("""      if (QRS && !PQ) {
        wgmma_rs_n64h(sh, qf[0], dk, 0);
        wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
      } else {""", """      if (QRS) {   // high query plane from registers; PQ: low plane (+ 2 * 64 * 64 bytes = 512 descriptor units) from shared memory
        wgmma_rs_n64h(sh, qf[0], dk, 0);
        wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
        if (PQ) {
          wgmma_ss_n64h(sh, dq + 512, dk, 1);
          wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
        }
      } else {""")
# 9. attn8g: late trigger (bit 22 at q_len 8)
crep("""attn8g_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch""",
     """attn8g_kernel(Params p, int chunk) {
  if (!(p.ltrig & 4)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch""")
crep("""  if (wg > 0) {   // the prologue rows, by warpgroups 1..3 (the gatherer's cp.async groups hold only its own loads)
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
""", """  if (wg > 0) {   // the prologue rows, by warpgroups 1..3 (the gatherer's cp.async groups hold only its own loads)
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    if (p.ltrig & 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o-proj prefetch after the qkv GEMV
""")
# 10. attn8g3: only the consumers wait
crep("""  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 384) {   // the consumers load the prologue rows (the gatherer's copy groups hold only its own loads)
""", """  cluster_arrive();
  if (tid < 384) {   // the consumers load the prologue rows (the gatherer's copy groups hold only its own loads)
    // layer: only the consumers wait for the qkv GEMV; the gatherer reads the page table and the cached keys / values
    // below the sequence length (written before this call) and starts its gathers at once, as attn8g's gatherer
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
""")
# 11. host: ltrig decode, launch-completion edge, checked launches
crep("  p.pt_prefetch = pt_prefetch;\n", "  p.pt_prefetch = pt_prefetch;\n  p.ltrig = (pt_prefetch >> 20) & (L == 1 ? 3 : 7);   // layer: bit 22 is ONEH at q_len 1, attn8g's late trigger at q_len 8\n")
crep("  cfg.numAttrs = 2;\n", "  cfg.numAttrs = (pt_prefetch & 33554432) ? 1 : 2;   // layer: bit 25 = keep the launch-completion edge (no PDL attribute)\n")
import re
n0 = len(re.findall(r"\n(\s*)cudaLaunchKernelEx\(&cfg, ([^;]*?)\);", cu))
cu = re.sub(r"\n(\s*)cudaLaunchKernelEx\(&cfg, ([^;]*?)\);",
            lambda m: f"\n{m.group(1)}{{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, {m.group(2)}); TORCH_CHECK(e_ == cudaSuccess, \"attention launch: \", cudaGetErrorString(e_)); }}", cu)
print("checked launches:", n0)
s = pre + cu + post

# python: the layer's attention knobs
rep('''G3 = True              # one-head q_len 8 shapes on attn8g3 (three consumer warpgroups) for G3_BATCHES''',
    '''G3 = False   # one-head q_len 8 shapes on attn8g3 (three consumer warpgroups) for G3_BATCHES (sliding: ab34 off)''')
rep('''ONEH_B1 = True          # q_len 1 sliding windows, one request and head group: one KV head per CTA (two clusters of 16)''',
    '''ONEH_B1 = int(os.environ.get("MUSE_ONEH_B1", "0"))   # q_len 1 sliding windows, one request: one KV head per CTA (two clusters of 16); ab47: d1 s +0.7-1.1% in-layer -> off
_A_PQ = True   # attention: precise q_len-8 queries (fp8 hi + lo planes)''')
rep('''_BND4_SMALL = True\n''', '''_A_LTRIG = 2   # q_len 1 attention: trigger the o-proj at entry (0), after the pre-wait gathers (1), after the PDL wait (2)
_A_SLIDE1_KC = {}   # q_len 1 sliding windows: (K, C) override per batch
_A_LTRIG8 = 0   # q_len 8 sliding (attn8g): trigger the o-proj after the PDL wait instead of at entry
_A_SORT_L1 = False   # q_len 1 full attention: page-bucket sorted gathers (attention v213; flag bit 23): ab39 -0.7% in-layer
_A_HSORT = int(os.environ.get("MUSE_A_HSORT", "0"))   # v268: their hidden sort (sorter warps, flag bits 23 | 26) for q_len 1 full
_A_G3F = int(os.environ.get("MUSE_A_G3F", "1"))   # q_len 8 full attention, batch 1: attn8g3<FULL> (attention v226)
_BND4_SMALL = True\n''')
rep('''                         | (8388608 if (L == 1 and not window and _A_SORT_L1) else 0)''',
    '''                         | (8388608 if (L == 1 and not window and (_A_SORT_L1 or _A_HSORT)) else 0)
                         | (67108864 if (L == 1 and not window and _A_HSORT) else 0)''')
# attention module name as a global (the A/B probe's attention-swap mode compiles A's source under another name)
import re as _re
m_ = _re.search(r'        _attn = load_inline\("(muse_layer_\w+_attn)", cpp_sources=ATTN_CPP', s)
assert m_, "attn load_inline"
s = s.replace(m_.group(0), '        _attn = load_inline(_ATTN_NAME, cpp_sources=ATTN_CPP')
rep("def _attn_mod():\n", f'_ATTN_NAME = "{m_.group(1)}"\n\n\ndef _attn_mod():\n')
open(DST, "w").write(s)
print("wrote", DST, len(s))
