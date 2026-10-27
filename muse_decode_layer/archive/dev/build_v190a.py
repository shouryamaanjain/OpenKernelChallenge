"""(v190a: build_v167.py adapted to attention v213, whose L = 1 kernel sorts the page-table entries between the
last cp_wait and the first gathers: only the gather line is replaced.)
v167 = v166 with muse_attention_decode v178pq (LLX2: hardware e4m3 P rounding with FA3's floor, f16 Q.K^T in
attn8g / attn8q, the q_len-1 merge rewrite, red-based cross-cluster merges, SLIDE8_C {1: 12}) merged through
build_attn_sib2.py, the attention knobs the merge drops restored, and v154's LAYER_PDL patches re-applied (below).
(v154 notes:) v154 = v153 + LAYER_PDL for the q_len 1 attention kernel (attn_kernel): its independent loads (sequence length,
cache row, RoPE frequencies, page-table entries, the first STAGES - 1 tiles' KV gathers) go out BEFORE
griddepcontrol.wait; only the query / key / value rows and gates (the qkv GEMV's output) wait, and they are plain
loads (no cp.async group: the gathers' groups stay the newest for the main loop's cp_wait<STAGES - 2>).
Optional late trigger (flag bit 1 << 20, _A_LTRIG): launch_dependents after the pre-wait gathers instead of at entry,
so the o-proj's weight prefetch queues behind them. attn8g (q_len 8 sliding) already lets its gatherer warpgroup
start before the wait (build_attn_sib2).
python build_v154.py [base] [out] [tag]"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v166.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v167.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v167"
SIB = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_attention_decode/sub_v178pq.py"
subprocess.run([sys.executable, D + "dev/build_attn_sib2.py", SIB, SRC, OUT, TAG], check=True)
s = open(OUT).read()
# attention v226+: gate rows go through orow() (the ONEH split); accept both forms
_GR = "orow(rank + C * (k >> 3))" if "grow + orow(rank + C * (k >> 3)) * 64" in s else "(rank + C * (k >> 3))"
# the attention knobs live in the block build_attn_sib2 replaces: restore them
assert "\n_A_PQ = True" not in s
s = s.replace("\n_BND4_SMALL = True\n", "\n_A_PQ = True   # attention: precise q_len-8 queries (fp8 hi + lo planes)\n_BND4_SMALL = True\n", 1)


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# Params: late trigger flag
rep("  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory\n  int qf;\n",
    "  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory\n  int qf;\n"
    "  int ltrig;           // layer: attn_kernel triggers its dependents at entry (0), after its pre-wait gathers (1), after its wait (2)\n")
# a synchronous variant of qkv_stage (plain 16-byte load + shared store)
rep("DEVI void qkv_stage(uint32_t dst, const Params& p, size_t off) {",
    """// as qkv_stage, but never a cp.async (callers that must not add a cp.async group)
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
DEVI void qkv_stage(uint32_t dst, const Params& p, size_t off) {""")

# attn_kernel: entry trigger only without ltrig
k0 = s.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {\n")
k1 = s.index("__global__", k0 + 10)
body = s[k0:k1]


def rb(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:160])
    body = body.replace(old, new)


rb('  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch\n',
   '  if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch\n')
# prologue: no wait, no qkv rows here (they move after the pre-wait gathers)
rb("""    if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (p.rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    const size_t qrow = tok0 * p.qkv_stride;
    qkv_stage(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) qkv_stage(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage(smem_u32(gs + k * 16), p, grow + """ + _GR + """ * 64 + (k & 7) * 8);
  }
  cp_commit();
""", """    // layer: inputs only here (they join the page-table entries' cp.async group); the qkv GEMV's rows come after the
    // PDL wait, below the first tiles' gathers
    if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (p.rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
  }
""")
rb("""  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (p.rope) {""", """  const bool has_new = p1 > s;
  cp_wait<0>();   // layer: cache row, RoPE frequencies and page-table entries (one group)
  __syncthreads();
  if (p.rope) {""")
# the old second wait (page-table entries) + gathers: gathers, then the PDL wait and the qkv rows
i = body.index("  // the first tiles' gathers fly while the query/key/value rows are prepared\n")   # v213: cp_wait / sort block stay above
j = body.index("\n", body.index("for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }", i)) + 1
body = body[:i] + """  // layer: the first tiles' gathers fly before the PDL wait (they need only the inputs)
  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }
  if (p.ltrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o-proj prefetch after the qkv GEMV
  {   // the group's query rows, new key / value rows and gates (plain loads: the gathers' groups stay the newest)
    const size_t qrow = tok0 * p.qkv_stride;
    qkv_stage_sync(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) qkv_stage_sync(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage_sync(smem_u32(gs + k * 16), p, grow + """ + _GR + """ * 64 + (k & 7) * 8);
  }
  __syncthreads();
""" + body[j:]
s = s[:k0] + body + s[k1:]

# attn8g (q_len 8 sliding): optional trigger after the PDL wait (flag bit 22 -> ltrig & 4) instead of at entry
k0 = s.index("__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(Params p, int chunk) {\n")
k1 = s.find("__global__", k0 + 10)
k1 = len(s) if k1 < 0 else k1
body = s[k0:k1]
rb('  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch\n',
   '  if (!(p.ltrig & 4)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch\n')
rb("""    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    const int u = tid - 128;   // 0..383""", """    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    if (p.ltrig & 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o-proj prefetch after the qkv GEMV
    const int u = tid - 128;   // 0..383""")
s = s[:k0] + body + s[k1:]
# host: the flag (bit 20 of the flags word), read before the L == 1 launch masks it
rep("""  p.qf = qkv.scalar_type() == at::kFloat ? 1 : 0;""",
    """  p.qf = qkv.scalar_type() == at::kFloat ? 1 : 0;
  p.ltrig = (pt_prefetch >> 20) & 7;""")
# python knob
rep("\n_A_PQ = True   # attention: precise q_len-8 queries (fp8 hi + lo planes)\n",
    "\n_A_PQ = True   # attention: precise q_len-8 queries (fp8 hi + lo planes)\n"
    "_A_LTRIG = 1   # q_len 1 attention: trigger the o-proj at entry (0), after the pre-wait gathers (1), after the PDL wait (2)\n")
if "_A_LTRIG << 20" not in s: rep("""                         | (2048 if (headf and _A_DEEP_HEADF) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""",
    """                         | (2048 if (headf and _A_DEEP_HEADF) else 0)
                         | ((_A_LTRIG << 20) if L == 1 else 0)
                         | ((1 << 22) if (L == 8 and window and _A_LTRIG8) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""")
# per-batch (K, C) override for q_len 1 sliding windows (the d1 cluster must fit next to the qkv GEMV's CTAs)
if "B in _A_SLIDE1_KC" not in s: rep("    elif L == 1 and window and _A_SLIDE1_SINGLE:\n",
    "    elif L == 1 and window and B in _A_SLIDE1_KC:\n        Ka, Ca = _A_SLIDE1_KC[B]\n    elif L == 1 and window and _A_SLIDE1_SINGLE:\n")
rep("_A_LTRIG = 1   # q_len 1 attention: trigger the o-proj at entry (0), after the pre-wait gathers (1), after the PDL wait (2)\n",
    "_A_LTRIG = 1   # q_len 1 attention: trigger the o-proj at entry (0), after the pre-wait gathers (1), after the PDL wait (2)\n"
    "_A_SLIDE1_KC = {}   # q_len 1 sliding windows: (K, C) override per batch\n"
    "_A_LTRIG8 = 0   # q_len 8 sliding (attn8g): trigger the o-proj after the PDL wait instead of at entry\n")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
