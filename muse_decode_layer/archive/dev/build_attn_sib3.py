"""Layer attention from the muse_attention_decode session's latest kernels: their CUDA source with the layer's
adaptations applied as patches (re-runnable on each new sibling version):
  - qkv may be the fp32 split-K accumulator of the qkv GEMV (p.qf): staged into shared memory with rounding to bf16
    (qkv_stage) instead of cp.async of bf16 rows
  - PDL: every kernel triggers its dependents (the o-proj GEMV) at entry and waits on the qkv GEMV just before its
    first qkv read; the host launches with programmatic stream serialization
  - host entry renamed attn_run
and their Python split choices / launch flags in the layer's kernel_fn.
usage: python build_attn_sib2.py <sibling sub_vN.py> <layer src.py (already integrated)> <out.py> <tag> [overrides]"""
import re, sys

SIB, SRC, OUT, TAG = sys.argv[1:5]
LAYER_OVERRIDES = eval(sys.argv[5]) if len(sys.argv) > 5 else [("SLIDE1_SINGLE", "False"), ("SHALLOW_L1", "False")]


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


sib = open(SIB).read()
cu = re.search(r'\nCUDA_SRC = r"""(.*?)"""\n', sib, re.S).group(1)

# ---- Params + qkv_stage
cu = rep(cu, "struct Params {\n  const __nv_bfloat16* qkv;\n",
         "struct Params {\n  const __nv_bfloat16* qkv;\n"
         "  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory\n  int qf;\n")
cu = rep(cu, """DEVI void cp_async8(uint32_t dst, const void* src) {""",
         """// 8 qkv values at element offset off -> 16 bytes of bf16 in shared memory (async copy, or fp32 load + round)
DEVI void qkv_stage(uint32_t dst, const Params& p, size_t off) {
  if (p.qf) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
                 "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(dst), "l"(p.qkv + off) : "memory");
  }
}
DEVI void cp_async8(uint32_t dst, const void* src) {""")

# ---- q_len 1 compact prologue (attn_kernel): qkv rows by element offsets; wait on the qkv GEMV first
# (attention v226+: gate rows go through orow() -- the ONEH split; accept both forms)
_GR = "orow(rank + C * (k >> 3))" if "grow + orow(rank + C * (k >> 3)) * 64" in cu else "(rank + C * (k >> 3))"
_RP = "rope" if "{ if (rope) cp_async16f(smem_u32(sinv" in cu else "p.rope"   # attention v31x: rope is a template flag
cu = rep(cu, """    static_assert(L == 1 && NTHR == 128, "q_len 1 prologue");
    const __nv_bfloat16* qrow = p.qkv + tok0 * p.qkv_stride;
    cp_async16f(smem_u32(qstg + tid * 16), qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) cp_async16f(smem_u32(kvstg + tid * 16), qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    else if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (""" + _RP + """) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    const __nv_bfloat16* grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      cp_async16f(smem_u32(gs + k * 16), grow + """ + _GR + """ * 64 + (k & 7) * 8);""",
         """    static_assert(L == 1 && NTHR == 128, "q_len 1 prologue");
    if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (""" + _RP + """) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    const size_t qrow = tok0 * p.qkv_stride;
    qkv_stage(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) qkv_stage(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage(smem_u32(gs + k * 16), p, grow + """ + _GR + """ * 64 + (k & 7) * 8);""")


# ---- every other qkv read: cp_async16[f](smem_u32(A), p.qkv + B[, 16]) -> qkv_stage(smem_u32(A), p, (size_t)(B))
def balanced(s, i):
    """index just past the parenthesized group opening at s[i] == '('"""
    d = 0
    for j in range(i, len(s)):
        d += s[j] == "("
        d -= s[j] == ")"
        if d == 0:
            return j + 1
    raise ValueError


out, i, n = [], 0, 0
pat = re.compile(r"cp_async16f?\(smem_u32\(")
while True:
    m = pat.search(cu, i)
    if not m:
        break
    call_end = balanced(cu, m.start() + cu[m.start():].index("("))
    call = cu[m.start():call_end]
    if "p.qkv +" not in call:
        out.append(cu[i:call_end]); i = call_end
        continue
    a_end = balanced(cu, m.end() - 1)
    A = cu[m.end() - 1 + 1:a_end - 1]
    rest = cu[a_end:call_end - 1]   # ", p.qkv + B[, 16]"
    mm = re.fullmatch(r",\s*p\.qkv \+ (.*?)(,\s*16)?", rest, re.S)
    assert mm, rest
    out.append(cu[i:m.start()] + f"qkv_stage(smem_u32({A}), p, (size_t)({mm.group(1)}))")
    i = call_end
    n += 1
out.append(cu[i:])
cu = "".join(out)
assert "p.qkv +" not in cu.replace("(p.qkv + off)", ""), [cu[m.start() - 80:m.start() + 40] for m in re.finditer(r"p\.qkv \+", cu)]
print("qkv sites patched:", n)

# ---- PDL: trigger at entry, wait after the cluster barrier arrive that precedes the qkv staging
kernels = [m for m in re.finditer(r"__global__ void [^\n]*?(attn\w*_kernel)\(Params p, int chunk\) \{\n", cu)]
names = [m.group(1) for m in kernels]
print("kernels:", names)
for name in names:
    m = re.search(r"__global__ void [^\n]*?" + name + r"\(Params p, int chunk\) \{\n", cu)
    cu = cu[:m.end()] + '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch\n' + cu[m.end():]
    if name == "attn_kernel":
        continue   # waits inside its q_len 1 prologue (above)
    st = m.end()
    if name == "attn8g_kernel":
        # only warpgroups 1..3 stage qkv rows; the gatherer (warpgroup 0) starts on the cache right away
        old = "  if (wg > 0) {   // the prologue rows, by warpgroups 1..3"
        j = cu.index("\n", cu.index(old, st))
        cu = cu[:j] + '\n    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel' + cu[j:]
        continue
    j = cu.index("  cluster_arrive();\n", st)
    k = cu.index("qkv_stage(", st)
    assert j < k, name
    nxt = cu.find("__global__", st)
    assert nxt == -1 or k < nxt, name
    cu = cu[:j] + '  cluster_arrive();\n  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel\n' + cu[j + len("  cluster_arrive();\n"):]

# ---- host: attn_run, fp32 qkv, PDL launch attribute
cu = rep(cu, """void run(torch::Tensor qkv,""", """void attn_run(torch::Tensor qkv,""")
cu = rep(cu, """  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());""",
         """  p.qf = qkv.scalar_type() == at::kFloat ? 1 : 0;
  p.qkv = p.qf ? nullptr : reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkvf = p.qf ? qkv.data_ptr<float>() : nullptr;""")
cu = rep(cu, """  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;""", """  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;""")

# ---- the layer
src = open(SRC).read()
m = re.search(r'\nATTN_SRC = r"""(.*?)"""\n', src, re.S)
src = src[:m.start(1)] + cu + src[m.end(1):]
src = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda mm: f'"muse_layer_{TAG}{mm.group(1) or ""}"', src)

# Python split choices (theirs): replace the layer's existing block
blk0 = sib.index("MAX_CLUSTERS = {")
blk1 = sib.index("def kernel_fn(data")
block = sib[blk0:blk1]
for name in ("MAX_CLUSTERS_H", "MAX_CLUSTERS_L1", "MAX_CLUSTERS", "OCC8H", "HEADF_SPLITS", "DECODE1_FULL_SPLIT", "DEEP_HEADF",
             "SLIDE8_C", "SPLITPROD_BATCHES", "L1_RING2", "SHALLOW_L1", "GATHER2_MIN_BATCH", "SLIDE1_SINGLE", "SPLIT",
             "ATTN8Q", "Q_CREG", "HEADF_K", "HEADF_C", "D1F_K", "D1F_C"):
    block = re.sub(r"(?<![\w])" + name + r"(?![\w])", "_A_" + name, block)
for name in ("_split", "_split1_sliding", "_split8h"):
    block = re.sub(r"(?<![\w])" + name + r"\(", "_sib" + name + "(", block)
block = "_A_SPLIT = None\n" + block
b0 = src.index("# muse_attention_decode split choices and launch flags\n")
b1 = src.index("\n_BND4_SMALL = True\n")
src = src[:b0] + "# muse_attention_decode split choices and launch flags\n" + block + src[b1:]
# layer-tuned settings (H200 A/Bs in the layer: their single-cluster sliding / shallow L1 ring lost there)
for name, val in LAYER_OVERRIDES:
    src = re.sub(r"^_A_" + name + r" = [^\n]*", "_A_" + name + " = " + val + "   # layer override", src, count=1, flags=re.M)
# attn_run flags: attn8q for q_len 8 long full attention (idempotent: the base may already carry these patches)
def rep_once(s, old, new):
    return s if new in s else rep(s, old, new)


if "if _A_ATTN8Q else 32768) if (L == 8 and not window and" not in src:
    src = rep(src, """                         | (32768 if (L == 8 and not window and B in _A_SPLITPROD_BATCHES) else 0)""",
              """                         | (((65536 | (131072 if _A_Q_CREG == 112 else 0)) if _A_ATTN8Q else 32768) if (L == 8 and not window and B in _A_SPLITPROD_BATCHES) else 0)""")
src = rep_once(src, """    if L == 8 and window and B in _A_SLIDE8_C:""", """    if L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:""")
src = rep_once(src, """    elif L == 1 and not window and B == 1:
        Ka, Ca = _A_DECODE1_FULL_SPLIT""", """    elif L == 1 and not window and B == 1 and _A_SPLIT is None:
        Ka, Ca = _A_DECODE1_FULL_SPLIT""")
open(OUT, "w").write(src)
print("wrote", OUT)
