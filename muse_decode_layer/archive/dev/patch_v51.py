"""sub_v51 = sub_v50 + (1) the full unpooler (8 < T <= 32) through the 12-bit compressed wgemmc (67 -> ~50 MB) and
(2) for T <= 32 the attention kernels stage q / k / v / gate straight from the fp32 qkv accumulator (round to bf16 on
the way into shared memory): the cvt_bf16 kernel and its launch gap leave the critical path."""
import re
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v50.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v51.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# ---- attention: fp32 qkv staging
rep("""struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;""", """struct Params {
  const __nv_bfloat16* qkv;
  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory
  int qf;
  const int* seq_lens;""")
rep("""DEVI void cp_async16f(uint32_t dst, const void* src) {""", """// 8 qkv values at element offset off -> 16 bytes of bf16 in shared memory (async copy, or fp32 load + round)
DEVI void qkv_stage(uint32_t dst, const Params& p, size_t off) {
  if (p.qf) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
                 "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\\n" :: "r"(dst), "l"(p.qkv + off) : "memory");
  }
}
DEVI void cp_async16f(uint32_t dst, const void* src) {""")
pat = re.compile(r"cp_async16\((smem_u32\([^;]*?\)), p\.qkv \+ ([^;]*?), 16\);")
n = len(pat.findall(s))
assert n == 12, n
s = pat.sub(lambda m: f"qkv_stage({m.group(1)}, p, (size_t)({m.group(2)}));", s)
rep("""  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());""",
    """  p.qf = qkv.scalar_type() == at::kFloat ? 1 : 0;
  p.qkv = p.qf ? nullptr : reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkvf = p.qf ? qkv.data_ptr<float>() : nullptr;""")
# ---- kernel_fn: no cvt for T <= 32; the attention reads qkv (fp32)
rep("""        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)
        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        ext.cvt_bf16(qkv, qkv_bf)""", """        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 10)
        qkv_bf = qkv  # fp32: the attention kernels round to bf16 while staging""")
# ---- full unpooler compressed for 8 < T <= 32
rep("""        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),""",
    """        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),
        "unp_c": _ct_compress(weights["unpooler"].contiguous()),""")
rep("""    if T <= GEMV_MAX_T:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""",
    """    if T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""")
for a, b in (('"muse_layer_v50"', '"muse_layer_v51"'), ('"muse_layer_v50_attn"', '"muse_layer_v51_attn"'),
             ('"muse_layer_v50_moe"', '"muse_layer_v51_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
