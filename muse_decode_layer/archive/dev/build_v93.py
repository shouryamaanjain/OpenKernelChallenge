"""v93 = v91 + muse_attention_decode v111 attention (3-way merge base v105 / theirs v111 / ours v83's attention:
dev/merge_attn2), with attn8v (split producer, verify16/32 full) adapted to the layer (PDL trigger / wait, qkv_stage),
and v83's Python split choices + the v111 flag 32768."""
import re
D = "/home/ubuntu/okc-work/muse_decode_layer/"
src = open(D + "sub_v91.py").read()
att = open(D + "dev/merge_attn2/merged.cu").read()
def rep_in(s, old, new, cnt=1):
    assert s.count(old) == cnt, (old[:90], s.count(old))
    return s.replace(old, new)
# attn8v: PDL trigger at entry, wait before the qkv staging, qkv_stage for the three staging sites
att = rep_in(att, """__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;""", """__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMM may launch
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;""")
i = att.index("attn8v_kernel(Params p, int chunk) {")
j = att.index("cp_commit();", i)
seg = att[i:j]
seg = rep_in(seg, """  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += NT9) {""", """  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  for (int k = tid; k < (NQ + NKV) * 8; k += NT9) {""")
seg = rep_in(seg, """cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);""",
             """qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));""")
seg = rep_in(seg, """cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8, 16);""",
             """qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));""")
seg = rep_in(seg, """cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);""",
             """qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));""")
att = att[:i] + seg + att[j:]
assert "p.qkv + " not in att.replace("(p.qkv + off)", ""), [m.start() for m in re.finditer(r"p\.qkv \+ ", att)]
m = re.search(r'\nATTN_SRC = r"""(.*?)"""\n', src, re.S)
src = src[:m.start(1)] + att + src[m.end(1):]
# Python: v83's split choices + v111 flag
src = rep_in(src, """_COR = int(os.environ.get""", """_COR = int(os.environ.get""", src.count("_COR = int(os.environ.get")) if "_COR = int" in src else src
v83py = open(D + "sub_v83.py").read()
blk0 = v83py.index("# attention session v105 split choices")
blk1 = v83py.index("def kernel_fn(data, st):")
block = v83py[blk0:blk1]
src = rep_in(src, """def kernel_fn(data, st):""", block + """def kernel_fn(data, st):""")
src = rep_in(src, """    occ8 = 0
    if L == 8 and window:
        Ka, Ca, occ8 = _attn_split8h(B, 2, window + L - 1)
    else:""", """    occ8, headf = 0, False
    if L == 8 and window and B in _A_SLIDE8_C:
        Ka, Ca, occ8 = 1, _A_SLIDE8_C[B], 1
    elif L == 8 and window:
        Ka, Ca, occ8 = _attn_split8h(B, 2, window + L - 1)
    elif L == 8 and B in _A_HEADF_SPLITS:
        Ka, Ca = _A_HEADF_SPLITS[B]
        occ8, headf = 1, True
    elif L == 1 and window:
        Ka, Ca = _attn_split1_sliding(B, 1, window)
    elif L == 1 and not window and B == 1:
        Ka, Ca = _A_DECODE1_FULL_SPLIT
    else:""")
src = rep_in(src, """                         (1 if (window and B <= 2) else 0) | (2 if occ8 == 1 else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""",
"""                         (1 if (window and B <= 2) else 0) | (2 if occ8 == 1 else 0)
                         | (64 if (L == 8 and (window or headf)) else 0) | (32 if headf else 0)
                         | (32768 if (L == 8 and not window and B in _A_SPLITPROD) else 0)
                         | (1024 if (L == 1 and not window and B > 1) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""")
src = rep_in(src, """_A_SLIDE8_C = {1: 14}                   # q_len 8 sliding windows: cluster size per batch""",
"""_A_SLIDE8_C = {1: 14}                   # q_len 8 sliding windows: cluster size per batch
_A_SPLITPROD = (16, 32)                 # q_len 8 full attention: attn8v (gatherer + transposer warpgroups) (v111)""")
src = src.replace("muse_layer_v91", "muse_layer_v93")
open(D + "sub_v93.py", "w").write(src)
print("ok")
