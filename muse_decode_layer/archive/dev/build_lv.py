"""LV_SRC: the attention session's lean8s (verify-1 sliding) kernel as a self-contained module for the layer, with the
in-layer PDL split: everything that does not depend on the qkv GEMV (length, page-table row, past keys / values, RoPE
table, cache rows) before griddepcontrol.wait; the query, new key / value and gate rows after it; dependents released
right after the wait. Source: muse_attention_decode/submission.py (v416, our own sibling session's code).
usage: python dev/build_lv.py > dev/lv_src.cu"""
import re, sys
A = open("/home/ubuntu/okc-work/muse_attention_decode/submission.py").read()

def defn(name):
    m = re.search(r"^DEVI [^\n(]*\b" + name + r"\(", A, re.M)
    assert m, name
    i = m.start()
    depth, j, started = 0, A.index("{", i), False
    while True:
        c = A[j]
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: return A[i:j + 1]
        j += 1

params = A[A.index("struct Params {"):]
params = params[:params.index("};") + 2]
helpers = "\n".join(defn(n) for n in ("smem_u32", "hmma", "fp8x4_to_f16", "f16x2", "e4m3x2", "ex2", "map_rank", "cluster_rank",
                                         "cluster_arrive", "cluster_wait", "mbar_init", "mbar_arrive_expect_tx", "mbar_wait",
                                         "st_async_v2", "st_async_v4u", "named_bar", "named_arrive", "rcp_approx"))
a0 = A.index("// ================================================================ lean verify1 sliding")
a1 = A.index("template <int VAR>", a0)
a2 = A.index("__global__ void __launch_bounds__(L1_NT", a1) if "__global__ void __launch_bounds__(L1_NT" in A[a1:] else None
body = A[a0:]
# the lean8s section ends where the lean1s section begins
end = body.index("// ================================================================", 10)
body = body[:end]
# PDL split
old_q = """  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd));
"""
assert body.count(old_q) == 1
body = body.replace(old_q, "")
old_nv = """  uint4 nv = make_uint4(0, 0, 0, 0);
  int64_t cl = 0;
  if (last && tid < 128) {   // thread -> (token tid >> 4, k/v (tid >> 3) & 1, 8-dim chunk tid & 7)
    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 + (tid & 7) * 8));
    if (tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);
  }
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 16) {   // gates of the two owned rows R = 2 rank + lr (token 4th + R / 8, head R % 8)
    const int R = 2 * rank + (tid >> 3);
    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 + (tid & 7) * 8));
  }
"""
assert body.count(old_nv) == 1
body = body.replace(old_nv, """  int64_t cl = 0;
  if (last && tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);
""")
anchor = """  if (last && tid < 128) {
    *reinterpret_cast<uint4*>(nkv + tid * 16) = nv;"""
assert body.count(anchor) == 1
body = body.replace(anchor, """  asm volatile("griddepcontrol.wait;" ::: "memory");   // layer: the qkv GEMV's rows from here on
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd));
  uint4 nv = make_uint4(0, 0, 0, 0);
  if (last && tid < 128)   // thread -> (token tid >> 4, k/v (tid >> 3) & 1, 8-dim chunk tid & 7)
    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 + (tid & 7) * 8));
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 16) {   // gates of the two owned rows R = 2 rank + lr (token 4th + R / 8, head R % 8)
    const int R = 2 * rank + (tid >> 3);
    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 + (tid & 7) * 8));
  }
""" + anchor)
run = A[A.index("void run_lean8s("):]
run = run[:run.index("\n}\n") + 3]
run = run.replace("Params p = {};", "lv::Params p = {};").replace("auto kern = var == 3 ? lean8s_kernel<3>", "auto kern = var == 3 ? lv::lean8s_kernel<3>")
run = run.replace(": var == 2 ? lean8s_kernel<2> : var == 1 ? lean8s_kernel<1> : lean8s_kernel<0>;",
                  ": var == 2 ? lv::lean8s_kernel<2> : var == 1 ? lv::lean8s_kernel<1> : lv::lean8s_kernel<0>;")
run = run.replace("cfg.dynamicSmemBytes = LV_SMEM;", "cfg.dynamicSmemBytes = lv::LV_SMEM;").replace("dim3(LV_NT, 1, 1)", "dim3(lv::LV_NT, 1, 1)")
run = run.replace("(int)LV_SMEM", "(int)lv::LV_SMEM")
old_at = """  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;"""
assert run.count(old_at) == 1, run
run = run.replace(old_at, """  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;""")
src = ("#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <cstdint>\n#include <torch/extension.h>\n"
       "#include <ATen/cuda/CUDAContext.h>\n#define DEVI __device__ __forceinline__\nnamespace lv {\nconstexpr float OFFSET = 8.0f;\n" + params + "\n" + helpers + "\n" + body
       + "}  // namespace lv\n" + run)
sys.stdout.write(src)
