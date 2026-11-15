# generate JIT-equivalent cuda.cu files for every audited variant
import os,sys
SRC=sys.argv[1] if len(sys.argv)>1 else '/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark'
OUT=sys.argv[2] if len(sys.argv)>2 else '/home/ubuntu/okc-work/serving/research/b66/jit/build'
HDR='''#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "{src}/{f}"
namespace sglang {{
{w}
}}  // namespace sglang
'''
def nr(a): return [(n,f"MuseSparkNormResidual<{a}, {s}, {r}>::run") for n,s,r in [('run_std','false','false'),('run_std_router','false','true'),('run_scale','true','false'),('run_scale_router','true','true')]]
V={
 'va':('verify_attention.cuh',[('forward','muse_spark_verify_attention_forward'),('max_active_clusters','muse_spark_verify_attention_max_active_clusters')]),
 'nr256':('norm_residual.cuh',nr('8192, 256, true, true, 1')),
 'nr512':('norm_residual.cuh',nr('8192, 512, true, false, 1')),
 'ng':('norm_gate.cuh',[('rms_norm_gate','NormGateKernel<bf16_t, 64, true>::run')]),
 'rms4096f':('rms_norm_torch_order.cuh',[('rms_norm_torch_order','MuseSparkRMSNormTorchOrder<4096, false, true>::run')]),
 'rms4096t':('rms_norm_torch_order.cuh',[('rms_norm_torch_order','MuseSparkRMSNormTorchOrder<4096, true, true>::run')]),
 'rms8192f':('rms_norm_torch_order.cuh',[('rms_norm_torch_order','MuseSparkRMSNormTorchOrder<8192, false, true>::run')]),
 'rms8192t':('rms_norm_torch_order.cuh',[('rms_norm_torch_order','MuseSparkRMSNormTorchOrder<8192, true, true>::run')]),
 'rt8801':('routing.cuh',[('fused_muse_spark_routing','fused_muse_spark_routing<8, 8, 0, 1, true>')]),
 'rt8804':('routing.cuh',[('fused_muse_spark_routing','fused_muse_spark_routing<8, 8, 0, 4, true>')]),
 'rt8401':('routing.cuh',[('fused_muse_spark_routing','fused_muse_spark_routing<8, 4, 0, 1, true>')]),
 'rt8404':('routing.cuh',[('fused_muse_spark_routing','fused_muse_spark_routing<8, 4, 0, 4, true>')]),
 'rg':('router_gemm.cuh',[('run','MuseSparkRouterGemm<8, 8192, 32, 64, 256, true>::run')]),
 'el':('expert_lending.cuh',[('route_histogram','muse_spark_route_histogram'),('mask_lent_routes','muse_spark_lent_routes_mask'),('pack_borrowed_rows','muse_spark_borrowed_rows_pack')]),
 'ag8192':('all_gather.cuh',[('run','MuseSparkAllGather<8192, 8, true>::run')]),
 'ag4096':('all_gather.cuh',[('run','MuseSparkAllGather<4096, 8, true>::run')]),
 # not selected on sm90 (gated to cc>=10); representative Blackwell configs
 'agnr_c16':('all_gather_norm_residual.cuh',[('run','MuseSparkAllGatherNormResidual<8192, 8, 64, 16, true, false, true, true, true>::run')]),
 'agnr_c1':('all_gather_norm_residual.cuh',[('run','MuseSparkAllGatherNormResidual<8192, 8, 256, 1, true, false, true, true, true>::run')]),
 'nfq':('norm_fp4_quant.cuh',[(n,f"MuseSparkNormFp4Quant<4096, 256, true, {a}>::run") for n,a in [('run_quant','true, false, false'),('run_quant_normed','true, true, false'),('run_normed','false, true, false'),('run_quant_static','true, false, true')]]),
 'rs':('row_sum.cuh',[('muse_spark_row_sum','muse_spark_row_sum<8, 128, true>')]),
}
os.makedirs(OUT,exist_ok=True)
for k,(f,ws) in V.items():
    w='\n'.join(f'TVM_FFI_DLL_EXPORT_TYPED_FUNC({a}, ({b}));' for a,b in ws)
    open(f'{OUT}/{k}.cu','w').write(HDR.format(src=SRC,f=f,w=w))
print(' '.join(V))
