#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/norm_fp4_quant.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_quant, (MuseSparkNormFp4Quant<4096, 256, true, true, false, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_quant_normed, (MuseSparkNormFp4Quant<4096, 256, true, true, true, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_normed, (MuseSparkNormFp4Quant<4096, 256, true, false, true, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_quant_static, (MuseSparkNormFp4Quant<4096, 256, true, true, false, true>::run));
}  // namespace sglang
