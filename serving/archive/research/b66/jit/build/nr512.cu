#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/norm_residual.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_std, (MuseSparkNormResidual<8192, 512, true, false, 1, false, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_std_router, (MuseSparkNormResidual<8192, 512, true, false, 1, false, true>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_scale, (MuseSparkNormResidual<8192, 512, true, false, 1, true, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_scale_router, (MuseSparkNormResidual<8192, 512, true, false, 1, true, true>::run));
}  // namespace sglang
