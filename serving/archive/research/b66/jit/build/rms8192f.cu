#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/wt-j/python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rms_norm_torch_order, (MuseSparkRMSNormTorchOrder<8192, false, true>::run));
}  // namespace sglang
