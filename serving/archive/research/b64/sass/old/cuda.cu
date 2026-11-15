#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/snap-N1/python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, (muse_spark_nvfp4_experts_route_rows_forward));
}  // namespace sglang
